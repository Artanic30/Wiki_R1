# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""
import json
import os.path
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, RayPPOTrainer, _timer, apply_kl_penalty, compute_advantage
from verl.utils.dataset.rl_dataset import RLHFDataset, KIVQADataset, KIVQAGtDataset, KIVQAGtCurriculumDataset, \
    KIVQAGtSampleCurriculumDataset, KIVQACurriculumNoGtDatasetV2, collate_fn
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from omegaconf import OmegaConf, open_dict


class KivqaRayCurriculumDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    大概率有点问题我还没有看
    """

    def add_customized_para(self):
        self.moving_avg_window_size = self.config.data.run_config.moving_avg_window_size
        self.difficulty_step = self.config.data.run_config.difficulty_step
        self.difficulty_thr = self.config.data.run_config.difficulty_thr
        return

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQAGtCurriculumDataset
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )

        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        assert len(self.train_dataloader) >= 1
        # assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _update_dataloader(self, curr_num_cand):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQAGtCurriculumDataset
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )
        self.train_dataset.curr_num_candidate = curr_num_cand

        # debug_point()
        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        assert len(self.train_dataloader) >= 1
        # assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        moving_acc_list = np.array([])
        skiped_data = []

        # debug_point()
        for difficulty_count in range(5):
            difficulty_flag = False
            for epoch_idx, epoch in enumerate(range(self.config.trainer.total_epochs)):
                if difficulty_flag:
                    break

                for batch_dict in self.train_dataloader:
                    try:
                        metrics = {}
                        debug_sample = self.tokenizer.decode(batch_dict['input_ids'][0], skip_special_tokens=True)

                        new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                        num_gen_batches += 1
                        # pop those keys for generation
                        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                            gen_batch = new_batch.pop(
                                batch_keys=["input_ids", "attention_mask", "position_ids"],
                                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                            )
                        else:
                            gen_batch = new_batch.pop(
                                batch_keys=["input_ids", "attention_mask", "position_ids"],
                                non_tensor_batch_keys=["raw_prompt_ids"],
                            )

                        is_last_step = self.global_steps >= self.total_training_steps
                        with _timer("step", timing_raw):
                            # generate a batch
                            with _timer("gen", timing_raw):
                                # gen_batch: ['input_ids', 'attention_mask', 'position_ids']
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                                # gen_batch_output: ['prompts', 'responses', 'input_ids', 'attention_mask', 'position_ids']

                            if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                                with _timer("gen_max", timing_raw):
                                    gen_baseline_batch = deepcopy(gen_batch)
                                    gen_baseline_batch.meta_info["do_sample"] = False
                                    gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                                    new_batch = new_batch.union(gen_baseline_output)
                                    reward_baseline_tensor = self.reward_fn(new_batch)
                                    reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                    new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                    new_batch.batch["reward_baselines"] = reward_baseline_tensor

                                    del gen_baseline_batch, gen_baseline_output

                            new_batch.non_tensor_batch["uid"] = np.array(
                                [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
                            # repeat to align with repeated responses in rollout
                            new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n,
                                                         interleave=True)
                            new_batch = new_batch.union(gen_batch_output)

                            with _timer("reward", timing_raw):
                                # compute scores. Support both model and function-based.
                                # We first compute the scores using reward model. Then, we call reward_fn to combine
                                # the results from reward model and rule-based results.
                                if self.use_rm:  # 这个if不会进去
                                    # we first compute reward model score
                                    reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                                    new_batch = new_batch.union(reward_tensor)

                                # we combine with rule-based rm
                                reward_extra_infos_dict: dict[str, list]
                                try:
                                    reward_result = self.reward_fn(new_batch, return_dict=True)
                                    reward_tensor = reward_result["reward_tensor"]
                                    reward_extra_infos_dict = reward_result["reward_extra_info"]
                                except Exception as e:
                                    print(f"Error in reward_fn: {e}")
                                    reward_tensor = self.reward_fn(new_batch)
                                    reward_extra_infos_dict = {}

                                new_batch.batch["token_level_scores"] = reward_tensor
                                # debug_point()
                                # print(f"{list(reward_extra_infos_dict.keys())=}")
                                if reward_extra_infos_dict:
                                    new_batch.non_tensor_batch.update(
                                        {k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                                # compute rewards. apply_kl_penalty if available
                                if self.config.algorithm.use_kl_in_reward:
                                    new_batch, kl_metrics = apply_kl_penalty(new_batch, kl_ctrl=self.kl_ctrl_in_reward,
                                                                             kl_penalty=self.config.algorithm.kl_penalty)
                                    metrics.update(
                                        kl_metrics)  # TODO: This will be cleared if we use multiple genenration batches
                                else:
                                    new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                            if not self.config.algorithm.filter_groups.enable:
                                batch = new_batch
                            else:  # NOTE: When prompts after filtering is less than train batch size,
                                # we skip to the next generation batch
                                metric_name = self.config.algorithm.filter_groups.metric
                                if metric_name == "seq_final_reward":
                                    # Turn to numpy for easier filtering
                                    new_batch.non_tensor_batch["seq_final_reward"] = new_batch.batch[
                                        "token_level_rewards"].sum(dim=-1).numpy()
                                elif metric_name == "seq_reward":
                                    new_batch.non_tensor_batch["seq_reward"] = new_batch.batch[
                                        "token_level_scores"].sum(
                                        dim=-1).numpy()

                                # Collect the sequence reward for each trajectory
                                prompt_uid2metric_vals = defaultdict(list)
                                for uid, metric_val in zip(new_batch.non_tensor_batch["uid"],
                                                           new_batch.non_tensor_batch[metric_name]):
                                    prompt_uid2metric_vals[uid].append(metric_val)

                                prompt_uid2idxs = defaultdict(list)
                                for uids, meta_info in zip(new_batch.non_tensor_batch["uid"],
                                                           new_batch.non_tensor_batch['extra_info']):
                                    prompt_uid2idxs[uids] = meta_info['index']

                                prompt_uid2metric_std = {}
                                for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                    prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                                # kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                                # std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                                kept_prompt_uids = []
                                for uid, std in prompt_uid2metric_std.items():
                                    if std > 0 or len(prompt_uid2metric_vals[uid]) == 1:
                                        kept_prompt_uids.append(uid)
                                    else:
                                        skiped_data.append({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx,
                                                            'metric': [_.item() for _ in prompt_uid2metric_vals[uid]]})

                                num_prompt_in_batch += len(kept_prompt_uids)

                                kept_traj_idxs = []
                                for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                                    if traj_from_prompt_uid in kept_prompt_uids:
                                        kept_traj_idxs.append(idx)

                                new_batch = new_batch[kept_traj_idxs]
                                batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                                prompt_bsz = self.config.data.train_batch_size
                                if num_prompt_in_batch < prompt_bsz:
                                    print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                                    max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                                    if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                        print(f"{num_gen_batches=}. Keep generating...")
                                        continue
                                    else:
                                        raise ValueError(
                                            f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                                else:
                                    # Align the batch
                                    traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                                    batch = batch[:traj_bsz]

                            # balance the number of valid tokens on each dp rank.
                            # Note that this breaks the order of data inside the batch.
                            # Please take care when you implement group based adv computation such as GRPO and rloo
                            if self.config.trainer.balance_batch:
                                self._balance_batch(batch, metrics=metrics)

                            # compute global_valid tokens
                            batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"],
                                                                            dim=-1).tolist()

                            # recompute old_log_probs
                            with _timer("old_log_prob", timing_raw):
                                old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                                batch = batch.union(old_log_prob)

                            if self.use_reference_policy:
                                # compute reference log_prob
                                with _timer("ref", timing_raw):
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                    batch = batch.union(ref_log_prob)

                            # compute values
                            if self.use_critic:
                                with _timer("values", timing_raw):
                                    values = self.critic_wg.compute_values(batch)
                                    batch = batch.union(values)

                            with _timer("adv", timing_raw):
                                # compute advantages, executed on the driver process
                                norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                                batch = compute_advantage(
                                    batch,
                                    adv_estimator=self.config.algorithm.adv_estimator,
                                    gamma=self.config.algorithm.gamma,
                                    lam=self.config.algorithm.lam,
                                    num_repeat=self.config.actor_rollout_ref.rollout.n,
                                    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                )

                            # update critic
                            if self.use_critic:
                                with _timer("update_critic", timing_raw):
                                    critic_output = self.critic_wg.update_critic(batch)
                                critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                                metrics.update(critic_output_metrics)

                            # implement critic warmup
                            if self.config.trainer.critic_warmup <= self.global_steps:
                                # update actor
                                with _timer("update_actor", timing_raw):
                                    actor_output = self.actor_rollout_wg.update_actor(batch)
                                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                                metrics.update(actor_output_metrics)

                            # debug_point()
                            if self.config.trainer.save_freq > 0 and (
                                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                                with _timer("save_checkpoint", timing_raw):
                                    self._save_checkpoint()

                                with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'),
                                          'w') as f:
                                    json.dump(skiped_data, f)

                        # collect metrics
                        metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                        metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                        # TODO: implement actual tflpo and theoretical tflpo
                        n_gpus = self.resource_pool_manager.get_n_gpus()
                        metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                        timing_raw = defaultdict(float)  # clear timing

                        # debug_point()
                        # difficulty check and rise
                        print(f"curr acc {np.mean(np.clip(batch.non_tensor_batch['acc'], 0, None)).item()}")
                        moving_acc_list = np.concatenate(
                            [moving_acc_list, np.clip(batch.non_tensor_batch['acc'], 0, None)])
                        if len(moving_acc_list) >= self.moving_avg_window_size:
                            moving_avg = np.mean(moving_acc_list[-self.moving_avg_window_size:])
                            if moving_avg >= self.difficulty_thr and self.train_dataset.curr_num_candidate < self.train_dataset.max_num_cand:
                                self._update_dataloader(self.train_dataset.curr_num_candidate + self.difficulty_step)
                                difficulty_flag = True
                                print('DIFFICULTY RISE!!!!!!!!!!')

                                metrics["train/num_gen_batches"] = num_gen_batches
                                batch = None
                                num_prompt_in_batch = 0
                                num_gen_batches = 0
                                moving_acc_list = np.array([])

                                # TODO: make a canonical logger that supports various backend
                                logger.log(data=metrics, step=self.global_steps)

                                progress_bar.update(1)
                                self.global_steps += 1
                                break

                        metrics["train/num_gen_batches"] = num_gen_batches
                        batch = None
                        num_prompt_in_batch = 0
                        num_gen_batches = 0

                        # TODO: make a canonical logger that supports various backend
                        logger.log(data=metrics, step=self.global_steps)

                        if is_last_step:
                            pprint(f"Final validation metrics: {last_val_metrics}")
                            progress_bar.close()
                            return

                        progress_bar.update(1)
                        self.global_steps += 1

                    except Exception as e:
                        print(e)
                        continue

            with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'), 'w') as f:
                json.dump(skiped_data, f)

        return


class KivqaRayCurriculumtInitNoGtDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    当前这个用的dataset有问题
    """

    def add_customized_para(self):
        self.moving_avg_window_size = self.config.data.run_config.moving_avg_window_size
        self.difficulty_step = self.config.data.run_config.difficulty_step
        self.difficulty_thr = self.config.data.run_config.difficulty_thr
        return

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type
        from verl.utils.dataset.rl_dataset import KIVQACurriculumNoGtDataset

        dataset_cls = KIVQACurriculumNoGtDataset
        # debug_point()
        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        init_difficulty_level = 1
        if os.path.exists(local_latest_difficulty):
            with open(local_latest_difficulty, 'r') as f:
                init_difficulty_level = int(f.read())

        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=True,
            init_difficulty_level=init_difficulty_level
        )
        # debug_point()
        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        assert len(self.train_dataloader) >= 1
        # assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _update_dataloader(self, curr_num_cand):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type
        from verl.utils.dataset.rl_dataset import KIVQACurriculumNoGtDataset

        dataset_cls = KIVQACurriculumNoGtDataset
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=True
        )
        self.train_dataset.curr_num_candidate = curr_num_cand

        # debug_point()
        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        assert len(self.train_dataloader) >= 1
        # assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        moving_acc_list = np.array([])
        skiped_data = []

        # debug_point()
        for difficulty_count in range(self.train_dataset.max_num_cand):
            difficulty_flag = False
            for epoch_idx, epoch in enumerate(range(self.config.trainer.total_epochs)):
                if difficulty_flag:
                    break

                for batch_dict in self.train_dataloader:
                    try:
                        metrics = {}
                        debug_sample = self.tokenizer.decode(batch_dict['input_ids'][0], skip_special_tokens=True)

                        new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                        num_gen_batches += 1
                        # pop those keys for generation
                        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                            gen_batch = new_batch.pop(
                                batch_keys=["input_ids", "attention_mask", "position_ids"],
                                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                            )
                        else:
                            gen_batch = new_batch.pop(
                                batch_keys=["input_ids", "attention_mask", "position_ids"],
                                non_tensor_batch_keys=["raw_prompt_ids"],
                            )

                        is_last_step = self.global_steps >= self.total_training_steps
                        with _timer("step", timing_raw):
                            # generate a batch
                            with _timer("gen", timing_raw):
                                # gen_batch: ['input_ids', 'attention_mask', 'position_ids']
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                                # gen_batch_output: ['prompts', 'responses', 'input_ids', 'attention_mask', 'position_ids']

                            if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                                with _timer("gen_max", timing_raw):
                                    gen_baseline_batch = deepcopy(gen_batch)
                                    gen_baseline_batch.meta_info["do_sample"] = False
                                    gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                                    new_batch = new_batch.union(gen_baseline_output)
                                    reward_baseline_tensor = self.reward_fn(new_batch)
                                    reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                    new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                    new_batch.batch["reward_baselines"] = reward_baseline_tensor

                                    del gen_baseline_batch, gen_baseline_output

                            new_batch.non_tensor_batch["uid"] = np.array(
                                [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
                            # repeat to align with repeated responses in rollout
                            new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n,
                                                         interleave=True)
                            new_batch = new_batch.union(gen_batch_output)

                            with _timer("reward", timing_raw):
                                # compute scores. Support both model and function-based.
                                # We first compute the scores using reward model. Then, we call reward_fn to combine
                                # the results from reward model and rule-based results.
                                if self.use_rm:  # 这个if不会进去
                                    # we first compute reward model score
                                    reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                                    new_batch = new_batch.union(reward_tensor)

                                # we combine with rule-based rm
                                reward_extra_infos_dict: dict[str, list]
                                try:
                                    reward_result = self.reward_fn(new_batch, return_dict=True)
                                    reward_tensor = reward_result["reward_tensor"]
                                    reward_extra_infos_dict = reward_result["reward_extra_info"]
                                except Exception as e:
                                    print(f"Error in reward_fn: {e}")
                                    reward_tensor = self.reward_fn(new_batch)
                                    reward_extra_infos_dict = {}

                                new_batch.batch["token_level_scores"] = reward_tensor
                                # debug_point()
                                # print(f"{list(reward_extra_infos_dict.keys())=}")
                                if reward_extra_infos_dict:
                                    new_batch.non_tensor_batch.update(
                                        {k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                                # compute rewards. apply_kl_penalty if available
                                if self.config.algorithm.use_kl_in_reward:
                                    new_batch, kl_metrics = apply_kl_penalty(new_batch, kl_ctrl=self.kl_ctrl_in_reward,
                                                                             kl_penalty=self.config.algorithm.kl_penalty)
                                    metrics.update(
                                        kl_metrics)  # TODO: This will be cleared if we use multiple genenration batches
                                else:
                                    new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                            if not self.config.algorithm.filter_groups.enable:
                                batch = new_batch
                            else:  # NOTE: When prompts after filtering is less than train batch size,
                                # we skip to the next generation batch
                                metric_name = self.config.algorithm.filter_groups.metric
                                if metric_name == "seq_final_reward":
                                    # Turn to numpy for easier filtering
                                    new_batch.non_tensor_batch["seq_final_reward"] = new_batch.batch[
                                        "token_level_rewards"].sum(dim=-1).numpy()
                                elif metric_name == "seq_reward":
                                    new_batch.non_tensor_batch["seq_reward"] = new_batch.batch[
                                        "token_level_scores"].sum(
                                        dim=-1).numpy()

                                # Collect the sequence reward for each trajectory
                                prompt_uid2metric_vals = defaultdict(list)
                                for uid, metric_val in zip(new_batch.non_tensor_batch["uid"],
                                                           new_batch.non_tensor_batch[metric_name]):
                                    prompt_uid2metric_vals[uid].append(metric_val)

                                prompt_uid2idxs = defaultdict(list)
                                for uids, meta_info in zip(new_batch.non_tensor_batch["uid"],
                                                           new_batch.non_tensor_batch['extra_info']):
                                    prompt_uid2idxs[uids] = meta_info['index']

                                prompt_uid2metric_std = {}
                                for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                    prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                                # kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                                # std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                                kept_prompt_uids = []
                                for uid, std in prompt_uid2metric_std.items():
                                    if std > 0 or len(prompt_uid2metric_vals[uid]) == 1:
                                        kept_prompt_uids.append(uid)
                                    else:
                                        skiped_data.append({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx,
                                                            'metric': [_.item() for _ in prompt_uid2metric_vals[uid]]})

                                num_prompt_in_batch += len(kept_prompt_uids)

                                kept_traj_idxs = []
                                for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                                    if traj_from_prompt_uid in kept_prompt_uids:
                                        kept_traj_idxs.append(idx)

                                new_batch = new_batch[kept_traj_idxs]
                                batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                                prompt_bsz = self.config.data.train_batch_size
                                if num_prompt_in_batch < prompt_bsz:
                                    print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                                    max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                                    if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                        print(f"{num_gen_batches=}. Keep generating...")
                                        continue
                                    else:
                                        raise ValueError(
                                            f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                                else:
                                    # Align the batch
                                    traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                                    batch = batch[:traj_bsz]

                            # balance the number of valid tokens on each dp rank.
                            # Note that this breaks the order of data inside the batch.
                            # Please take care when you implement group based adv computation such as GRPO and rloo
                            if self.config.trainer.balance_batch:
                                self._balance_batch(batch, metrics=metrics)

                            # compute global_valid tokens
                            batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"],
                                                                            dim=-1).tolist()

                            # recompute old_log_probs
                            with _timer("old_log_prob", timing_raw):
                                old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                                batch = batch.union(old_log_prob)

                            if self.use_reference_policy:
                                # compute reference log_prob
                                with _timer("ref", timing_raw):
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                    batch = batch.union(ref_log_prob)

                            # compute values
                            if self.use_critic:
                                with _timer("values", timing_raw):
                                    values = self.critic_wg.compute_values(batch)
                                    batch = batch.union(values)

                            with _timer("adv", timing_raw):
                                # compute advantages, executed on the driver process
                                norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                                batch = compute_advantage(
                                    batch,
                                    adv_estimator=self.config.algorithm.adv_estimator,
                                    gamma=self.config.algorithm.gamma,
                                    lam=self.config.algorithm.lam,
                                    num_repeat=self.config.actor_rollout_ref.rollout.n,
                                    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                )

                            # update critic
                            if self.use_critic:
                                with _timer("update_critic", timing_raw):
                                    critic_output = self.critic_wg.update_critic(batch)
                                critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                                metrics.update(critic_output_metrics)

                            # implement critic warmup
                            if self.config.trainer.critic_warmup <= self.global_steps:
                                # update actor
                                with _timer("update_actor", timing_raw):
                                    actor_output = self.actor_rollout_wg.update_actor(batch)
                                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                                metrics.update(actor_output_metrics)

                            # debug_point()
                            if self.config.trainer.save_freq > 0 and (
                                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                                with _timer("save_checkpoint", timing_raw):
                                    self._save_checkpoint()

                                with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'),
                                          'w') as f:
                                    json.dump(skiped_data, f)

                        # collect metrics
                        metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                        metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                        # TODO: implement actual tflpo and theoretical tflpo
                        n_gpus = self.resource_pool_manager.get_n_gpus()
                        metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                        timing_raw = defaultdict(float)  # clear timing

                        # debug_point()
                        # difficulty check and rise
                        print(f"curr acc {np.mean(np.clip(batch.non_tensor_batch['acc'], 0, None)).item()}")
                        moving_acc_list = np.concatenate(
                            [moving_acc_list, np.clip(batch.non_tensor_batch['acc'], 0, None)])

                        # debug_point()
                        if len(moving_acc_list) >= self.moving_avg_window_size:
                            moving_avg = np.mean(moving_acc_list[-self.moving_avg_window_size:])

                            if moving_avg >= self.difficulty_thr and self.train_dataset.curr_num_candidate < self.train_dataset.max_num_cand:
                                self._update_dataloader(self.train_dataset.curr_num_candidate + self.difficulty_step)
                                difficulty_flag = True
                                print('DIFFICULTY RISE!!!!!!!!!!')

                                metrics["train/num_gen_batches"] = num_gen_batches
                                batch = None
                                num_prompt_in_batch = 0
                                num_gen_batches = 0
                                moving_acc_list = np.array([])

                                # TODO: make a canonical logger that supports various backend
                                logger.log(data=metrics, step=self.global_steps)

                                progress_bar.update(1)
                                self.global_steps += 1
                                break

                        metrics["train/num_gen_batches"] = num_gen_batches
                        batch = None
                        num_prompt_in_batch = 0
                        num_gen_batches = 0

                        # TODO: make a canonical logger that supports various backend
                        logger.log(data=metrics, step=self.global_steps)

                        if is_last_step:
                            pprint(f"Final validation metrics: {last_val_metrics}")
                            progress_bar.close()
                            return

                        progress_bar.update(1)
                        self.global_steps += 1

                    except Exception as e:
                        print(e)
                        continue

            with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'), 'w') as f:
                json.dump(skiped_data, f)

        return

    def _save_checkpoint(self):
        super()._save_checkpoint()
        # latest difficulty level tracker (for atomic usage)
        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        with open(local_latest_difficulty, "w") as f:
            f.write(str(self.train_dataset.curr_num_candidate))


class KivqaRaySampleCurriculumDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    这个没啥效果估计不会用了
    """

    def add_customized_para(self):
        self.difficulty_step = self.config.data.run_config.difficulty_step
        return

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size

        dataset_cls = KIVQAGtSampleCurriculumDataset
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )

        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        assert len(self.train_dataloader) >= 1
        # assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _update_dataloader(self, curr_num_cand):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQAGtCurriculumDataset
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )
        self.train_dataset.curr_num_candidate = curr_num_cand

        # debug_point()
        for dummy in tqdm(range(len(self.train_dataset))):
            self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=8,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        assert len(self.train_dataloader) >= 1
        # assert len(self.val_dataloader) >= 1

        print(f"Size of train dataloader: {len(self.train_dataloader)}")

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")
        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        moving_acc_list = np.array([])
        skiped_data = []

        # debug_point()
        for epoch_idx, epoch in enumerate(range(self.config.trainer.total_epochs)):
            for batch_dict in self.train_dataloader:
                try:
                    metrics = {}
                    debug_sample = self.tokenizer.decode(batch_dict['input_ids'][0], skip_special_tokens=True)

                    new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                    num_gen_batches += 1
                    # pop those keys for generation
                    if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                        gen_batch = new_batch.pop(
                            batch_keys=["input_ids", "attention_mask", "position_ids"],
                            non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                        )
                    else:
                        gen_batch = new_batch.pop(
                            batch_keys=["input_ids", "attention_mask", "position_ids"],
                            non_tensor_batch_keys=["raw_prompt_ids"],
                        )

                    is_last_step = self.global_steps >= self.total_training_steps
                    with _timer("step", timing_raw):
                        # generate a batch
                        with _timer("gen", timing_raw):
                            # gen_batch: ['input_ids', 'attention_mask', 'position_ids']
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                            # gen_batch_output: ['prompts', 'responses', 'input_ids', 'attention_mask', 'position_ids']

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            with _timer("gen_max", timing_raw):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                                new_batch = new_batch.union(gen_baseline_output)
                                reward_baseline_tensor = self.reward_fn(new_batch)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                new_batch.batch["reward_baselines"] = reward_baseline_tensor

                                del gen_baseline_batch, gen_baseline_output

                        new_batch.non_tensor_batch["uid"] = np.array(
                            [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
                        # repeat to align with repeated responses in rollout
                        new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n,
                                                     interleave=True)
                        new_batch = new_batch.union(gen_batch_output)

                        with _timer("reward", timing_raw):
                            # compute scores. Support both model and function-based.
                            # We first compute the scores using reward model. Then, we call reward_fn to combine
                            # the results from reward model and rule-based results.
                            if self.use_rm:  # 这个if不会进去
                                # we first compute reward model score
                                reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                                new_batch = new_batch.union(reward_tensor)

                            # we combine with rule-based rm
                            reward_extra_infos_dict: dict[str, list]
                            try:
                                reward_result = self.reward_fn(new_batch, return_dict=True)
                                reward_tensor = reward_result["reward_tensor"]
                                reward_extra_infos_dict = reward_result["reward_extra_info"]
                            except Exception as e:
                                print(f"Error in reward_fn: {e}")
                                reward_tensor = self.reward_fn(new_batch)
                                reward_extra_infos_dict = {}

                            new_batch.batch["token_level_scores"] = reward_tensor
                            # debug_point()
                            # print(f"{list(reward_extra_infos_dict.keys())=}")
                            if reward_extra_infos_dict:
                                new_batch.non_tensor_batch.update(
                                    {k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                            # compute rewards. apply_kl_penalty if available
                            if self.config.algorithm.use_kl_in_reward:
                                new_batch, kl_metrics = apply_kl_penalty(new_batch, kl_ctrl=self.kl_ctrl_in_reward,
                                                                         kl_penalty=self.config.algorithm.kl_penalty)
                                metrics.update(
                                    kl_metrics)  # TODO: This will be cleared if we use multiple genenration batches
                            else:
                                new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                        if not self.config.algorithm.filter_groups.enable:
                            batch = new_batch
                        else:  # NOTE: When prompts after filtering is less than train batch size,
                            # we skip to the next generation batch
                            metric_name = self.config.algorithm.filter_groups.metric
                            if metric_name == "seq_final_reward":
                                # Turn to numpy for easier filtering
                                new_batch.non_tensor_batch["seq_final_reward"] = new_batch.batch[
                                    "token_level_rewards"].sum(dim=-1).numpy()
                            elif metric_name == "seq_reward":
                                new_batch.non_tensor_batch["seq_reward"] = new_batch.batch[
                                    "token_level_scores"].sum(
                                    dim=-1).numpy()

                            # Collect the sequence reward for each trajectory
                            prompt_uid2metric_vals = defaultdict(list)
                            for uid, metric_val in zip(new_batch.non_tensor_batch["uid"],
                                                       new_batch.non_tensor_batch[metric_name]):
                                prompt_uid2metric_vals[uid].append(metric_val)

                            prompt_uid2idxs = defaultdict(list)
                            for uids, meta_info in zip(new_batch.non_tensor_batch["uid"],
                                                       new_batch.non_tensor_batch['extra_info']):
                                prompt_uid2idxs[uids] = meta_info['index']

                            prompt_uid2metric_std = {}
                            for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                            # kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                            # std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                            kept_prompt_uids = []
                            for uid, std in prompt_uid2metric_std.items():
                                if std > 0 or len(prompt_uid2metric_vals[uid]) == 1:
                                    kept_prompt_uids.append(uid)
                                else:
                                    skiped_data.append({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx,
                                                        'metric': [_.item() for _ in prompt_uid2metric_vals[uid]]})
                                    dummy_sum = sum([_.item() for _ in prompt_uid2metric_vals[uid]])
                                    if dummy_sum > 0:
                                        self.train_dataset.update_difficulty(prompt_uid2idxs[uid], 1)
                                    else:
                                        self.train_dataset.update_difficulty(prompt_uid2idxs[uid], -1)

                            num_prompt_in_batch += len(kept_prompt_uids)

                            kept_traj_idxs = []
                            for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                                if traj_from_prompt_uid in kept_prompt_uids:
                                    kept_traj_idxs.append(idx)

                            new_batch = new_batch[kept_traj_idxs]
                            batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                            prompt_bsz = self.config.data.train_batch_size
                            if num_prompt_in_batch < prompt_bsz:
                                print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                                max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                                if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                    print(f"{num_gen_batches=}. Keep generating...")
                                    continue
                                else:
                                    raise ValueError(
                                        f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                            else:
                                # Align the batch
                                traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                                batch = batch[:traj_bsz]

                        # balance the number of valid tokens on each dp rank.
                        # Note that this breaks the order of data inside the batch.
                        # Please take care when you implement group based adv computation such as GRPO and rloo
                        if self.config.trainer.balance_batch:
                            self._balance_batch(batch, metrics=metrics)

                        # compute global_valid tokens
                        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"],
                                                                        dim=-1).tolist()

                        # recompute old_log_probs
                        with _timer("old_log_prob", timing_raw):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            batch = batch.union(old_log_prob)

                        if self.use_reference_policy:
                            # compute reference log_prob
                            with _timer("ref", timing_raw):
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                        # compute values
                        if self.use_critic:
                            with _timer("values", timing_raw):
                                values = self.critic_wg.compute_values(batch)
                                batch = batch.union(values)

                        with _timer("adv", timing_raw):
                            # compute advantages, executed on the driver process
                            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            )

                        # update critic
                        if self.use_critic:
                            with _timer("update_critic", timing_raw):
                                critic_output = self.critic_wg.update_critic(batch)
                            critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                            metrics.update(critic_output_metrics)

                        # implement critic warmup
                        if self.config.trainer.critic_warmup <= self.global_steps:
                            # update actor
                            with _timer("update_actor", timing_raw):
                                actor_output = self.actor_rollout_wg.update_actor(batch)
                            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                            metrics.update(actor_output_metrics)

                        if self.config.trainer.save_freq > 0 and (
                                is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                            with _timer("save_checkpoint", timing_raw):
                                self._save_checkpoint()

                            with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'),
                                      'w') as f:
                                json.dump(skiped_data, f)

                    # collect metrics
                    # debug_point()
                    metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                    # TODO: implement actual tflpo and theoretical tflpo
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                    timing_raw = defaultdict(float)  # clear timing

                    # difficulty check and rise
                    print(f"curr acc {np.mean(np.clip(batch.non_tensor_batch['acc'], 0, None)).item()}")
                    # cand_num_list = [for self.train_dataset[][_['index']] in batch.non_tensor_batch['extra_info']]

                    if self.global_steps >= 100:
                        name2acc_dict = {}
                        for acc, meta_info in zip(batch.non_tensor_batch['acc'],
                                                  batch.non_tensor_batch['extra_info']):
                            curr_name = meta_info['index']
                            if curr_name in name2acc_dict.keys():
                                name2acc_dict[curr_name] = max(name2acc_dict[curr_name], acc.item())
                            else:
                                name2acc_dict[curr_name] = acc.item()

                        for curr_name, curr_acc in name2acc_dict.items():
                            curr_delta = 1 if curr_acc > 0 else -1
                            self.train_dataset.update_difficulty(curr_name, curr_delta)

                    # moving_acc_list = np.concatenate(
                    #     [moving_acc_list, np.clip(batch.non_tensor_batch['acc'], 0, None)])
                    # if len(moving_acc_list) >= self.moving_avg_window_size:
                    #     moving_avg = np.mean(moving_acc_list[-self.moving_avg_window_size:])
                    #     if moving_avg >= self.difficulty_thr and self.train_dataset.curr_num_candidate < self.train_dataset.max_num_cand:
                    #         self._update_dataloader(self.train_dataset.curr_num_candidate + self.difficulty_step)
                    #         difficulty_flag = True
                    #         print('DIFFICULTY RISE!!!!!!!!!!')
                    #
                    #         metrics["train/num_gen_batches"] = num_gen_batches
                    #         batch = None
                    #         num_prompt_in_batch = 0
                    #         num_gen_batches = 0
                    #         moving_acc_list = np.array([])
                    #
                    #         # TODO: make a canonical logger that supports various backend
                    #         logger.log(data=metrics, step=self.global_steps)
                    #
                    #         progress_bar.update(1)
                    #         self.global_steps += 1
                    #         break

                    metrics["train/num_gen_batches"] = num_gen_batches
                    batch = None
                    num_prompt_in_batch = 0
                    num_gen_batches = 0

                    # TODO: make a canonical logger that supports various backend
                    logger.log(data=metrics, step=self.global_steps)

                    if is_last_step:
                        pprint(f"Final validation metrics: {last_val_metrics}")
                        progress_bar.close()
                        return

                    progress_bar.update(1)
                    self.global_steps += 1

                except Exception as e:
                    print(e)
                    continue

            with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'), 'w') as f:
                json.dump(skiped_data, f)

        return