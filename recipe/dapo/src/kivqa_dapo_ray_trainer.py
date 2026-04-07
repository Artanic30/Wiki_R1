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
    KIVQAGtSampleCurriculumDataset, KIVQACurriculumNoGtDatasetV2, KIVQACurriculumNoGtDatasetV3, \
    KIVQACurriculumNoGtDatasetV4, collate_fn, truncate_words
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from omegaconf import OmegaConf, open_dict
import ray
from scipy.stats import linregress


def debug_point():
    import torch.distributed as dist
    if dist.is_initialized():  # 检查是否已初始化分布式
        if dist.get_rank() == 0:
            import ipdb;
            ipdb.set_trace()
        dist.barrier()
    else:
        import ipdb;
        ipdb.set_trace()  # 单机模式直接进入调试


class KivqaRayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQADataset
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )

        print('!')

        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        print('!!')
        # debug_point()
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=4,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=sampler,
        )

        print('train data finish')

        self.val_dataset = dataset_cls(
            data_files=self.config.data.val_files,
            candidate_path=self.config.data.val_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )
        # consider the design of single controller with a large val dataset in multi-modal scenarios
        # may lead to oom issues
        val_batch_size = self.config.data.val_batch_size or len(self.val_dataset)
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=4,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        print('val data finish')

        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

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
        # debug_point()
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

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                try:
                    # debug_point()
                    metrics = {}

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
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:  # 这个if没有进入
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
                            if self.use_rm:  # 看来是没有reward model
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

                            print(f"{list(reward_extra_infos_dict.keys())=}")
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
                                new_batch.non_tensor_batch["seq_reward"] = new_batch.batch["token_level_scores"].sum(
                                    dim=-1).numpy()

                            # Collect the sequence reward for each trajectory
                            prompt_uid2metric_vals = defaultdict(list)
                            for uid, metric_val in zip(new_batch.non_tensor_batch["uid"],
                                                       new_batch.non_tensor_batch[metric_name]):
                                prompt_uid2metric_vals[uid].append(metric_val)

                            prompt_uid2metric_std = {}
                            for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                            kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                                                std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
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
                                # debug_point()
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
                        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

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

                        # # validate
                        # if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        #     with _timer("testing", timing_raw):
                        #         val_metrics: dict = self._validate()
                        #         if is_last_step:
                        #             last_val_metrics = val_metrics
                        #     metrics.update(val_metrics)

                        if self.config.trainer.save_freq > 0 and (
                                is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                            with _timer("save_checkpoint", timing_raw):
                                self._save_checkpoint()

                    # collect metrics
                    metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                    # TODO: implement actual tflpo and theoretical tflpo
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                    timing_raw = defaultdict(float)  # clear timing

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

        return


class KivqaRayDAPOGtTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    不知道用来干啥的但我估计也有问题
    """

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQAGtDataset
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
        )

        print('!')

        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)

        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get("seed", 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        print('!!')
        # debug_point()
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=4,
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
        # debug_point()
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

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                try:
                    metrics = {}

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
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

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
                            if self.use_rm:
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

                            print(f"{list(reward_extra_infos_dict.keys())=}")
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
                                new_batch.non_tensor_batch["seq_reward"] = new_batch.batch["token_level_scores"].sum(
                                    dim=-1).numpy()

                            # Collect the sequence reward for each trajectory
                            prompt_uid2metric_vals = defaultdict(list)
                            for uid, metric_val in zip(new_batch.non_tensor_batch["uid"],
                                                       new_batch.non_tensor_batch[metric_name]):
                                prompt_uid2metric_vals[uid].append(metric_val)

                            prompt_uid2metric_std = {}
                            for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                            kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                                                std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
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
                                # debug_point()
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
                        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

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

                    # collect metrics
                    metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                    # TODO: implement actual tflpo and theoretical tflpo
                    n_gpus = self.resource_pool_manager.get_n_gpus()
                    metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                    timing_raw = defaultdict(float)  # clear timing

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

        return


class KivqaRayCurriculumtNoGtDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def add_customized_para(self):
        self.moving_avg_window_size = self.config.data.run_config.moving_avg_window_size
        self.difficulty_step = self.config.data.run_config.difficulty_step
        self.difficulty_thr = self.config.data.run_config.difficulty_thr

        return

    def init_kalman_dist(self, history_acc):
        from .data_structure import SampleState

        with open(self.config.data.train_files, 'r') as f:
            train_anno = json.load(f)

        data_id2entity = {str(_['data_id']): _['wikipedia_url'] for _ in train_anno}
        data_id2acc = {str(_['data_id']): 0 for _ in train_anno}

        if history_acc is not None:
            data_id2acc = history_acc


        K = None
        if self.config.data.sampler.label_prop.enable:
            if os.path.exists(self.config.data.sampler.label_prop.path):
                print(f'load KB sim from {self.config.data.sampler.label_prop.path}')
                with open(self.config.data.sampler.label_prop.path, 'r') as f:
                    K = json.loads(f.read())

        extra_info = {
            'enable': self.config.data.sampler.label_prop.enable,
            'alpha': self.config.data.sampler.label_prop.hyperparameter.alpha,
            'max_iter': self.config.data.sampler.label_prop.hyperparameter.max_iter,
            'topk': self.config.data.sampler.label_prop.hyperparameter.topk,
            'ent_weight': self.config.data.sampler.label_prop.ent_weight,
        }
        SampleState.options(
            name="global_sample_state", lifetime="detached"
        ).remote(initial_acc_dict=data_id2acc, dataid2entity=data_id2entity, initial_correlation_dict=K,
                 extra_info=extra_info)


    def nonparam_label_propagation(self, K_mat, A_vec, alpha=0.8, max_iter=10, tol=1e-4, topk=10):
        """
        非参数 label propagation
        """
        # 行内保留 top-k（可选）
        topk_idx = np.argpartition(-K_mat, topk - 1, axis=1)[:, :topk]
        mask = np.zeros_like(K_mat, dtype=bool)
        row_idx = np.arange(K_mat.shape[0])[:, None]
        mask[row_idx, topk_idx] = True
        K_mat = np.where(mask, K_mat, 0.0)

        # 行归一化
        K_norm = K_mat / (K_mat.sum(axis=1, keepdims=True) + 1e-8)

        A_pred = A_vec.copy()
        for t in range(max_iter):
            A_new = alpha * K_norm @ A_pred + (1 - alpha) * A_vec
            if np.linalg.norm(A_new - A_pred) < tol:
                break
            A_pred = A_new

        # 使用 tanh 然后线性变换到 [0,1]
        # A_pred = (np.tanh(A_pred) + 1) / 2

        return A_pred
    def label_propagation(self, A_observed):
        data_status = ray.get_actor("global_sample_state")
        extra_info = ray.get(data_status.get.remote('extra_info'))

        if not extra_info['enable']:
            return None

        K = ray.get(data_status.get.remote('K'))
        dataid2entity = ray.get(data_status.get.remote('dataid2entity'))

        A = {k: 0 for k in dataid2entity.keys()}
        for k, v in A_observed.items():
            A[k] = v

        dataid2idx = {}
        for k, _ in A.items():
            dataid2idx[k] = len(dataid2idx)

        j = len(dataid2idx)
        A_vec = np.zeros(j)
        K_mat = np.zeros((j, j))

        for k, v in dataid2idx.items():
            A_vec[v] = A[k]

            for k2, v2 in dataid2idx.items():
                K_mat[v, v2] = K[dataid2entity[k]].get(dataid2entity[k2], 0.0)

        entity_pred_A = self.nonparam_label_propagation(K_mat, A_vec,
                                                   alpha=extra_info['alpha'],
                                                   max_iter=extra_info['max_iter'],
                                                   topk=extra_info['topk'])

        dataid2pred_acc = {}
        for data_id, idx in dataid2idx.items():
            dataid2pred_acc[data_id] = entity_pred_A[idx].item()

        return dataid2pred_acc






    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        # debug_point()
        dataset_cls = KIVQACurriculumNoGtDatasetV4
        nob_state = self.config.data.run_config.get("init_include_none_above", False)
        cand_num_state = self.config.data.run_config.get("init_difficulty", 1)

        history_acc = None
        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        if os.path.exists(local_latest_difficulty):
            print(f'resume info from: {local_latest_difficulty}')
            with open(local_latest_difficulty, 'r') as f:
                resume_state = json.load(f)
                cand_num_state = resume_state['curr_num_candidate']
                nob_state = resume_state['include_none_above']
                history_acc = resume_state['history_acc']

        self.init_kalman_dist(history_acc)

        print(f'init cand num: {cand_num_state}, init nob: {nob_state}')

        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=nob_state,
            init_difficulty_level=cand_num_state,
            sample_variance=self.config.data.sampler.variance,
            acc_mean=self.config.data.sampler.acc_mean,
            epoch_data=self.config.data.sampler.epoch_data,

        )

        self.train_dataset.select_data(ray.get_actor("global_sample_state"))
        # debug_point()
        # for dummy in tqdm(range(len(self.train_dataset))):
        #     self.train_dataset.__getitem__(dummy)
        # debug_point()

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
            num_workers=4,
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

    def _update_dataloader(self, curr_num_cand, add_nob=False):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQACurriculumNoGtDatasetV4
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=add_nob,
            init_difficulty_level=curr_num_cand,
            sample_variance=self.config.data.sampler.variance,
            acc_mean=self.config.data.sampler.acc_mean,
            epoch_data=self.config.data.sampler.epoch_data,
        )

        sample_state = ray.get_actor("global_sample_state")

        if self.config.data.sampler.label_prop.enable:
            data_id2acc = ray.get(sample_state.get.remote('A'))
            observed_A = ray.get(sample_state.get.remote('observed_dataid2acc'))

            # for k in observed_A.keys():
            #     observed_A[k] = 1
            extra_info = ray.get(sample_state.get.remote('extra_info'))
            if extra_info['enable'] and observed_A:
                label_prop_A = self.label_propagation(observed_A)
                print(f'label propagation mean: {sum(label_prop_A.values()) / len(label_prop_A.values())}')

                # with open('/public/home/qiult/projects/RL_KIVQA_verl_qlt/verl/verl_raw_data/ckpts/DAPO/Stage4/propTrue_entweight0.2_prop_topk20_epdata20_var0.01_ep200_w300_thr0.55_infoseek_evqa_merge_update/pred_acc.log', 'w') as f:
                #     f.write(json.dumps(label_prop_A, indent=2))

                w = extra_info['ent_weight']

                new_acc = {}
                for k, v in data_id2acc.items():
                    new_acc[k] = label_prop_A[k] * w + data_id2acc[k]


                    new_acc[k] = min(new_acc[k], 1)
                    new_acc[k] = max(new_acc[k], 0)


                data_id2acc = new_acc
                for k, v in observed_A.items():
                    data_id2acc[k] = v

                sample_state.update.remote('A', data_id2acc)
                sample_state.update.remote('observed_dataid2acc', {})

        # debug_point()
        self.train_dataset.select_data(sample_state)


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
            num_workers=4,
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
        nob_flag = False
        for difficulty_count in range(self.train_dataset.candidate_topk + 1):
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

                            print(
                                f"Before filter acc (include format) {np.mean(new_batch.non_tensor_batch['acc']).item()}")

                            # update the observation

                            data_status = ray.get_actor("global_sample_state")
                            dataid2obs = {}
                            for info, obs in zip(new_batch.non_tensor_batch['extra_info'],
                                                 new_batch.non_tensor_batch['acc']):
                                data_id = info['index']
                                if data_id not in dataid2obs:
                                    dataid2obs[data_id] = []
                                dataid2obs[data_id].append(obs)

                            history_acc = ray.get(data_status.get.remote('A'))
                            A_observed = ray.get(data_status.get.remote('observed_dataid2acc'))

                            mean_delta = []
                            for k, v in dataid2obs.items():

                                acc = max(sum(v) / len(v), 0)
                                # var = np.var(v)
                                mean_delta.append(acc - history_acc[k])

                                A_observed[k] = acc

                            mean_delta = sum(mean_delta) / len(mean_delta)
                            print(f'New observation mean delta: {mean_delta}')

                            data_status.update.remote('observed_dataid2acc', A_observed)

                            if not self.config.algorithm.filter_groups.enable:
                                batch = new_batch

                                # to log skip data with naive GRPO
                                if self.config.data.log_reward_data:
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

                                    # 新增：构建 uid -> 文本 的映射，便于写日志

                                    uid2text = {
                                        u: {"response": r}
                                        for u, r in zip(new_batch.non_tensor_batch["uid"],
                                                        new_batch.non_tensor_batch["pred"])
                                    }

                                    prompt_uid2metric_std = {}
                                    for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                        prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                                    # kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                                    # std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                                    kept_prompt_uids = []
                                    skip_rate = []
                                    for uid, std in prompt_uid2metric_std.items():
                                        if std > 0 or len(prompt_uid2metric_vals[uid]) == 1:
                                            kept_prompt_uids.append(uid)
                                            skip_rate.append(0)
                                        else:
                                            skiped_data.append({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx,
                                                                'metric': [_.item() for _ in prompt_uid2metric_vals[uid]]})

                                            if self.config.data.log_reward_data:
                                                with open(os.path.join(self.config.trainer.default_local_dir,
                                                                       'skip_info_analysis.jsonl'),
                                                          'a') as f:

                                                    f.write(json.dumps({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx,
                                                                    'metric': [_.item() for _ in prompt_uid2metric_vals[uid]],
                                                                    'response': uid2text[uid]['response']}) + '\n')
                                            skip_rate.append(1)
                                    print(f'skip_rate: {sum(skip_rate) / len(skip_rate)}')

                            else:

                                if batch is not None:
                                    # 检查键兼容性
                                    batch_keys = set(batch.batch.keys())
                                    new_batch_keys = set(new_batch.batch.keys())

                                    if batch_keys != new_batch_keys:
                                        print(f"Warning: Incompatible batch keys. Replacing batch.")
                                        print(f"Old keys: {batch_keys}")
                                        print(f"New keys: {new_batch_keys}")
                                        batch = new_batch
                                        raise KeyError

                            # NOTE: When prompts after filtering is less than train batch size,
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

                                uid2text = {
                                    u: {"response": r}
                                    for u, r in zip(new_batch.non_tensor_batch["uid"],
                                                    new_batch.non_tensor_batch["pred"])
                                }

                                prompt_uid2metric_std = {}
                                for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                    prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                                # kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if
                                # std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                                kept_prompt_uids = []
                                skip_rate = []
                                for uid, std in prompt_uid2metric_std.items():
                                    if std > 0 or len(prompt_uid2metric_vals[uid]) == 1:
                                        kept_prompt_uids.append(uid)
                                        skip_rate.append(0)
                                    else:
                                        skiped_data.append({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx,
                                                            'metric': [_.item() for _ in prompt_uid2metric_vals[uid]]})
                                        with open(os.path.join(self.config.trainer.default_local_dir,
                                                               'skip_info_analysis.jsonl'),
                                                  'a') as f:

                                            f.write(json.dumps({'id': prompt_uid2idxs[uid], 'epoch': epoch_idx, 'iter': self.global_steps,
                                                                'metric': [_.item() for _
                                                                           in prompt_uid2metric_vals[uid]],
                                                                'response': uid2text[uid]['response']}) + '\n')
                                        skip_rate.append(1)

                                print(f'skip_rate: {sum(skip_rate) / len(skip_rate)}')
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

                            if moving_avg >= self.difficulty_thr:
                                # case 1: 达到thr, cand数量没满
                                if self.train_dataset.curr_num_candidate < self.train_dataset.candidate_topk:
                                    self._update_dataloader(
                                        self.train_dataset.curr_num_candidate + self.difficulty_step)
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
                                # case 2: 达到thr, 尚未加入nob
                                elif self.train_dataset.curr_num_candidate >= self.train_dataset.candidate_topk and not nob_flag:
                                    self._update_dataloader(self.train_dataset.candidate_topk, add_nob=True)
                                    difficulty_flag = True
                                    nob_flag = True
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
                                # case3 达到thr，nob也加了，那不做处理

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
                        if self.global_steps % 25 == 0:
                            print(debug_sample)

                    except Exception as e:
                        print(e)
                        continue

            # only resample data, not updating difficulty
                self._update_dataloader(self.train_dataset.curr_num_candidate)

            with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'), 'w') as f:
                json.dump(skiped_data, f)

        return

    def _save_checkpoint(self):
        super()._save_checkpoint()
        data_status = ray.get_actor("global_sample_state")
        history_acc = ray.get(data_status.get.remote('A'))

        # latest difficulty level tracker (for atomic usage)
        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        with open(local_latest_difficulty, "w") as f:
            json.dump({'curr_num_candidate': self.train_dataset.curr_num_candidate,
                       'include_none_above': self.train_dataset.include_none_above,
                       'history_acc': history_acc}, f)

        return


class KivqaRayCurriculumtKalmanNoGtDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    说是kalman但其实并不打算用kalman写
    """

    def add_customized_para(self):
        self.moving_avg_window_size = self.config.data.run_config.moving_avg_window_size
        self.difficulty_step = self.config.data.run_config.difficulty_step
        self.difficulty_thr = self.config.data.run_config.difficulty_thr

        self.kalman_init_R = self.config.kalman_config.init_R
        self.kalman_init_Q = self.config.kalman_config.init_Q
        self.kalman_init_difficulty_distribution = self.config.kalman_config.init_difficulty_distribution

        self.batch_scale = self.config.trainer.batch_scale
        return

    def init_kalman_dist(self):
        from .type_cluster import cluster_words, cluster_types, cluster_acc
        from .data_structure import SharedDict
        assert self.train_dataset is not None

        qid2type = {}
        # debug_point()

        how_to_cluster = self.config.kalman_config.get('cluster_type', 'name')

        if how_to_cluster == 'intro':
            all_type = {}
            for item in self.train_dataset.annotation:
                curr_type = item['wikipedia_title']
                curr_qid = item['data_id']

                curr_kb_dict = self.train_dataset.kb_dict[item['wikipedia_url']]
                if 'KB_text' in curr_kb_dict.keys():
                    intro_part = truncate_words(curr_kb_dict['KB_text'], 80)
                else:
                    intro_part = truncate_words(curr_kb_dict['section_texts'][0], 80)
                intro_part = truncate_words(intro_part, 80)

                if curr_type not in all_type.keys():
                    all_type[curr_type] = intro_part

                qid2type[curr_qid] = curr_type

            print('begin clustering')
            num_cluster = self.config.kalman_config.get('num_cluster', 200)
            word_to_cluster, cluster_to_words = cluster_types(all_type, n_clusters=num_cluster)
            print('end clustering')

            self.qid2cluster = {}
            for qid, type_name in qid2type.items():
                curr_cluster = word_to_cluster[type_name]
                self.qid2cluster[qid] = curr_cluster

            all_cluster = list(cluster_to_words.keys())

            with open(os.path.join(self.config.trainer.default_local_dir, 'cluster_info.json'), 'w') as f:
                json.dump({'word2cluster': word_to_cluster, 'cluster2word': cluster_to_words}, f)

        elif how_to_cluster == 'name':
            all_type = []
            for item in self.train_dataset.annotation:
                curr_type = item['wikipedia_title']
                curr_qid = item['data_id']

                qid2type[curr_qid] = curr_type
                all_type.append(curr_type)

            all_type = list(set(all_type))
            print('begin clustering')
            num_cluster = self.config.kalman_config.get('num_cluster', 200)
            word_to_cluster, cluster_to_words = cluster_words(all_type, n_clusters=num_cluster)
            print('end clustering')

            self.qid2cluster = {}
            for qid, type_name in qid2type.items():
                curr_cluster = word_to_cluster[type_name]
                self.qid2cluster[qid] = curr_cluster

            all_cluster = list(cluster_to_words.keys())

            with open(os.path.join(self.config.trainer.default_local_dir, 'cluster_info.json'), 'w') as f:
                json.dump({'word2cluster': word_to_cluster, 'cluster2word': cluster_to_words}, f)

        elif how_to_cluster == 'acc_history':
            assert self.config.kalman_config.acc_cluster_config.acc_history_path is not None
            with open(self.config.kalman_config.acc_cluster_config.acc_history_path, 'r') as f:
                stage1_acc_history = json.load(f)

            num_cluster = self.config.kalman_config.get('num_cluster', 5)
            self.qid2cluster, cluster_to_data = cluster_acc(stage1_acc_history, num_cluster)
            all_cluster = list(cluster_to_data.keys())

            with open(os.path.join(self.config.trainer.default_local_dir, 'cluster_info.json'), 'w') as f:
                json.dump({'word2cluster': self.qid2cluster, 'cluster2word': cluster_to_data}, f)

        else:
            raise NotImplementedError

        # self.qid2cluster = {}
        # for qid, type_name in qid2type.items():
        #     curr_cluster = word_to_cluster[type_name]
        #     self.qid2cluster[qid] = curr_cluster
        #
        # all_cluster = list(cluster_to_words.keys())
        #
        cluster_var_dict = {key: [] for key in all_cluster}
        self.cluster_var_dict = SharedDict.remote(initial_dict=cluster_var_dict)

        cluster_acc_dict = {key: [] for key in all_cluster}
        self.cluster_acc_dict = SharedDict.remote(initial_dict=cluster_acc_dict)

        self.kalman_window_size = self.config.kalman_config.get('window_size', 10)
        self.score_algo = self.config.kalman_config.get('score_algo', 'naive')
        # debug_point()
        return

    def compute_importance_score(self, acc_history, var_history, algo='naive', others=None):
        if algo == 'naive':
            var_history = var_history[-self.kalman_window_size:]
            score = sum(var_history) / len(var_history)
            return score

        elif algo == 'ordinary':
            """
            计算当前样本类别的动态重要性分数（含噪声感知和能力门控）

            参数:
                acc_history  : 该类别的历史准确率列表（最近数据在末尾），e.g. [0.2, 0.3, 0.25]
                var_history  : 该类别的历史方差列表（与acc_history同长度）
                alpha       : variance权重（默认1.0）
                beta        : 错误率权重（默认1.0）
                lambda_     : 能力门控强度（默认5.0）
                global_val_acc: 模型当前全局验证集准确率（若未提供则跳过能力门控）

            返回:
                final_score : 重要性得分（越高表示越重要）
            """

            if len(acc_history) == 0 or len(var_history) == 0:
                return 0.5

            alpha = self.config.kalman_config.ordinary_algo_config.get('alpha', 1.)
            beta = self.config.kalman_config.ordinary_algo_config.get('beta', 1.)
            lambda_ = self.config.kalman_config.ordinary_algo_config.get('lambda_', 5.)
            global_val_acc = others.get('global_val_acc', None)

            eps = 1e-5  # 防止除零的小常数

            # --- 1. 基础分数计算 ---
            # 加权平均（近期权重高）
            def weighted_average(seq, gamma=0.9):
                weights = [gamma ** i for i in range(len(seq))][::-1]  # 最近的数据权重高
                return np.average(seq, weights=weights)

            var_ref = weighted_average(var_history)
            acc_ref = weighted_average(acc_history)
            error_ref = 1.0 - acc_ref

            # 归一化（假设已预计算全局最大最小值）
            global_var_min = min(var_history)  # 实践中应用整个数据集的统计
            global_var_max = max(var_history)
            global_error_min = min(1.0 - acc for acc in acc_history)
            global_error_max = max(1.0 - acc for acc in acc_history)

            var_norm = (var_ref - global_var_min) / (global_var_max - global_var_min + eps)
            error_norm = (error_ref - global_error_min) / (global_error_max - global_error_min + eps)

            base_score = (var_norm ** alpha) * (error_norm ** beta)

            # --- 2. 噪声感知衰减 ---
            # 计算近期acc趋势斜率（至少需要2个点）
            if len(acc_history) >= 2:
                slope, _, _, _, _ = linregress(np.arange(len(acc_history)), acc_history)
                HI = 1 / (1 + np.exp(-10 * slope))  # sigmoid转换斜率到[0,1]
            else:
                HI = 1.0  # 数据不足时默认健康

            noise_aware_score = base_score * HI

            # # --- 3. 能力匹配门控 ---
            # if global_val_acc is not None:
            #     threshold = 0.2  # 模型能力阈值（可调）
            #     CF = 1 / (1 + np.exp(-10 * (global_val_acc - threshold)))  # 能力系数
            #     final_score = noise_aware_score * (1 - np.exp(-lambda_ * CF * base_score))
            # else:
            #     final_score = noise_aware_score  # 未提供全局acc时跳过门控
            final_score = noise_aware_score  # 未提供全局acc时跳过门控

            return final_score.item()

        elif algo == 'simple':
            """
            计算当前样本类别的动态重要性分数（含噪声感知和能力门控）

            参数:
                acc_history  : 该类别的历史准确率列表（最近数据在末尾），e.g. [0.2, 0.3, 0.25]
                var_history  : 该类别的历史方差列表（与acc_history同长度）
                alpha       : variance权重（默认1.0）
                beta        : 错误率权重（默认1.0）
                lambda_     : 能力门控强度（默认5.0）
                global_val_acc: 模型当前全局验证集准确率（若未提供则跳过能力门控）

            返回:
                final_score : 重要性得分（越高表示越重要）
            """

            if len(acc_history) == 0 or len(var_history) == 0:
                return 0.5

            alpha = self.config.kalman_config.ordinary_algo_config.get('alpha', 1.)

            eps = 1e-5  # 防止除零的小常数

            # --- 1. 基础分数计算 ---
            # 加权平均（近期权重高）
            def weighted_average(seq, gamma=0.9):
                weights = [gamma ** i for i in range(len(seq))][::-1]  # 最近的数据权重高
                return np.average(seq, weights=weights)

            var_ref = weighted_average(var_history)

            # 归一化（假设已预计算全局最大最小值）
            global_var_min = min(var_history)  # 实践中应用整个数据集的统计
            global_var_max = max(var_history)

            var_norm = (var_ref - global_var_min) / (global_var_max - global_var_min + eps)
            base_score = var_norm ** alpha

            # --- 2. 噪声感知衰减 ---
            # 计算近期acc趋势斜率（至少需要2个点）
            if len(acc_history) >= 2:
                slope, _, _, _, _ = linregress(np.arange(len(acc_history)), acc_history)
                HI = 1 / (1 + np.exp(-10 * slope))  # sigmoid转换斜率到[0,1]
            else:
                HI = 1.0  # 数据不足时默认健康

            noise_aware_score = base_score * HI

            final_score = noise_aware_score  # 未提供全局acc时跳过门控

            return final_score.item()

        else:
            raise NotImplementedError

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        # debug_point()
        dataset_cls = KIVQACurriculumNoGtDatasetV2
        nob_state = self.config.data.run_config.get("init_include_none_above", False)
        cand_num_state = self.config.data.run_config.get("init_difficulty", 1)

        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        if os.path.exists(local_latest_difficulty):
            with open(local_latest_difficulty, 'r') as f:
                resume_state = json.load(f)
                cand_num_state = resume_state['curr_num_candidate']
                nob_state = resume_state['include_none_above']

        print(f'init cand num: {cand_num_state}, init nob: {nob_state}')

        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=nob_state,
            init_difficulty_level=cand_num_state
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
            num_workers=4,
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

    def _update_dataloader(self, curr_num_cand, add_nob=False):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQACurriculumNoGtDatasetV2
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=add_nob,
            init_difficulty_level=curr_num_cand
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
            num_workers=4,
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

        nob_flag = self.train_dataset.include_none_above
        importance_score_log = []
        global_acc = 0
        num_of_passed_samples_count = 0
        # debug_point()
        for difficulty_count in range(self.train_dataset.candidate_topk + 1):
            difficulty_flag = False
            for epoch_idx, epoch in enumerate(range(self.config.trainer.total_epochs)):
                print(f'this is epoch {epoch_idx}')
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
                                ###################### log cluster acc and global acc
                                qid2acc_dict = defaultdict(list)
                                for qid, acc_score in zip(new_batch.non_tensor_batch['index'],
                                                          new_batch.non_tensor_batch['acc']):
                                    qid2acc_dict[qid].append(acc_score)

                                for qid, acc_scores in qid2acc_dict.items():
                                    curr_acc = [max(0, _) for _ in acc_scores]
                                    curr_acc = sum(curr_acc) / len(curr_acc)
                                    qid2acc_dict[qid] = curr_acc

                                    # global acc part
                                    num_of_passed_samples_count += 1
                                    global_acc += curr_acc

                                    # cluster acc part
                                    curr_type = self.qid2cluster[qid]
                                    previous_state = ray.get(self.cluster_acc_dict.get.remote(curr_type))
                                    previous_state += [(curr_acc, self.global_steps)]
                                    ray.get(self.cluster_acc_dict.update.remote(curr_type, previous_state))

                                ###################### we skip to the next generation batch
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

                                kept_prompt_uids = []
                                for uid, std in prompt_uid2metric_std.items():
                                    curr_qid = prompt_uid2idxs[uid]
                                    curr_type = self.qid2cluster[curr_qid]
                                    previous_state = ray.get(self.cluster_var_dict.get.remote(curr_type))
                                    previous_state += [(std.item(), self.global_steps)]
                                    ray.get(self.cluster_var_dict.update.remote(curr_type, previous_state))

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

                                ###################### check batch sample number
                                # debug_point()
                                prompt_bsz = int(self.config.data.train_batch_size * self.batch_scale)
                                if num_prompt_in_batch < prompt_bsz:
                                    ###################### not enough sample
                                    print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                                    max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                                    if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                        print(f"{num_gen_batches=}. Keep generating...")
                                        continue
                                    else:
                                        raise ValueError(
                                            f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                                else:
                                    ###################### enough sample
                                    # Align the batch
                                    traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n

                                    ####################### sort for filter
                                    difficulty_score_list = []
                                    for curr_type in batch.non_tensor_batch['index']:
                                        curr_type = self.qid2cluster[curr_type]
                                        curr_var = ray.get(self.cluster_var_dict.get.remote(curr_type))
                                        curr_var = [_[0] for _ in curr_var]

                                        curr_acc = ray.get(self.cluster_acc_dict.get.remote(curr_type))
                                        curr_acc = [_[0] for _ in curr_acc]
                                        curr_diff_score = self.compute_importance_score(
                                            curr_acc, curr_var,
                                            algo=self.score_algo,
                                            others={'global_val_acc': global_acc / num_of_passed_samples_count})
                                        difficulty_score_list.append(curr_diff_score)

                                    difficulty_score_list = np.array(difficulty_score_list)
                                    # batch.non_tensor_batch['diff_score'] = difficulty_score_list

                                    sort_indices = np.argsort(difficulty_score_list)[::-1].copy()
                                    sort_indices = torch.from_numpy(sort_indices)
                                    batch.reorder(sort_indices)
                                    sorted_scores = difficulty_score_list[sort_indices]

                                    curr_importance_log = {'in': [], 'out': []}
                                    for curr_i, curr_s in zip(batch.non_tensor_batch['index'][:traj_bsz],
                                                              sorted_scores[:traj_bsz]):
                                        curr_importance_log['in'].append([curr_i, curr_s.item()])

                                    for curr_i, curr_s in zip(batch.non_tensor_batch['index'][traj_bsz:],
                                                              sorted_scores[traj_bsz:]):
                                        curr_importance_log['out'].append([curr_i, curr_s.item()])

                                    importance_score_log.append(curr_importance_log)

                                    batch = batch[:traj_bsz]

                            ###################### then to optimize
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

                                with open(os.path.join(self.config.trainer.default_local_dir,
                                                       'cluster_var_log.json'), 'w') as f:
                                    json.dump(ray.get(self.cluster_var_dict.get_all.remote()), f)

                                with open(os.path.join(self.config.trainer.default_local_dir,
                                                       'cluster_acc_log.json'), 'w') as f:
                                    json.dump(ray.get(self.cluster_acc_dict.get_all.remote()), f)

                                with open(os.path.join(self.config.trainer.default_local_dir,
                                                       'cluster_importance_score_log.json'), 'w') as f:
                                    json.dump(importance_score_log, f)

                        # collect metrics
                        metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                        metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                        # TODO: implement actual tflpo and theoretical tflpo
                        n_gpus = self.resource_pool_manager.get_n_gpus()
                        metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                        timing_raw = defaultdict(float)  # clear timing

                        ####################### difficulty check and rise
                        print(f"curr acc {np.mean(np.clip(batch.non_tensor_batch['acc'], 0, None)).item()}")
                        moving_acc_list = np.concatenate(
                            [moving_acc_list, np.clip(batch.non_tensor_batch['acc'], 0, None)])

                        if len(moving_acc_list) >= self.moving_avg_window_size:
                            moving_avg = np.mean(moving_acc_list[-self.moving_avg_window_size:])

                            if moving_avg >= self.difficulty_thr:
                                # case 1: 达到thr, cand数量没满
                                if self.train_dataset.curr_num_candidate < self.train_dataset.candidate_topk:
                                    self._update_dataloader(
                                        self.train_dataset.curr_num_candidate + self.difficulty_step)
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
                                # case 2: 达到thr, 尚未加入nob
                                elif self.train_dataset.curr_num_candidate >= self.train_dataset.candidate_topk and not nob_flag:
                                    self._update_dataloader(self.train_dataset.candidate_topk, add_nob=True)
                                    difficulty_flag = True
                                    nob_flag = True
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
                                # case3 达到thr，nob也加了，那不做处理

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
                        if self.global_steps % 25 == 0:
                            print(debug_sample)

                    except Exception as e:
                        print(e)
                        continue

            with open(os.path.join(self.config.trainer.default_local_dir, 'skip_info.json'), 'w') as f:
                json.dump(skiped_data, f)

            with open(os.path.join(self.config.trainer.default_local_dir, 'cluster_var_log.json'), 'w') as f:
                json.dump(ray.get(self.cluster_var_dict.get_all.remote()), f)

            with open(os.path.join(self.config.trainer.default_local_dir, 'cluster_acc_log.json'), 'w') as f:
                json.dump(ray.get(self.cluster_acc_dict.get_all.remote()), f)

            with open(os.path.join(self.config.trainer.default_local_dir, 'cluster_importance_score_log.json'),
                      'w') as f:
                json.dump(importance_score_log, f)

        return

    def _save_checkpoint(self):
        super()._save_checkpoint()
        # latest difficulty level tracker (for atomic usage)
        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        with open(local_latest_difficulty, "w") as f:
            json.dump({'curr_num_candidate': self.train_dataset.curr_num_candidate,
                       'include_none_above': self.train_dataset.include_none_above}, f)

        return


class KivqaRayCurriculumtFixStepNoGtDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    KivqaRayCurriculumtNoGtDAPOTrainer 的fix step 版本
    """

    def add_customized_para(self):
        self.moving_avg_window_size = self.config.data.run_config.moving_avg_window_size
        self.difficulty_step = self.config.data.run_config.difficulty_step
        self.difficulty_thr = self.config.data.run_config.difficulty_thr
        return

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        # debug_point()
        dataset_cls = KIVQACurriculumNoGtDatasetV2
        nob_state = self.config.data.run_config.get("init_include_none_above", False)
        cand_num_state = self.config.data.run_config.get("init_difficulty", 1)

        local_latest_difficulty = os.path.join(self.config.trainer.default_local_dir, "latest_difficulty.txt")
        if os.path.exists(local_latest_difficulty):
            with open(local_latest_difficulty, 'r') as f:
                resume_state = json.load(f)
                cand_num_state = resume_state['curr_num_candidate']
                nob_state = resume_state['include_none_above']

        print(f'init cand num: {cand_num_state}, init nob: {nob_state}')

        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=nob_state,
            init_difficulty_level=cand_num_state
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
            num_workers=4,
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

    def _update_dataloader(self, curr_num_cand, add_nob=False):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.import_utils import load_extern_type

        dataset_cls = KIVQACurriculumNoGtDatasetV2
        # debug_point()
        self.train_dataset = dataset_cls(
            data_files=self.config.data.train_files,
            candidate_path=self.config.data.train_candidate,
            tokenizer=self.tokenizer,
            processor=self.processor,
            config=self.config.data,
            include_none_above=add_nob,
            init_difficulty_level=curr_num_cand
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
            num_workers=4,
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
        nob_flag = False
        difficulty_rise_step = [50, 150, 250, 350, 450]
        for difficulty_count in range(self.train_dataset.candidate_topk + 1):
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
                        if len(difficulty_rise_step) > 0:

                            if self.global_steps >= difficulty_rise_step[0]:
                                difficulty_rise_step = difficulty_rise_step[1:]

                                # case 1: 达到thr, cand数量没满
                                if self.train_dataset.curr_num_candidate < self.train_dataset.candidate_topk:
                                    self._update_dataloader(
                                        self.train_dataset.curr_num_candidate + self.difficulty_step)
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
                                # case 2: 达到thr, 尚未加入nob
                                elif self.train_dataset.curr_num_candidate >= self.train_dataset.candidate_topk and not nob_flag:
                                    self._update_dataloader(self.train_dataset.candidate_topk, add_nob=True)
                                    difficulty_flag = True
                                    nob_flag = True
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
                                # case3 达到thr，nob也加了，那不做处理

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
                        if self.global_steps % 25 == 0:
                            print(debug_sample)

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
            json.dump({'curr_num_candidate': self.train_dataset.curr_num_candidate,
                       'include_none_above': self.train_dataset.include_none_above}, f)

        return
