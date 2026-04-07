#!/usr/bin/env bash
# =============================================================
# Wiki-R1 Training Script
# Usage:
#   1. Set MODEL_PATH, CKPTS_DIR (or keep defaults)
#   2. Activate your conda environment
#   3. cd to the project root directory
#   4. bash exps/train_wiki_r1.sh
# =============================================================

set -e

export HYDRA_FULL_ERROR=1
ulimit -n 4096

# ===================== User Config =====================
# Model
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-VL-3B-Instruct"}

# GPU
NUMGPU=${NUMGPU:-4}
gpu=${gpu:-"0,1,2,3"}
NNODES=${NNODES:-1}

# Output
project_name='Wiki_R1'
exp_name=${EXP_NAME:-'default'}
CKPTS_DIR=${CKPTS_DIR:-"output/ckpts/${project_name}/${exp_name}"}

# ===================== Training Hyperparameters =====================
# PPO / GRPO
adv_estimator=grpo
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

# Clipping
clip_ratio_low=0.2
clip_ratio_high=0.28

# Sequence length
max_prompt_length=$((8000))
max_response_length=$((256))
enable_overlong_buffer=True
overlong_buffer_len=$((1024))
overlong_penalty_factor=1.0

# Loss
loss_agg_mode="token-mean"

# Filtering
enable_filter_groups=True
filter_groups_metric=acc
max_num_gen_batches=0

# Batch size
train_prompt_bsz=4
gen_prompt_bsz=$((train_prompt_bsz * 2))
n_resp_per_prompt=4
train_prompt_mini_bsz=4

# ===================== Curriculum & Label Propagation =====================
top_k_cand=5
window_size=300
diff_thr=0.552
epoch_data=800
acc_mean=0.5
variance=0.01
total_epoch=200

label_prop_enable=True
ent_weight=0.5
prop_topk=100
short_answer_prompt=True

# KB similarity matrix path (downloaded from HuggingFace)
kb_path=data/annotation/final_data_v2_kb_sim.json

# ===================== Sampling =====================
temperature=1.0
top_p=1.0
top_k=-1  # 0 for HF rollout, -1 for vLLM rollout
val_top_p=0.7

# ===================== Performance =====================
sp_size=1
use_dynamic_bsz=False
actor_ppo_max_token_len=$((max_prompt_length + max_response_length))
infer_ppo_max_token_len=$((max_prompt_length + max_response_length))
offload=True
gen_tp=${NUMGPU}

# ===================== Logging =====================
mkdir -p ${CKPTS_DIR}
export TENSORBOARD_DIR="${CKPTS_DIR}/tf_log"
my_log_dir="${CKPTS_DIR}/log.log"

# ===================== Launch Training =====================
CUDA_VISIBLE_DEVICES=${gpu} python3 -m recipe.dapo.src.main_kivqa_wiki_r1 \
    data.prompt_key=prompt \
    data.truncation='left' \
    ray_init.num_cpus=16 \
    data.short_answer_prompt=${short_answer_prompt} \
    data.sampler.variance=${variance} \
    data.sampler.acc_mean=${acc_mean} \
    data.sampler.epoch_data=${epoch_data} \
    data.sampler.label_prop.enable=${label_prop_enable} \
    data.sampler.label_prop.ent_weight=${ent_weight} \
    data.sampler.label_prop.hyperparameter.topk=${prop_topk} \
    data.sampler.label_prop.path=${kb_path} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.train_batch_size=${train_prompt_bsz} \
    data.run_config.use_kb_image=False \
    data.run_config.prompt_type=normal \
    data.run_config.candidate_topk=${top_k_cand} \
    data.run_config.moving_avg_window_size=${window_size} \
    data.run_config.difficulty_step=1 \
    data.run_config.difficulty_thr=${diff_thr} \
    data.run_config.init_include_none_above=False \
    data.run_config.init_difficulty=1 \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    algorithm.filter_groups.enable=${enable_filter_groups} \
    algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
    algorithm.filter_groups.metric=${filter_groups_metric} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    +actor_rollout_ref.model.override_config.attention_dropout=0. \
    +actor_rollout_ref.model.override_config.embd_pdrop=0. \
    +actor_rollout_ref.model.override_config.resid_pdrop=0. \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    reward_model.reward_manager=dapo \
    reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
    reward_model.overlong_buffer.len=${overlong_buffer_len} \
    reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=${NUMGPU} \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=False \
    trainer.test_freq=200 \
    trainer.save_freq=100 \
    trainer.total_epochs=${total_epoch} \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=auto \
    2>&1 | tee -a ${my_log_dir}
