source activate /inspurfs/group/hexm/VL_data/envs/verl
cd verl


model_path=/public/home/qiult/projects/RL_KIVQA_verl_qlt/verl/verl_raw_data/ckpts/DAPO/stage2/label_prop_total_stage10_epdata500_dynFalse_corrTrue



out_model_name='label_prop_total_stage10_epdata500_dynFalse_corrTrue'


for step in 100; do

  python scripts/model_merger.py \
    --backend fsdp \
    --hf_model_path /inspurfs/group/hexm/VL_data/pretrained_models/Qwen2.5-VL-3B-Instruct \
    --local_dir ${model_path}/global_step_${step}/actor \
    --target_dir /public/home/qiult/projects/RL_KIVQA_verl_qlt/verl/verl_raw_data/ckpts/DAPO/stage2/label_prop_total_stage10_epdata500_dynFalse_corrTrue/merged/checkpoint-${step} \
    --copy_config
done

