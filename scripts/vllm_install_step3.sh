#!/bin/bash
# Step 3: 安装基础 Python 包（使用预编译版本，避免编译）

source activate /inspurfs/group/hexm/VL_data/envs/verl_flow

export CUDA_HOME=/public/software/CUDA/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

echo "========== Step 3: Installing basic Python packages =========="

# 安装 transformers 和相关包（不需要编译的）
pip install "transformers[hf_xet]>=4.51.0" accelerate datasets peft hf-transfer

# 使用预编译的 numpy 和 pandas，避免从源码编译
pip install "numpy<2.0.0" --only-binary :all:
pip install "pandas<2.2.0" --only-binary :all:

# 其他依赖
pip install "pyarrow>=15.0.0" "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata
pip install ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11
pip install liger-kernel mathruler pytest py-spy pre-commit ruff tensorboard

echo "========== Step 3 completed =========="
