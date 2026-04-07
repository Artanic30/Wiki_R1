#!/bin/bash
# Step 1: 基础环境设置和 PyTorch 相关

source activate /inspurfs/group/hexm/VL_data/envs/verl_flow

# CUDA Environment Setup
export CUDA_HOME=/public/software/CUDA/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export MAX_JOBS=32

echo "========== Step 1: Installing PyTorch and basic dependencies =========="

# 先安装 torch 和 torchvision（带 CUDA 支持）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo "========== Step 1 completed =========="
