#!/bin/bash
# Step 5: 安装 FlashAttention 和 FlashInfer

source activate /inspurfs/group/hexm/VL_data/envs/verl_flow

export CUDA_HOME=/public/software/CUDA/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export MAX_JOBS=32

echo "========== Step 5: Installing FlashAttention and FlashInfer =========="

# Install flash-attn-2.8.1 (cxx11abi=False)
echo "Downloading and installing FlashAttention..."
wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
pip install --no-cache-dir flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl

echo "Installing FlashInfer..."
pip install --no-cache-dir flashinfer-python==0.3.1

echo "========== Step 5 completed =========="
