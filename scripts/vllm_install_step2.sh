#!/bin/bash
# Step 2: 安装 vLLM 和 SGLang

source activate /inspurfs/group/hexm/VL_data/envs/verl_flow

export CUDA_HOME=/public/software/CUDA/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export MAX_JOBS=32

USE_MEGATRON=${USE_MEGATRON:-1}
USE_SGLANG=${USE_SGLANG:-1}

echo "========== Step 2: Installing vLLM and SGLang =========="

if [ $USE_SGLANG -eq 1 ]; then
    echo "Installing SGLang..."
    pip install "sglang[all]==0.5.2" --no-cache-dir
    pip install torch-memory-saver --no-cache-dir
fi

echo "Installing vLLM..."
pip install --no-cache-dir "vllm==0.8.2"

echo "========== Step 2 completed =========="
