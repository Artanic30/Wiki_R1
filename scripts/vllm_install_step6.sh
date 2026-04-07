#!/bin/bash
# Step 6: 安装 TransformerEngine 和 Megatron (可选，安装很慢)

source activate /inspurfs/group/hexm/VL_data/envs/verl_flow

export CUDA_HOME=/public/software/CUDA/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export MAX_JOBS=32

USE_MEGATRON=${USE_MEGATRON:-1}

if [ $USE_MEGATRON -eq 1 ]; then
    echo "========== Step 6: Installing TransformerEngine and Megatron =========="
    echo "Notice: This step takes very long time, please be patient"
    
    pip install "onnxscript==0.3.1"
    NVTE_FRAMEWORK=pytorch pip3 install --no-deps git+https://github.com/NVIDIA/TransformerEngine.git@v2.6
    pip3 install --no-deps git+https://github.com/NVIDIA/Megatron-LM.git@core_v0.13.1
    
    echo "Installing cudnn python package..."
    pip install nvidia-cudnn-cu12==9.10.2.21
    
    echo "========== Step 6 completed =========="
else
    echo "========== Step 6 skipped (USE_MEGATRON=0) =========="
fi
