#!/bin/bash
# Step 7: 修复 opencv

source activate /inspurfs/group/hexm/VL_data/envs/verl_flow

export CUDA_HOME=/public/software/CUDA/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

echo "========== Step 7: Fixing opencv =========="

pip install opencv-python
pip install opencv-fixer
python -c "from opencv_fixer import AutoFix; AutoFix()"

echo "========== Step 7 completed =========="
echo ""
echo "All installation steps completed!"
