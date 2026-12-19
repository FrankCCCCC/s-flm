#!/bin/bash
# Build the sfm conda env on scratch (Agent.md, "Anaconda Environment"); run inside a Run:AI pod, not on the login node.
set -euo pipefail
S=/mnt/lidiap-alignai/scratch/yctang
ENV=$S/conda/envs/sfm
REPO=$S/syc_workspace/s-flm
export PIP_CACHE_DIR=$S/conda/pip-cache TMPDIR=$S/conda/tmp HOME=/home/yctang PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
[ -x $ENV/bin/python ] || /home/yctang/miniconda3/bin/conda create -y -p $ENV python=3.12
# README.md's reference build: torch 2.7.0+cu128 and the FlashAttention wheel built for it (models/dit.py imports it)
CU128='torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128'
FLASH='https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
# the image has no git: lm-evaluation-harness from GitHub's archive instead of a clone
sed 's#^git+\(https://github.com/EleutherAI/lm-evaluation-harness\)$#\1/archive/refs/heads/main.zip#' $REPO/requirements.txt > $TMPDIR/sfm_requirements.txt
# numpy 1.x (pandas 2.2.1, scikit-learn 1.4.0) needs pyarrow < 18; the requirements pull the newest torch (CUDA 13)
# through timm's torchvision, so the cu128 build goes in last
$ENV/bin/pip install --no-input 'numpy<2' 'pyarrow==17.0.0' -r $TMPDIR/sfm_requirements.txt
$ENV/bin/pip install --no-input $CU128
$ENV/bin/pip install --no-input $FLASH
$ENV/bin/python -c "import torch, flash_attn, lightning, transformers, datasets, hydra; print('ENV_OK', torch.__version__, transformers.__version__)"
