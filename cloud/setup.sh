#!/bin/bash
# One-shot environment setup for MANUS-Neural on a cloud machine
# (Lightning AI Studio or AWS Deep Learning AMI). Works without a GPU,
# so on Lightning it can run on the free CPU machine.
#
# Usage:  bash cloud/setup.sh
# Env:    ENV_NAME=manus     conda env to create/use
#         USE_ACTIVE_ENV=1   install into the currently active env instead
#         TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"  GPUs to compile for (A100, A10G, L4/L40S)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-manus}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9}"

step() { echo -e "\n\033[1;32m==> $*\033[0m"; }

# --- 1. conda env (Python 3.10: PyTorch 2.0.1 has no wheels for >= 3.12) ---
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ "${USE_ACTIVE_ENV:-0}" != "1" ]; then
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    step "Creating conda env '$ENV_NAME' (python 3.10)"
    conda create -y -n "$ENV_NAME" python=3.10
  fi
  conda activate "$ENV_NAME"
fi
python -c 'import sys; assert sys.version_info[:2] <= (3, 11), f"Python {sys.version.split()[0]} is too new for torch 2.0.1; use a 3.10 env"'

# --- 2. PyTorch 2.0.1 + CUDA 11.8, and nvcc 11.8 to build the CUDA extensions ---
step "Installing PyTorch 2.0.1 (cu118) and the CUDA 11.8 compiler"
conda install -y pytorch==2.0.1 torchvision==0.15.2 pytorch-cuda=11.8 -c pytorch -c nvidia
conda install -y -c "nvidia/label/cuda-11.8.0" cuda-nvcc cuda-cudart-dev cuda-libraries-dev
export CUDA_HOME="$CONDA_PREFIX"

# --- 3. Python packages (setup_env.sh list + imports it was missing) ---
step "Installing Python packages"
pip install "numpy<2" "setuptools==59.5.0" pytorch-lightning==2.0.1 hydra-core omegaconf \
  easydict joblib opencv-python natsort h5py scikit-learn scipy termcolor imageio trimesh \
  plotly matplotlib pymeshlab scikit-image taichi lpips colorama tqdm plyfile pysdf \
  ffmpeg-python awscli

# --- 4. CUDA extensions: the neural (MLP) rasterizer + simple-knn ---
RAST="$REPO/submodules/diff-gaussian-mlp-max-rasterization"
if [ ! -d "$RAST/third_party/glm" ]; then
  step "Fetching glm (header-only math lib, not tracked in the repo)"
  git clone --depth 1 https://github.com/g-truc/glm.git "$RAST/third_party/glm"
fi
step "Building diff-gaussian-mlp-max-rasterization (for arch $TORCH_CUDA_ARCH_LIST)"
pip install --no-build-isolation "$RAST"

if [ ! -d "$REPO/submodules/simple-knn" ]; then
  git clone --depth 1 https://gitlab.inria.fr/bkerbl/simple-knn.git "$REPO/submodules/simple-knn"
fi
step "Building simple-knn"
pip install --no-build-isolation "$REPO/submodules/simple-knn"

# --- 5. Check ---
step "Checking imports"
cd /tmp
python - <<'EOF'
import torch
import diff_gaussian_mlp_max_rasterization, simple_knn._C, pytorch_lightning, lpips, pysdf
print("torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (fine for setup)")
print("All imports OK")
EOF
echo -e "\nDone. Activate with:  conda activate $ENV_NAME"
