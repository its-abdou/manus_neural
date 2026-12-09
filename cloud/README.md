# Running MANUS-Neural in the cloud

Same scripts for **Lightning AI Studios** and **AWS EC2**. Needs one NVIDIA GPU with 24 GB (L4 or A10G).

| Script | What it does | Needs a GPU? |
|---|---|---|
| `cloud/setup.sh` | conda env (Python 3.10, PyTorch 2.0.1, CUDA 11.8), packages, builds the MLP rasterizer + simple-knn | No |
| `cloud/download_data.sh` | Downloads only what you need from the public bucket `s3://manus-data` | No |
| `cloud/smoke_test.sh` | Trains one object for 500 steps, prints loss/PSNR and an estimated full-run time | **Yes** |

## 1. Get a machine

**Lightning AI:** create a Studio and keep it on the **CPU** machine for setup. Switch to **L4** only for training (Studio sidebar → compute).

**AWS:** region **us-east-1** (same as the dataset), `g6.2xlarge` or `g5.2xlarge`, *Deep Learning AMI (Ubuntu 22.04)*, 200 GB gp3 disk.

## 2. Setup (once)

```bash
git clone https://github.com/its-abdou/manus_neural.git && cd manus_neural
git switch cloud_setup
git remote add upstream https://github.com/BalthazarTack/manus_neural.git
bash cloud/setup.sh            # ~15-30 min, mostly compiling CUDA
conda activate manus
```

If Lightning refuses to create a new conda env, set up a Python 3.10 environment with conda yourself, activate it, and run `USE_ACTIVE_ENV=1 bash cloud/setup.sh`.

## 3. Smoke test (on the GPU)

```bash
conda activate manus
bash cloud/smoke_test.sh                 # subject0 / bags2 / 500 steps
```

## 4. Real runs

```bash
export DATA_DIR=$PWD/dataset MANUS_DETECT_ANOMALY=0 SKIP_INFERENCE=1

# Object (any of: aws s3 ls s3://manus-data/annotationsV1/subject0/objects/ --no-sign-request)
bash cloud/download_data.sh subject0 object mug1
OBJS="mug1" bash scripts/train/train_object.sh subject0

# Hand (large download: size is shown before it starts)
bash cloud/download_data.sh subject0 hand
bash scripts/train/train_hands.sh subject0 my_hand_exp
```

Use `nohup ... > train.log 2>&1 &` or `tmux` so training survives a closed browser or SSH session.

## Gotchas

- **`main.py` deletes everything in its output directory** when training. Never point `EXP_DIR` at anything you want to keep.
- Hydra changes the working directory to the output dir, so `DATA_DIR` must be an **absolute** path.
- `SKIP_INFERENCE=1` skips the novel-view step, which needs Blender.
- Composite (`scripts/train/composite.sh`) still has the supervisor's `GRASP_PATH` hard-coded: it needs their preprocessed grasp poses.
- **Stop the machine when idle.**
