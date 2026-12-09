# MANUS-Neural

MANUS (grasp capture with articulated 3D Gaussians) extended with **neural primitives** from "Splat the Net": each Gaussian's opacity is a tiny SIREN MLP (3→8→1, sine, omega=30) integrated in closed form along each pixel ray by a custom CUDA rasterizer.

## Git rules

- **Never add Claude attribution to commits or PRs.** No `Co-Authored-By: Claude`, no "Generated with Claude Code". Commits go under the user's own git identity only.
- Commit or push only when asked.
- Remotes: `origin` = the user's fork (`its-abdou/manus_neural`, HTTPS via `gh` credentials; their SSH key is not on GitHub). `upstream` = supervisor's repo (`BalthazarTack/manus_neural`). **Never push to `upstream`.**
- `correct_mlp_input` pulls from `upstream`, pushes to `origin` (`pushRemote`). It is the supervisor's latest branch; do own work on separate branches off `upstream/correct_mlp_input`.

## Layout (only what matters)

| Path | Role |
|---|---|
| `main.py` | Hydra + PyTorch Lightning entry. **In train mode it runs `rm -r *` in the output dir.** Also enables `set_detect_anomaly(True)` (slow). |
| `config/{OBJ,HAND}_GAUSSIAN.yaml`, `config/COMPOSITE.yaml` | Stage configs; shell scripts override them |
| `config/model/gaussian/gaussian.yaml` | LRs, densification, `n_neurons`, `omega` |
| `src/models/gaussian.py` | Per-Gaussian params incl. MLP: `_frequencies` (W1 8x3), `_phases` (b1), `_amplitudes` (W2), `_offsets` (b2) |
| `src/models/hand_gaussian.py` | Skinning weights (MANO voxel-grid init) |
| `src/modules/object.py` | Stage 1, static object (cano == posed) |
| `src/modules/hand_dynamic.py` | Stage 2, LBS from rest pose to each frame (`forward()`); `tf` is the per-Gaussian 4x4 |
| `src/modules/composite.py` | Stage 3, hand + object, contacts |
| `src/utils/gaussian_utils.py::render_gaussians` | Only caller of the CUDA rasterizer |
| `submodules/diff-gaussian-mlp-max-rasterization/cuda_rasterizer/mlp_kernels.cu` | SIREN forward/backward along a ray |
| `*_classic.py` | Original MANUS without MLP; legacy |
| `preprocess/`, `build_linux/`, `data/*.blend` | Tooling; ignore unless asked |

Pipeline: `scripts/train/train_object.sh SUBJECT` and `train_hands.sh SUBJECT EXP` (independent), then `composite.sh SUBJECT HAND_EXP results|eval`.

## Known issues on `correct_mlp_input`

These are the user's research work. Explain them when asked, but don't implement fixes unless explicitly asked.

1. **Canonical position fed to the MLP is wrong.** `o_tilde` (`mlp_kernels.cu:43`) is the camera position *relative to the Gaussian centre*, so the MLP was already translation-invariant. Using `cano_xyz` while `t0/t1` come from the posed Gaussian shifts MLP inputs by `(posed - cano)/radius` (huge). The real articulation problem is **rotation**: the MLP frame is world-aligned and does not rotate with the bone. Proper fix: pass per-Gaussian `R = tf[:, :3, :3]` and use `o = Rᵀ(cam - μ_posed)/r`, `d = Rᵀ·dir/r`.
2. `dL_dcano_means3D_view` is computed but discarded (`rasterize_points.cu:196`), so the MLP part of the position gradient is lost, for objects too.
3. If `cano_means3D` is empty, `cano_points_xyz_view` is never written (`forward_mlp.cu:397`), so the kernel reads uninitialized memory.
4. `third_party/glm` is gitignored and absent; clone `https://github.com/g-truc/glm` into `submodules/diff-gaussian-mlp-max-rasterization/third_party/glm` before building.

## Environment

Cloud workflow lives in `cloud/` (branch `cloud_setup`): `setup.sh` → `download_data.sh` → `smoke_test.sh`; see `cloud/README.md`. Training scripts take env overrides: `DATA_DIR`, `EXP_DIR`, `OBJS`, `MAX_STEPS`, `SKIP_INFERENCE=1`, `MANUS_DETECT_ANOMALY=0`. Hydra chdirs into the output dir, so data paths must be absolute.

- Needs an NVIDIA GPU (≥24 GB). The user's laptop has none; training runs on a cloud GPU.
- Python 3.10, PyTorch 2.0.1, CUDA 11.8, pytorch-lightning 2.0.1. `setup_env.sh` builds the *old* rasterizer; build the MLP one with `pip install .` inside `submodules/diff-gaussian-mlp-max-rasterization` (plus `simple-knn`).
- Data: public S3 `s3://manus-data/annotationsV1/` (`--no-sign-request`). Check sizes with `aws s3 ls --summarize --human-readable` before downloading; get only what a run needs.
- Scripts contain the supervisor's machine paths (`/media/rana/...`, `GRASP_PATH` in `composite.sh`); replace before running.
- Never point `output_dir` at anything worth keeping.
