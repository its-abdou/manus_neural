#!/bin/bash
# Quick end-to-end check on a GPU: download one object, train it for a few
# hundred steps, and print the loss/PSNR. Run after cloud/setup.sh.
#
# Usage:  bash cloud/smoke_test.sh [SUBJECT] [OBJ] [STEPS]   (defaults: subject0 bags2 500)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUBJECT="${1:-subject0}"
OBJ="${2:-bags2}"
STEPS="${3:-500}"
cd "$REPO"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "No GPU visible: switch the machine to a GPU first."; exit 1; }

# Hydra changes the working directory to the output dir, so paths must be absolute.
export DATA_DIR="$REPO/dataset"
[ -d "$DATA_DIR/$SUBJECT/objects/$OBJ" ] || bash cloud/download_data.sh "$SUBJECT" object "$OBJ"

export EXP_DIR="outputs/smoke/object"
export OBJS="$OBJ" MAX_STEPS="$STEPS" SKIP_INFERENCE=1 MANUS_DETECT_ANOMALY=0

start=$(date +%s)
bash scripts/train/train_object.sh "$SUBJECT"
secs=$(( $(date +%s) - start ))

METRICS="$EXP_DIR/$SUBJECT/$OBJ/logs/csv_logs/metrics.csv"
echo -e "\n=== Smoke test finished in ${secs}s for $STEPS steps ==="
echo "Estimated full run (25000 steps): ~$(( secs * 25000 / STEPS / 60 )) min"
if [ -f "$METRICS" ]; then
  python - "$METRICS" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
train = [r for r in rows if r.get("loss")]
val = [r for r in rows if r.get("val/psnr")]
for r in train[:1] + train[-1:]:
    print(f"step {r['step']:>6}  train loss {float(r['loss']):.4f}")
for r in val[:1] + val[-1:]:
    print(f"step {r['step']:>6}  val PSNR {float(r['val/psnr']):.2f}  SSIM {float(r.get('val/ssim') or 0):.3f}")
print("Healthy run: loss goes down and val PSNR rises (> ~25 dB).")
EOF
else
  echo "No metrics at $METRICS: check the log above."
fi
