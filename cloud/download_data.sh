#!/bin/bash
# Download only the parts of the public MANUS-Grasps dataset a run needs.
# Bucket: s3://manus-data (us-east-1, public, no AWS account needed).
#
# Usage:
#   bash cloud/download_data.sh SUBJECT object OBJ   # one object (~100 MB) + its calibration
#   bash cloud/download_data.sh SUBJECT hand         # hand sequences (large: size is shown first)
#   bash cloud/download_data.sh SUBJECT size         # just print sizes of each folder
# SUBJECT is subject0, subject1 or subject2. Data goes to $DATA_DIR (default: <repo>/dataset).
# Set YES=1 to skip the confirmation for large downloads.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$(realpath -m "${DATA_DIR:-$REPO/dataset}")"
SUBJECT="${1:?subject (subject0|subject1|subject2)}"
WHAT="${2:?what (object|hand|size)}"
SRC="s3://manus-data/annotationsV1/$SUBJECT"
S3="aws s3 --no-sign-request"

size_of() { $S3 ls "$1" --recursive --summarize --human-readable | grep "Total Size" || true; }
fetch()   { echo "-> $1"; $S3 sync "$SRC/$1" "$DATA_DIR/$SUBJECT/$1" --only-show-errors; }

case "$WHAT" in
  object)
    OBJ="${3:?object name, e.g. bags2 (list: aws s3 ls $SRC/objects/ --no-sign-request)}"
    fetch "objects/$OBJ"
    fetch "calib.object"
    ;;
  hand)
    echo "actions_hdf5: $(size_of "$SRC/actions_hdf5/")"
    if [ "${YES:-0}" != "1" ]; then read -rp "Download it? [y/N] " a; [ "$a" = "y" ] || exit 1; fi
    fetch "actions_hdf5"
    fetch "calib.actions"
    $S3 cp "$SRC/mano_rest.pkl" "$DATA_DIR/$SUBJECT/" --only-show-errors
    $S3 cp "$SRC/mano_shape.npz" "$DATA_DIR/$SUBJECT/" --only-show-errors
    ;;
  size)
    for d in objects actions_hdf5 grasps evals; do echo "$d: $(size_of "$SRC/$d/")"; done
    ;;
  *) echo "unknown: $WHAT"; exit 1 ;;
esac
echo "Data in $DATA_DIR/$SUBJECT"
