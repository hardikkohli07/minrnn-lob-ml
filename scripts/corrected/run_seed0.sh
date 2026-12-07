#!/bin/zsh
# Seed-0 run on the corrected FI-2010 protocol (results/data_audit/DATA_AUDIT.md, section 11).
#   scripts/corrected/run_seed0.sh minlstm      or      scripts/corrected/run_seed0.sh mingru
# Live progress prints in this terminal; the same output is saved to results/_archive_historical/corrected_k10_s0/<tag>.log
set -e
cd "$(dirname "$0")/../.."
MODEL=$1
TAG=${MODEL}_no_mlp
OUT=results/_archive_historical/corrected_k10_s0
if [[ -e $OUT/$TAG.json ]]; then echo "$OUT/$TAG.json exists; refusing to overwrite"; exit 1; fi
echo "== $TAG  (corrected protocol: days 1-6 / 7 / 8-10, realigned labels, conservative purge)"
caffeinate -i .venv/bin/python -u train.py --model $MODEL --no-mlp --horizon 10 --seed 0 --epochs 20 \
  --protocol days6_7_8-10 --label-alignment realigned --purge conservative \
  --device mps --out-dir $OUT --tag $TAG 2>&1 | tee $OUT/$TAG.log
echo "== $TAG finished. Press Enter to close."; read
