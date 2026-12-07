#!/bin/zsh
# Task 3 (PREPARED, NOT LAUNCHED): minGRU without MLP, seed 0, horizon 10, four loss variants.
# Everything except --loss is identical to results/_archive_historical/corrected_k10_s0/mingru_no_mlp (20 epochs, patience 5,
# lr 1e-3, batch 256, d_model 64, 2 layers, expansion 2, dropout 0.1). Class frequencies come from training
# windows only (computed inside train.py). Test is NOT evaluated (--no-test).
#   LABELS=realigned scripts/diagnostics/class_weight_runs.sh      # or LABELS=forward (decide first)
#   LOSSES="ce logit_adjusted" ... to run a subset. Each run opens nothing; run it from a Terminal window.
set -e
cd "$(dirname "$0")/../.."
LABELS=${LABELS:?set LABELS=realigned or LABELS=forward}
LOSSES=${LOSSES:-"ce ce_isqrt ce_inv logit_adjusted"}
OUT=results/classweight_k10_s0_${LABELS}
mkdir -p $OUT
for L in ${=LOSSES}; do
  TAG=mingru_no_mlp_${L}
  if [[ -e $OUT/$TAG.json ]]; then echo "skip $TAG (done)"; continue; fi
  echo "== $TAG  labels=$LABELS"
  caffeinate -i .venv/bin/python -u train.py --model mingru --no-mlp --horizon 10 --seed 0 --epochs 20 \
    --protocol days6_7_8-10 --label-alignment $LABELS --purge conservative --loss $L --no-test \
    --device mps --out-dir $OUT --tag $TAG | tee $OUT/$TAG.log   # live progress line on stderr (screen only)
done
echo "== all done. Press Enter to close."; read
# Afterwards (validation only): argmax vs calibrated decision rules
#   .venv/bin/python scripts/diagnostics/decision_rules.py --run-dir $OUT
