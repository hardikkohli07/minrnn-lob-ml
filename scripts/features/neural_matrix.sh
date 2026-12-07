#!/bin/zsh
# Task 4B neural matrix (PREPARED, NOT LAUNCHED). Forward labels, h=10, seed 0, standard CE, 20 epochs,
# patience 5, checkpoint selection on validation NLL, test NOT evaluated. All runs use the identical
# 100-row eligible windows; history available to the model is controlled with --use-last-rows / --mlp-rows.
#   scripts/features/neural_matrix.sh P1        # priority group (P1, P2, P3); run one group per Terminal window
# Afterwards: .venv/bin/python scripts/diagnostics/decision_rules.py --run-dir results/features_neural_k10_s0
set -e
cd "$(dirname "$0")/../.."
OUT=results/features_neural_k10_s0
mkdir -p $OUT
COMMON=(--horizon 10 --seed 0 --epochs 20 --patience 5 --protocol days6_7_8-10 --label-alignment forward
        --purge conservative --loss ce --select-by val_nll --no-test --device mps --out-dir $OUT)
run() {   # tag, args...
  local TAG=$1; shift
  if [[ -e $OUT/$TAG.json ]]; then echo "skip $TAG (done)"; return; fi
  echo "== $TAG"
  caffeinate -i .venv/bin/python -u train.py "${COMMON[@]}" --tag $TAG "$@" | tee $OUT/$TAG.log
}
case $1 in
  P1)  # feature effect, recurrent model, full 100-row history (F0 = control, rerun under NLL selection)
    run mingru_F0_T100 --model mingru --no-mlp --features raw
    run mingru_F2_T100 --model mingru --no-mlp --features f2
    run mingru_F1_T100 --model mingru --no-mlp --features f1 ;;
  P2)  # information control on F2: same windows, history restricted
    run mingru_F2_T20  --model mingru --no-mlp --features f2 --use-last-rows 20
    run mlp_F2_R1      --model mlp --features f2 --mlp-rows 1
    run mlp_F2_R20     --model mlp --features f2 --mlp-rows 20
    run mlp_F2_R100    --model mlp --features f2 --mlp-rows 100 ;;
  P3)  # enhanced representation
    run mingru_F3_T100 --model mingru --no-mlp --features f3
    run mlp_F3_R20     --model mlp --features f3 --mlp-rows 20 ;;
  *) echo "usage: $0 P1|P2|P3"; exit 1 ;;
esac
echo "== group $1 done. Press Enter to close."; read
