#!/bin/zsh
# Queued groups P3, P4, P4b (same settings as neural_matrix.sh). No pause between runs.
#   scripts/features/neural_queue.sh P3 | P4 | P4b        (P4 needs BEST_FS=f1|f2|f3)
set -e
cd "$(dirname "$0")/../.."
OUT=results/features_neural_k10_s0
mkdir -p $OUT
COMMON=(--horizon 10 --seed 0 --epochs 20 --patience 5 --protocol days6_7_8-10 --label-alignment forward
        --purge conservative --loss ce --select-by val_nll --no-test --device mps --out-dir $OUT)
run() {
  local TAG=$1; shift
  if [[ -e $OUT/$TAG.json ]]; then echo "skip $TAG (done)"; return; fi
  echo "== $TAG"
  caffeinate -i .venv/bin/python -u train.py "${COMMON[@]}" --tag $TAG "$@" | tee $OUT/$TAG.log
}
case $1 in
  P3)
    run mingru_F3_T100 --model mingru --no-mlp --features f3
    run mlp_F3_R20     --model mlp --features f3 --mlp-rows 20 ;;
  P4)  # benchmarks: DeepLOB on its original 40-feature input, conventional GRU on F0 and the best engineered set
    BEST=${BEST_FS:?set BEST_FS}
    run deeplob_F0     --model deeplob --features raw
    run gru_F0_T100    --model gru --no-mlp --features raw
    run gru_${BEST:u}_T100 --model gru --no-mlp --features $BEST ;;
  P4b) # additional controls (prepared; launch only when asked)
    run lstm_F0_T100         --model lstm --no-mlp --features raw
    run mingru_full_F0_T100  --model mingru --features raw
    run minlstm_full_F0_T100 --model minlstm --features raw ;;
  *) echo "usage: $0 P3|P4|P4b"; exit 1 ;;
esac
