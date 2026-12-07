#!/bin/zsh
# Same models, same corrected split (train days 1-6, val day 7, exact stock-day segments, purge), but with the
# SHIPPED FI-2010 labels exactly as DeepLOB used them (label at the window's last row). Same Task-4 recipe:
# standard CE, AdamW + cosine, 20 epochs, patience 5, checkpoint on validation NLL. Test not evaluated here.
#   scripts/deeplob/run_shipped_labels.sh A    # minGRU (no MLP) F3, then minGRU (no MLP) F0
#   scripts/deeplob/run_shipped_labels.sh B    # DeepLOB F0
set -e
cd "$(dirname "$0")/../.."
OUT=results/shipped_labels_k10_s0
mkdir -p $OUT
COMMON=(--horizon 10 --seed 0 --epochs 20 --patience 5 --protocol days6_7_8-10 --label-alignment shipped
        --purge conservative --loss ce --select-by val_nll --no-test --device mps --out-dir $OUT --clean)
run() { local TAG=$1; shift
  if [[ -e $OUT/$TAG.json ]]; then echo "skip $TAG (done)"; return; fi
  printf '\e]0;%s\a' "$TAG"; echo; echo "== $TAG (shipped labels)"
  caffeinate -i .venv/bin/python -u train.py "${COMMON[@]}" --tag $TAG "$@" | tee $OUT/$TAG.log; }
case $1 in
  A) run mingru_F3_shipped --model mingru --no-mlp --features f3
     run mingru_F0_shipped --model mingru --no-mlp --features raw ;;
  B) run deeplob_F0_shipped --model deeplob --features raw ;;
  *) echo "usage: $0 A|B"; exit 1 ;;
esac
echo; echo "== group $1 done. Press Enter to close."; read
