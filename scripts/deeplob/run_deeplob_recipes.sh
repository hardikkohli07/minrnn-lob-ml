#!/bin/zsh
# DeepLOB on the corrected protocol with its published training recipes (validation only, test untouched).
#   scripts/deeplob/run_deeplob_recipes.sh paper     # Zhang et al. 2019: Adam lr 0.01, eps 1, batch 32,
#                                                    # stop when val accuracy has not improved for 20 epochs (≤100)
#   scripts/deeplob/run_deeplob_recipes.sh code      # official notebook: Adam lr 1e-4, batch 64, 50 epochs,
#                                                    # keep the best validation-loss model
# Go/no-go gates (best validation NLL so far; no-information NLL = 0.7479, earlier DeepLOB run = 0.7014):
#   epoch 10: <= 0.7350   (clearly learning)
#   epoch 20: <= 0.7014   (must beat our earlier DeepLOB recipe; official runs reached their best
#                          or near-best validation loss by epoch 10-21)
set -e
cd "$(dirname "$0")/../.."
OUT=results/deeplob_recipes_k10_s0
mkdir -p $OUT
COMMON=(--model deeplob --features raw --horizon 10 --seed 0 --protocol days6_7_8-10 --label-alignment forward
        --purge conservative --loss ce --optimizer adam --clip 0 --no-test --device mps --out-dir $OUT
        --gate 10:0.7350 --gate 20:0.7014 --gate-action stop --clean)
case $1 in
  paper) TAG=deeplob_paper_recipe
         ARGS=(--lr 0.01 --adam-eps 1 --batch-size 32 --epochs 100 --select-by val_acc --patience 20) ;;
  code)  TAG=deeplob_code_recipe
         ARGS=(--lr 0.0001 --adam-eps 1e-8 --batch-size 64 --epochs 50 --select-by val_nll --patience 1000) ;;
  *) echo "usage: $0 paper|code"; exit 1 ;;
esac
if [[ -e $OUT/$TAG.json ]]; then echo "$OUT/$TAG.json exists; refusing to overwrite"; exit 1; fi
printf '\e]0;%s\a' "$TAG"           # window title
clear
caffeinate -i .venv/bin/python -u train.py "${COMMON[@]}" "${ARGS[@]}" --tag $TAG | tee $OUT/$TAG.log
echo; echo "== $TAG finished. Press Enter to close."; read
