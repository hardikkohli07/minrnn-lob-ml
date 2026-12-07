#!/bin/zsh
# Sequential A1 -> A2 -> A3 training for the Conv4/MLP ablation (k=10, seed 0, historical protocol).
# Skips a run whose JSON already exists; a failed run does not stop the next one.
cd "$(dirname "$0")/../.."
OUT=results/_archive_historical/ablation_k10_s0
PY=.venv/bin/python
COMMON=(--model minlstm --horizon 10 --seed 0 --epochs 20 --patience 5 --batch-size 256 --lr 1e-3
        --weight-decay 0.01 --clip 1.0 --d-model 64 --layers 2 --expansion 2 --dropout 0.1
        --forget-bias 0.0 --window 100 --eval-mode parallel --device mps --data fi2010
        --data-dir data/fi2010 --out-dir $OUT)
run() {
  local tag=$1; shift
  if [[ -f $OUT/$tag.json ]]; then echo "skip $tag (json exists)"; return; fi
  echo ">> $(date '+%F %T') $PY train.py ${COMMON[*]} --tag $tag $*" | tee -a $OUT/commands.txt
  $PY train.py "${COMMON[@]}" --tag $tag "$@" > $OUT/$tag.log 2>&1
  echo "<< $(date '+%F %T') $tag exit=$?" | tee -a $OUT/commands.txt
}
run A1_no_mlp --no-mlp
run A2_no_conv --no-conv
run A3_no_mlp_no_conv --no-mlp --no-conv
echo "ALL DONE $(date '+%F %T')"
