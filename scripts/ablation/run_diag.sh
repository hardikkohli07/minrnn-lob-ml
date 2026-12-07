#!/bin/zsh
# A3 convergence diagnostic (seed 0, k=10). D1 = original 20-epoch schedule, early stopping disabled
# (control: epochs 1-9 should reproduce the original A3 run exactly). D2 = requested budget: 40 epochs,
# patience 12, min 20 epochs (LR schedule stretched to 40 epochs, so not comparable epoch-by-epoch).
cd "$(dirname "$0")/../.."
OUT=results/_archive_historical/ablation_k10_s0_diag
PY=.venv/bin/python
COMMON=(--model minlstm --horizon 10 --seed 0 --batch-size 256 --lr 1e-3 --weight-decay 0.01 --clip 1.0
        --d-model 64 --layers 2 --expansion 2 --dropout 0.1 --forget-bias 0.0 --window 100
        --eval-mode parallel --device mps --data fi2010 --data-dir data/fi2010 --out-dir $OUT
        --no-mlp --no-conv)
run() {
  local tag=$1; shift
  if [[ -f $OUT/$tag.json ]]; then echo "skip $tag (json exists)"; return; fi
  echo ">> $(date '+%F %T') $PY scripts/ablation/train_diag.py ${COMMON[*]} --tag $tag $*" | tee -a $OUT/commands.txt
  $PY scripts/ablation/train_diag.py "${COMMON[@]}" --tag $tag "$@" > $OUT/$tag.log 2>&1
  echo "<< $(date '+%F %T') $tag exit=$?" | tee -a $OUT/commands.txt
}
run D1_A3_e20_nostop --epochs 20 --patience 5 --min-epochs 20
run D2_A3_e40_p12_min20 --epochs 40 --patience 12 --min-epochs 20
echo "ALL DONE $(date '+%F %T')"
