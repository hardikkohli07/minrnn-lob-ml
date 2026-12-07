#!/bin/zsh
# Start P3 when the P2 window has finished, then P4 when P1 and P3 are done (at most two concurrent GPU runs).
# P4's engineered feature set = best of the F1/F2/F3 minGRU runs by cross-fitted validation MCC.
cd "$(dirname "$0")/../.."
Q=scripts/features/neural_queue.sh
R=results/features_neural_k10_s0
echo "waiting for P2 to finish..."; while [[ ! -e $R/mlp_F2_R100.json ]]; do sleep 30; done
$Q P3
echo "waiting for P1 to finish..."; while [[ ! -e $R/mingru_F1_T100.json ]]; do sleep 30; done
.venv/bin/python scripts/diagnostics/decision_rules.py --run-dir results/features_neural_k10_s0 | tee results/features_neural_k10_s0/decision_rules_before_P4.log
BEST=$(.venv/bin/python -c '
import json
d = json.load(open("results/features_neural_k10_s0/decision_rules_val.json"))
c = {k: v["threshold_cross_fitted"]["mcc"] for k, v in d.items() if k in ("mingru_F1_T100.json", "mingru_F2_T100.json", "mingru_F3_T100.json")}
print(max(c, key=c.get).split("_")[1].lower())')
echo "== best engineered feature set for P4: $BEST"
BEST_FS=$BEST $Q P4
echo "== P3 and P4 done. Press Enter to close."; read
