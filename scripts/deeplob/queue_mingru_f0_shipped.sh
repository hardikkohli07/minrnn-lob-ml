#!/bin/zsh
# Wait for the DeepLOB shipped-label run, then (re)run the interrupted minGRU-F0 shipped-label run.
cd "$(dirname "$0")/../.."
echo "waiting for deeplob_F0_shipped to finish..."
while [[ ! -e results/shipped_labels_k10_s0/deeplob_F0_shipped.json ]]; do sleep 30; done
scripts/deeplob/run_shipped_labels.sh A
