#!/bin/zsh
# Quick local comparison of pre-trained models for POS tagging (30,000 training sentences, 2 epochs each).
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HOME="$PWD/../hf_cache"
for M in Sakonii/distilbert-base-nepali xlm-roberta-base Sakonii/deberta-base-nepali; do
  if ls ../results/pos/pos_${M//\//__}_s1_n30000.json >/dev/null 2>&1; then echo "skip $M"; continue; fi
  echo "=== $(date '+%H:%M') start $M"
  caffeinate -i ../.venv/bin/python finetune_pos.py --data ../data/ext/pos_naamii --model "$M" --train_limit 30000 --epochs 2 --bs 32 --seed 1 --out ../results/pos \
    2>&1 | grep --line-buffered -E "^\[[^t]|Error|error|Traceback"
done
echo "=== $(date '+%H:%M') finished"
