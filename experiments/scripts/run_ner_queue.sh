#!/bin/zsh
# Fine-tune each pre-trained model for NER, one after another. Finished runs are skipped,
# so the queue can be restarted safely:  zsh scripts/run_ner_queue.sh [mode] [seed]
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/hf_cache" PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=60
MODE=${1:-token}
SEED=${2:-1}
MODELS=(
  bert-base-multilingual-cased
  google/muril-base-cased
  xlm-roberta-base
  ai4bharat/IndicBERTv2-MLM-only
  Sakonii/deberta-base-nepali
  Sakonii/distilbert-base-nepali
)
mkdir -p results/ner_transformers logs
for M in $MODELS; do
  OUT="results/ner_transformers/${M//\//__}_${MODE}_s${SEED}.json"
  if [[ -f "$OUT" ]]; then echo "skip $M (done)"; continue; fi
  echo "=== $(date '+%H:%M') start $M"
  caffeinate -i .venv/bin/python scripts/finetune_ner.py --model "$M" --mode "$MODE" --seed "$SEED" --epochs 6 --patience 2 \
    2>&1 | grep --line-buffered -E "^\[[^t]|Error|error|Traceback"
done
echo "=== $(date '+%H:%M') queue finished"
