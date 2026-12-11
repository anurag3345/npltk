#!/bin/zsh
# Download model files directly (resumable) into models_local/<org>__<name>/.
cd "$(dirname "$0")/.."
for M in "$@"; do
  D="models_local/${M//\//__}"; mkdir -p "$D"
  FILES=$(curl -s -m 30 "https://huggingface.co/api/models/$M" | python3 -I -c "
import json,sys
f=[s['rfilename'] for s in json.load(sys.stdin)['siblings']]
w='model.safetensors' if 'model.safetensors' in f else 'pytorch_model.bin'
print(' '.join(x for x in f if x==w or ('/' not in x and x.endswith(('.json','.txt','.model')))))")
  for F in ${=FILES}; do
    curl -sL -C - --retry 8 --retry-delay 5 --connect-timeout 30 --speed-limit 20000 --speed-time 60 -o "$D/$F" "https://huggingface.co/$M/resolve/main/$F" || echo "FAILED $M $F"
  done
  echo "$M: $(du -sh "$D" | cut -f1)"
done
