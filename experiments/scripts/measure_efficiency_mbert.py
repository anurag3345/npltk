"""CPU speed and peak memory of the mBERT NER tier, measured like measure_efficiency.py.

Same input and protocol as the other rows of Table 11: the first 1,000 sentences of the
EverestNER test set, gold tokens, one sentence at a time, no batching, CPU only,
1 warm-up pass, then the median of 3 timed passes. Peak memory is the process's ru_maxrss.

The fine-tuned weights of the one mBERT run were not kept, so this builds
bert-base-multilingual-cased from its config with an 11-label token-classification head
(random weights). The network and the work per sentence are identical to the fine-tuned
model (same layers, same shapes; only the values of the weights differ), so speed, memory
and size on disk are the same.

Usage:  python scripts/measure_efficiency_mbert.py
Writes results/efficiency_mbert.json.
"""
import json
import os
import platform
import resource
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
N_SENT = int(os.environ.get("EFF_N", 1000))
MODEL = "bert-base-multilingual-cased"


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def main():
    sys.path.insert(0, HERE)
    import common as C
    os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf_cache"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

    sents = C.read_bio("test")[:N_SENT]
    tokens = [[w for w, _ in s] for s in sents]
    n_tok = sum(len(t) for t in tokens)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL, num_labels=11)
    model = AutoModelForTokenClassification.from_config(cfg).eval()
    load_s = time.time() - t0
    params = sum(p.numel() for p in model.parameters())

    @torch.no_grad()
    def fn(ws):
        enc = tok(ws, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=512)
        pred = model(**enc).logits.argmax(-1)[0].tolist()
        out, seen = [], set()
        for i, w in enumerate(enc.word_ids()):     # first sub-word of each word carries its tag
            if w is not None and w not in seen:
                seen.add(w)
                out.append(pred[i])
        return out

    for ws in tokens:
        fn(ws)
    times = []
    for _ in range(3):
        t = time.time()
        for ws in tokens:
            fn(ws)
        times.append(time.time() - t)
    dt = statistics.median(times)

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        tok.save_pretrained(d)
        disk = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))

    res = {"component": "ner_mbert", "model": MODEL, "disk_bytes": disk, "params": params,
           "load_s": round(load_s, 2), "sentences": len(tokens), "tokens": n_tok,
           "seconds": round(dt, 2), "sentences_per_s": round(len(tokens) / dt, 1),
           "tokens_per_s": round(n_tok / dt), "peak_rss_mb": round(rss_mb(), 1),
           "torch_threads": torch.get_num_threads(), "machine": platform.platform(),
           "processor": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "passes_s": [round(x, 2) for x in times]}
    with open(os.path.join(ROOT, "results", "efficiency_mbert.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
