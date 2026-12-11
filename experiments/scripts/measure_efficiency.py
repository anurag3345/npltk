"""Efficiency of each NPLTK component on CPU: size on disk, parameters, speed, peak memory.

Every component is measured in its own fresh Python process, so peak memory (RSS) belongs to
that component alone. Input: the first 1,000 sentences of the EverestNER test set. The
normalizer and tokenizer get the raw sentence text (tokens joined by spaces); the lemmatizer,
POS tagger and NER tagger get the gold tokens; the stop-word remover gets the word tokenizer's
output (made before timing starts). One sentence at a time, no batching, 1 warm-up pass.

Reported per component:
  disk_bytes        files the component loads (model weights or data files)
  params            trainable parameters (neural models only)
  load_s            time to construct the component
  sentences_per_s   over 1,000 sentences (median of 3 timed passes)
  tokens_per_s      same, counted in gold tokens
  rss_python_mb     process RSS before `import npltk`
  import_npltk_s    time of `import npltk` (PyTorch is loaded only when a tagger is first used)
  rss_after_imports_mb   process RSS after `import npltk`, before the component is built
  peak_rss_mb       peak RSS of the process (ru_maxrss)

Usage:
  PYTHONPATH=../npltk/src python scripts/measure_efficiency.py            (all components)
  python scripts/measure_efficiency.py --one normalizer                  (internal: one component)
Writes results/efficiency.json and results/efficiency.md.
"""
import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from common import REPO_SRC as REPO  # noqa: E402
PKG = os.path.join(REPO, "npltk")
# The released model files (half-precision weights), as `pip install npltk` downloads them.
# The 8 December 2026 run used the full-precision training checkpoints instead; its results are
# kept in results/efficiency_2026-12-08.json.
NER_SMALL = os.path.join(ROOT, "release_models", "npltk-ner-small-0.4.0.pt")
POS_SMALL = os.path.join(ROOT, "release_models", "npltk-pos-0.4.0.pt")
N_SENT = int(os.environ.get("EFF_N", 1000))
COMPONENTS = ["normalizer", "tokenizer_word", "lemmatizer", "stopwords", "pos_small", "ner_small"]


def rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3       # bytes on macOS, KiB on Linux


def current_rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return int(out.strip()) / 1024


def files_size(paths):
    total = 0
    for p in paths:
        if os.path.isdir(p):
            for d, _, fs in os.walk(p):
                total += sum(os.path.getsize(os.path.join(d, f)) for f in fs if "__pycache__" not in d)
        else:
            total += os.path.getsize(p)
    return total


def one(name):
    sys.path.insert(0, REPO)
    sys.path.insert(0, HERE)
    import common as C
    torch = None
    if name in ("pos_small", "ner_small"):        # the taggers need PyTorch; imported here for the thread count
        import torch
    sents = C.read_bio("test")[:N_SENT]
    tokens = [[w for w, _ in s] for s in sents]
    texts = [" ".join(t) for t in tokens]
    n_tok = sum(len(t) for t in tokens)
    rss_python = current_rss_mb()
    t_imp = time.time()
    import npltk                                  # loads PyTorch only for the taggers (imported above for them)
    import_s = time.time() - t_imp
    rss0 = current_rss_mb()
    params = None
    t0 = time.time()
    if name == "normalizer":
        from npltk.normalizer import build_normalizer
        comp = build_normalizer()
        disk = [os.path.join(PKG, "normalizer")]
        fn, inputs = comp.normalize, texts
    elif name == "tokenizer_word":
        from npltk import create_tokenizer
        comp = create_tokenizer(mode="word")
        disk = [os.path.join(PKG, "tokenizer", "data")]
        fn, inputs = comp.tokenize, texts
    elif name == "lemmatizer":
        from npltk import Lemmatizer
        comp = Lemmatizer()
        disk = [os.path.join(PKG, "lemmatizer", "data"), os.path.join(PKG, "tokenizer", "data")]
        fn, inputs = comp.lemmatize_many, tokens      # its cache is emptied before every timed pass
    elif name == "stopwords":
        from npltk import create_tokenizer
        from npltk.stop_word.remover import StopWordRemover
        tok = create_tokenizer(mode="word")
        pre = [tok.tokenize(t) for t in texts]
        rss0 = current_rss_mb()
        t0 = time.time()
        comp = StopWordRemover()
        disk = [os.path.join(PKG, "stop_word", "nepali_stopwords.txt")]
        fn, inputs = comp.remove, pre
    elif name == "pos_small":
        from npltk import POSTagger
        comp = POSTagger(model_path=POS_SMALL, device="cpu")
        disk = [POS_SMALL]
        params = sum(p.numel() for p in comp.model.parameters())
        fn, inputs = comp.tag, tokens
    elif name == "ner_small":
        from npltk import NERTagger
        comp = NERTagger(model_path=NER_SMALL, device="cpu")
        disk = [NER_SMALL]
        params = sum(p.numel() for p in comp.model.parameters())
        fn, inputs = comp._tagger.tag, tokens       # gold tokens straight to the network, like the POS row
    else:
        raise SystemExit(f"unknown component {name}")
    load_s = time.time() - t0

    for x in inputs:                       # warm-up pass
        fn(x)
    times = []
    for _ in range(3):
        if name == "lemmatizer":
            comp.cache.clear()
        t = time.time()
        for x in inputs:
            fn(x)
        times.append(time.time() - t)
    dt = statistics.median(times)
    return {"component": name, "disk_bytes": files_size(disk), "params": params, "load_s": round(load_s, 3),
            "sentences": len(inputs), "tokens": n_tok, "seconds": round(dt, 3),
            "sentences_per_s": round(len(inputs) / dt, 1), "tokens_per_s": round(n_tok / dt),
            "rss_python_mb": round(rss_python, 1), "import_npltk_s": round(import_s, 3),
            "rss_after_imports_mb": round(rss0, 1), "peak_rss_mb": round(rss_mb(), 1),
            "torch_threads": torch.get_num_threads() if torch else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one")
    args = ap.parse_args()
    if args.one:
        print(json.dumps(one(args.one)))
        return
    rows = []
    env = dict(os.environ, PYTHONPATH=REPO, CUDA_VISIBLE_DEVICES="")
    for c in COMPONENTS:
        p = subprocess.run([sys.executable, __file__, "--one", c], capture_output=True, text=True, env=env, cwd=ROOT)
        if p.returncode != 0:
            print(f"{c}: FAILED\n{p.stderr[-2000:]}", flush=True)
            rows.append({"component": c, "error": p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "failed"})
            continue
        r = json.loads(p.stdout.strip().splitlines()[-1])
        print(r, flush=True)
        rows.append(r)
    meta = {"machine": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
            "device": "cpu", "input": f"first {N_SENT} EverestNER test sentences, one at a time",
            "date": time.strftime("%Y-%m-%d %H:%M")}
    out = os.path.join(ROOT, "results")
    with open(os.path.join(out, "efficiency.json"), "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "components": rows}, fh, indent=1)
    lines = [f"# NPLTK efficiency on CPU\n", f"{meta['input']}; {meta['machine']}, Python {meta['python']}. "
             "Speed is the median of 3 timed passes after 1 warm-up pass. Peak memory is the whole process "
             "(Python and libraries included); RSS before is the process after `import npltk` and before the component was built. "
             "PyTorch is loaded only by the two taggers. The taggers use the released model files.\n",
             "| Component | Size on disk | Parameters | Load (s) | Sentences/s | Tokens/s | RSS before (MB) | Peak RSS (MB) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['component']} | failed: {r['error']} |||||||")
            continue
        size = f"{r['disk_bytes']/1e6:.2f} MB"
        par = f"{r['params']/1e6:.2f}M" if r["params"] else "–"
        lines.append(f"| {r['component']} | {size} | {par} | {r['load_s']} | {r['sentences_per_s']:,} | {r['tokens_per_s']:,} | "
                     f"{r['rss_after_imports_mb']} | {r['peak_rss_mb']} |")
    with open(os.path.join(out, "efficiency.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
