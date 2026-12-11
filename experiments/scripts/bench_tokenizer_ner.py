"""Which tokenization is best for NER?  One NER model per tokenizer, same data, same features.

For each tokenizer T:
  1. tokenize the raw EverestNER training sentences with T;
  2. label T's tokens from the gold character spans (a token overlapping an entity is part of it);
  3. train a CRF on those tokens (identical features and settings for every T);
  4. tokenize the raw test sentences with T, predict, and turn predictions back into character spans;
  5. score exact character-span matches against the gold spans.

So every tokenizer gets a model trained on its own output; nothing depends on the benchmark's
own tokenization. A tokenizer that leaves case markers attached (नेपालको) cannot produce the
exact span of the entity inside the word (नेपाल), and loses that entity: this is the real cost
of not splitting, measured rather than assumed.

Also reported: tokens per sentence, share of gold entities whose boundaries fall on token
boundaries (the ceiling a perfect tagger could reach with that tokenizer), and speed.

Usage: python bench_tokenizer_ner.py
"""
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import sklearn_crfsuite

import common as C
import tok_common as T
import tok_systems as Y
from eval_pipeline import crf_feats
from segmenter import Segmenter


def label_tokens(offs, ents):
    """Token offsets + gold (start, end, type) spans -> BIO tags."""
    tags, prev = [], None
    for s, e in offs:
        hit = None
        for k, (es, ee, ty) in enumerate(ents):
            if s < ee and e > es:
                hit = (k, ty)
                break
        if hit is None:
            tags.append("O")
        else:
            tags.append(("I-" if prev == hit[0] else "B-") + hit[1])
        prev = hit[0] if hit else None
    return tags


def boundary_ceiling(data, tokenize):
    ok = tot = 0
    for text, ents in data:
        offs = tokenize(text)
        starts, ends = {s for s, _ in offs}, {e for _, e in offs}
        for es, ee, _ in ents:
            tot += 1
            ok += es in starts and ee in ends
    return ok / max(tot, 1)


def paired_bootstrap_f1(G, A, B, n=1000, seed=3):
    """95% interval of F1(B) - F1(A) over sentences."""
    def counts(P):
        return [(len(set(g) & set(p)), len(set(p)), len(set(g))) for g, p in zip(G, P)]

    def f1(c, idx):
        tp = sum(c[i][0] for i in idx)
        npred = sum(c[i][1] for i in idx)
        ng = sum(c[i][2] for i in idx)
        pr, rc = tp / max(npred, 1), tp / max(ng, 1)
        return 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    ca, cb, rng, m, d = counts(A), counts(B), random.Random(seed), len(G), []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        d.append(f1(cb, idx) - f1(ca, idx))
    d.sort()
    return round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)


def load_danfe():
    """DanfeNER (Nepali tweets; Niraula & Chapagain, 2023): official train and test sets."""
    def read(split):
        path = os.path.join(C.ROOT, "data", "ext", "danfe_ner", f"DanfeNER-{split}-char.txt")
        lines, out, i = open(path, encoding="utf-8").read().split("\n"), [], 0
        while i < len(lines):
            if lines[i].startswith("#tid") and i + 2 < len(lines):
                ents = json.loads(lines[i + 2]) if lines[i + 2].startswith("[") else []
                out.append((lines[i + 1], sorted((s, e, ty) for s, e, ty, _ in ents)))
                i += 3
            else:
                i += 1
        return out
    return read("train"), read("test")


def main():
    dataset = sys.argv[sys.argv.index("--dataset") + 1] if "--dataset" in sys.argv else "everest"
    if dataset == "danfe":
        train, test = load_danfe()
    else:
        train, _dev, test = C.load_char_splits()
    print(f"dataset={dataset} train={len(train)} test={len(test)} gold entities={sum(len(e) for _, e in test)}", flush=True)
    G = [set(e) for _, e in test]

    systems = {}
    for k, f in Y.baseline_systems().items():
        if k == "NLTK wordpunct":      # same behaviour as the other punctuation splitters here
            continue
        systems[k] = (lambda f: lambda t: Y.offsets_from_strings(t, f(t)))(f)
    import npltk.tokenizer as installed
    for label, pkg in (("NPLTK 0.3.3", installed), ("NPLTK new", Y.repo_tokenizer_pkg())):
        for m, tk in Y.npltk_objects(pkg).items():
            systems[f"{label} {m}"] = (lambda tk: lambda t: [(x.start, x.end) for x in tk.tokenize(t)])(tk)
    systems["Learned CRF segmenter (copies the benchmark's tokens)"] = Segmenter.load().tokenize

    res, preds = {}, {}
    for name, tok in systems.items():
        t0 = time.time()
        tr_offs = [tok(t) for t, _ in train]
        tok_time = time.time() - t0
        n_tok = sum(map(len, tr_offs))
        X = [[crf_feats([t[s:e] for s, e in offs], i) for i in range(len(offs))] for (t, _), offs in zip(train, tr_offs)]
        Y_ = [label_tokens(offs, ents) for (_, ents), offs in zip(train, tr_offs)]
        crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150, all_possible_transitions=True)
        crf.fit(X, Y_)
        P = []
        for text, _ in test:
            offs = tok(text)
            words = [text[s:e] for s, e in offs]
            tags = list(crf.predict_single([crf_feats(words, i) for i in range(len(words))])) if words else []
            P.append(C.tags_to_spans(tags, offs))
        sc = C.span_scores(G, P)
        preds[name] = P
        res[name] = {"precision": round(sc["micro_p"], 4), "recall": round(sc["micro_r"], 4),
                     "micro_f1": round(sc["micro_f1"], 4), "macro_f1": round(sc["macro_f1"], 4),
                     "per_type_f1": {k: round(v["f1"], 4) for k, v in sc["per_type"].items()},
                     "entity_boundary_ceiling": round(boundary_ceiling(test, tok), 4),
                     "tokens_per_sentence": round(n_tok / len(train), 2),
                     "tokens_per_second": round(n_tok / max(tok_time, 1e-9)),
                     "seconds": round(time.time() - t0)}
        r = res[name]
        print(f"{name:54s} P {r['precision']:.4f} R {r['recall']:.4f} F1 {r['micro_f1']:.4f} macro {r['macro_f1']:.4f} "
              f"ceiling {r['entity_boundary_ceiling']:.4f} tok/sent {r['tokens_per_sentence']:.1f} "
              f"{r['tokens_per_second']/1000:.0f}k tok/s", flush=True)

    ref = "NPLTK new word"
    if ref in preds:
        for name in preds:
            if name != ref:
                lo, hi = paired_bootstrap_f1(G, preds[name], preds[ref])
                res[name]["new_word_minus_this_f1_ci95"] = [lo, hi]
                print(f"   NPLTK new word - {name}: {res[ref]['micro_f1']-res[name]['micro_f1']:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")
    out_name = "tokenizer_ner_benchmark.json" if dataset == "everest" else f"tokenizer_ner_benchmark_{dataset}.json"
    with open(os.path.join(C.RESULTS, out_name), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
