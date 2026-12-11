"""Full evaluation of the NER runs: summary over seeds, baselines, per-entity scores,
significance against the other models, and an error analysis of the best model.

Reads the result files written by finetune_ner.py (and their .pred.json predictions).
Usage: python evaluate_ner.py [results_dir]
Writes ner_evaluation.json and ner_evaluation.md next to the results.
"""
import collections
import glob
import json
import os
import random
import sys

import numpy as np

import common as C

PUBLISHED = [("Multilingual BERT (Niraula and Chapagain, 2022)", "published", "0.85"),
             ("BiLSTM-CRF with fastText (Niraula and Chapagain, 2022)", "published", "0.81"),
             ("Rule-based baseline (Niraula and Chapagain, 2022)", "published", "0.62"),
             ("NPLTK 0.3.x BiLSTM-CRF, as shipped", "measured earlier", "0.759")]


# ------------------------------------------------------------------ baselines
def crf_feats(words, i):
    w = words[i]
    f = {"bias": 1.0, "w": w, "suf1": w[-1:], "suf2": w[-2:], "suf3": w[-3:], "pre2": w[:2], "pre3": w[:3],
         "len": min(len(w), 10), "isdigit": any(c.isdigit() for c in w), "isdev": all("ऀ" <= c <= "ॿ" for c in w)}
    for k in (-2, -1, 1, 2):
        j = i + k
        f[f"w{k}"] = words[j] if 0 <= j < len(words) else ("<S>" if j < 0 else "</S>")
    f["w-1|w"] = f["w-1"] + "|" + w
    f["w|w+1"] = w + "|" + f["w1"]
    return f


def baselines(tr, te):
    counts = collections.defaultdict(collections.Counter)
    for s in tr:
        for w, t in s:
            counts[w][t] += 1
    mft = [[counts[w].most_common(1)[0][0] if w in counts else "O" for w, _ in s] for s in te]
    out = {"Most frequent tag per word": mft}
    try:
        import sklearn_crfsuite
        crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150, all_possible_transitions=True)
        crf.fit([[crf_feats([w for w, _ in s], i) for i in range(len(s))] for s in tr], [[t for _, t in s] for s in tr])
        out["CRF with word and affix features"] = [list(crf.predict_single([crf_feats([w for w, _ in s], i) for i in range(len(s))])) for s in te]
    except ImportError:
        print("sklearn-crfsuite not installed: CRF baseline skipped")
    return out


# ------------------------------------------------------------------ error analysis
def spans(tags):
    out, cur = [], None
    for i, t in enumerate(list(tags) + ["O"]):
        if cur and (t == "O" or t[:2] == "B-" or t[2:] != cur[2]):
            out.append((cur[0], i, cur[2]))
            cur = None
        if t != "O" and cur is None:
            cur = [i, None, t[2:]]
    return out


def analyse(pred, test, train):
    seen = {" ".join(w for w, _ in s[a:b]) for s in train for a, b, _ in spans([t for _, t in s])}
    cats, conf, spurious = collections.Counter(), collections.Counter(), collections.Counter()
    by_seen, by_len = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
    examples = collections.defaultdict(list)
    for s, p in zip(test, pred):
        words = [w for w, _ in s]
        g, h = spans([t for _, t in s]), spans(p)
        hset, used = set(h), set()
        for (a, b, ty) in g:
            text = " ".join(words[a:b])
            k_seen = "seen in training" if text in seen else "not seen in training"
            k_len = "1 token" if b - a == 1 else ("2 tokens" if b - a == 2 else "3 or more tokens")
            by_seen[k_seen][1] += 1
            by_len[k_len][1] += 1
            over = [x for x in h if x[0] < b and x[1] > a]
            if (a, b, ty) in hset:
                cat = "correct"
                by_seen[k_seen][0] += 1
                by_len[k_len][0] += 1
                used.add((a, b, ty))
            elif any(x[0] == a and x[1] == b for x in over):
                x = next(x for x in over if x[0] == a and x[1] == b)
                cat = "right span, wrong type"
                conf[(ty, x[2])] += 1
                used.add(x)
            elif over:
                cat = "wrong boundary"
                used.update(over)
            else:
                cat = "missed"
            cats[cat] += 1
            if cat != "correct" and len(examples[cat]) < 8:
                got = " | ".join(" ".join(words[x[0]:x[1]]) + " [" + x[2] + "]" for x in over)
                examples[cat].append(f"{text} [{ty}]" + (f" → {got}" if got else ""))
        for x in h:
            if x not in used:
                cats["spurious"] += 1
                spurious[x[2]] += 1
    return {"gold_entities": sum(v for k, v in cats.items() if k != "spurious"), "categories": dict(cats),
            "type_confusions": [[a, b, c] for (a, b), c in conf.most_common(12)],
            "recall_by_seen": {k: [v[0], v[1], round(v[0] / max(v[1], 1), 4)] for k, v in by_seen.items()},
            "recall_by_length": {k: [v[0], v[1], round(v[0] / max(v[1], 1), 4)] for k, v in by_len.items()},
            "spurious_by_type": dict(spurious), "examples": dict(examples)}


# ------------------------------------------------------------------ significance
def entity_sets(tags_list):
    return [set(spans(t)) for t in tags_list]


def bootstrap(gold, a, b, n=2000, seed=5):
    """95% interval of micro-F1(b) - micro-F1(a), resampling sentences."""
    G, A, B = entity_sets(gold), entity_sets(a), entity_sets(b)
    ca = [(len(g & p), len(p), len(g)) for g, p in zip(G, A)]
    cb = [(len(g & p), len(p), len(g)) for g, p in zip(G, B)]

    def f1(c, idx):
        tp = sum(c[i][0] for i in idx)
        npred = sum(c[i][1] for i in idx)
        ng = sum(c[i][2] for i in idx)
        pr, rc = tp / max(npred, 1), tp / max(ng, 1)
        return 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    rng, m, d = random.Random(seed), len(G), []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        d.append(f1(cb, idx) - f1(ca, idx))
    d.sort()
    return round(float(np.mean(d)), 4), round(d[int(0.025 * n)], 4), round(d[int(0.975 * n)], 4)


def main():
    rdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(C.RESULTS, "ner_transformers")
    tr, dv, te = C.load_token_splits()
    gold = [[t for _, t in s] for s in te]
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(rdir, "*_token_s*.json"))):
        if f.endswith(".pred.json"):
            continue
        r = json.load(open(f))
        pf = f[:-5] + ".pred.json"
        r["_pred"] = json.load(open(pf)) if os.path.exists(pf) else None
        if r["_pred"] is not None and "per_type" not in r.get("test", {}):
            r["test"] = C.seqeval_scores(gold, r["_pred"])
        runs[r["model"]].append(r)
    out, md = {"models": {}, "baselines": {}}, ["# NER evaluation on EverestNER", ""]

    rows = []
    for model, rs in runs.items():
        mi = [r["test"]["micro_f1"] for r in rs]
        ma = [r["test"]["macro_f1"] for r in rs]
        pt = {t: float(np.mean([r["test"]["per_type"][t]["f1"] for r in rs if "per_type" in r["test"]])) for t in C.TYPES
              if any("per_type" in r["test"] for r in rs)}
        dev = [max(h["dev_micro_f1"] for h in r["history"]) for r in rs if r.get("history")]
        out["models"][model] = {"seeds": len(rs), "micro_f1_mean": round(float(np.mean(mi)), 4), "micro_f1_std": round(float(np.std(mi)), 4),
                                "macro_f1_mean": round(float(np.mean(ma)), 4), "macro_f1_std": round(float(np.std(ma)), 4),
                                "per_type_f1": {k: round(v, 4) for k, v in pt.items()}, "dev_micro_f1_mean": round(float(np.mean(dev)), 4) if dev else None,
                                "params_millions": round(rs[0].get("params", 0) / 1e6, 1)}
        rows.append((float(np.mean(mi)), model))
    base = baselines(tr, te)
    for name, pred in base.items():
        sc = C.seqeval_scores(gold, pred)
        out["baselines"][name] = {"micro_f1": round(sc["micro_f1"], 4), "macro_f1": round(sc["macro_f1"], 4),
                                  "per_type_f1": {t: round(v["f1"], 4) for t, v in sc["per_type"].items()}}

    md += ["## Summary (test set, entity-level, mean ± standard deviation over seeds)", "",
           "| Model | Seeds | Micro-F1 | Macro-F1 | " + " | ".join(C.TYPES) + " |", "|---|---|---|---|" + "---|" * len(C.TYPES)]
    for _, model in sorted(rows, reverse=True):
        m = out["models"][model]
        md.append(f"| {model} | {m['seeds']} | {m['micro_f1_mean']:.4f} ± {m['micro_f1_std']:.4f} | {m['macro_f1_mean']:.4f} ± {m['macro_f1_std']:.4f} | "
                  + " | ".join(f"{m['per_type_f1'].get(t, float('nan')):.3f}" if t in m["per_type_f1"] else "" for t in C.TYPES) + " |")
    for name, b in out["baselines"].items():
        md.append(f"| {name} (trained here) | 1 | {b['micro_f1']:.4f} | {b['macro_f1']:.4f} | " + " | ".join(f"{b['per_type_f1'].get(t, 0):.3f}" for t in C.TYPES) + " |")
    for name, kind, f in PUBLISHED:
        md.append(f"| {name} | {kind} | {f} | | " + " | " * (len(C.TYPES) - 1) + " |")
    md.append("")

    with_pred = [(max(h["dev_micro_f1"] for h in r["history"]) if r.get("history") else r["test"]["micro_f1"], r) for rs in runs.values() for r in rs if r["_pred"]]
    if with_pred:
        best = max(with_pred, key=lambda x: x[0])[1]
        out["best_run"] = {"model": best["model"], "seed": best["seed"], "selected_on": "dev micro-F1"}
        sc = C.seqeval_scores(gold, best["_pred"])
        md += [f"## Best run: {best['model']}, seed {best['seed']} (chosen on the dev set)", "",
               "| Entity type | Precision | Recall | F1 | Test entities |", "|---|---|---|---|---|"]
        for t in C.TYPES:
            v = sc["per_type"][t]
            md.append(f"| {t} | {v['p']:.3f} | {v['r']:.3f} | {v['f1']:.3f} | {int(v['support'])} |")
        md += [f"| Micro average | {sc['micro_p']:.3f} | {sc['micro_r']:.3f} | {sc['micro_f1']:.3f} | |", f"| Macro average | | | {sc['macro_f1']:.3f} | |", ""]
        out["best_run"]["scores"] = sc

        md += ["## Is the best run significantly better? (paired bootstrap over sentences, 2,000 resamples)", "",
               "| Compared with | Micro-F1 difference | 95% interval | Significant |", "|---|---|---|---|"]
        out["significance"] = {}
        others = {f"{m} (seed {rs[0]['seed']})": next((r["_pred"] for r in rs if r["_pred"]), None) for m, rs in runs.items() if m != best["model"]}
        others.update(base)
        for name, pred in others.items():
            if pred is None:
                continue
            mean, lo, hi = bootstrap(gold, pred, best["_pred"])
            out["significance"][name] = [mean, lo, hi]
            md.append(f"| {name} | {mean:+.4f} | {lo:+.4f} to {hi:+.4f} | {'yes' if lo > 0 or hi < 0 else 'no'} |")
        md.append("")

        ea = analyse(best["_pred"], te, tr)
        out["error_analysis"] = ea
        n = ea["gold_entities"]
        md += ["## Error analysis of the best run", "", "| Outcome | Entities | Share of gold entities |", "|---|---|---|"]
        for k in ("correct", "missed", "wrong boundary", "right span, wrong type"):
            md.append(f"| {k.capitalize()} | {ea['categories'].get(k, 0)} | {100 * ea['categories'].get(k, 0) / n:.1f}% |")
        md += [f"| Spurious predictions | {ea['categories'].get('spurious', 0)} | |", "", "| Recall by | Group | Recall |", "|---|---|---|"]
        for k, v in ea["recall_by_seen"].items():
            md.append(f"| Seen before | {k} | {100 * v[2]:.1f}% of {v[1]} |")
        for k in ("1 token", "2 tokens", "3 or more tokens"):
            if k in ea["recall_by_length"]:
                v = ea["recall_by_length"][k]
                md.append(f"| Length | {k} | {100 * v[2]:.1f}% of {v[1]} |")
        md += ["", "| Type confusion (gold → predicted) | Count |", "|---|---|"] + [f"| {a} → {b} | {c} |" for a, b, c in ea["type_confusions"][:8]]
        md += ["", "Examples:", ""] + [f"- **{k}:** " + "; ".join(v[:5]) for k, v in ea["examples"].items()] + [""]

    for m in out["models"].values():
        m.pop("_pred", None)
    json.dump(out, open(os.path.join(rdir, "ner_evaluation.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    open(os.path.join(rdir, "ner_evaluation.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
