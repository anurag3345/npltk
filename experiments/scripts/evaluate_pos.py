"""Full evaluation of the POS runs on the Nepali National Corpus.

Reads the result files written by train_pos.py and finetune_pos.py. Adds a lookup baseline
(most frequent tag per word) computed on the same split, a summary over seeds, accuracy on the
hand-tagged core sample against the automatically tagged parts, and the per-tag scores and
commonest confusions of the best run.

Usage: python evaluate_pos.py DATA_DIR [results_dir]
Writes pos_evaluation.json and pos_evaluation.md next to the results.
"""
import collections
import glob
import json
import os
import sys

import numpy as np

import train_pos as T

AUTO_PARTS = ("newspaper-journal", "books", "webtext")


def lookup_baseline(train, test):
    counts = collections.defaultdict(collections.Counter)
    for w, t, _ in train:
        for a, b in zip(w, t):
            counts[a][b] += 1
    default = collections.Counter(t for _, ts, _ in train for t in ts).most_common(1)[0][0]
    mft = {w: c.most_common(1)[0][0] for w, c in counts.items()}
    tags = sorted({t for _, ts, _ in train for t in ts} | {t for _, ts, _ in test for t in ts})
    t2i = {t: i for i, t in enumerate(tags)}
    pred = [[t2i[mft.get(a, default)] for a in w] for w, _, _ in test]
    return T.evaluate(test, None, pred, {i: t for t, i in t2i.items()}, set(counts))


def ms(v):
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}"


def main():
    data = sys.argv[1]
    rdir = sys.argv[2] if len(sys.argv) > 2 else "pos_results"
    sp = T.load(data)
    base = lookup_baseline(sp["train"], sp["test"])
    groups = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(rdir, "pos_*.json"))):
        if os.path.basename(f).startswith("pos_evaluation"):
            continue
        r = json.load(open(f))
        groups[(r.get("model") or f"Character-CNN BiLSTM-CRF ({r['size']})", r["train_sentences"])].append(r)

    out = {"split": {k: len(v) for k, v in sp.items()}, "lookup_baseline": base, "models": {}}
    md = ["# POS evaluation on the Nepali National Corpus", "",
          f"Split: {len(sp['train']):,} training, {len(sp['dev']):,} dev and {len(sp['test']):,} test sentences "
          f"({base['tokens']:,} test tokens), decided by a hash of each sentence.", "",
          "Most of this corpus was tagged automatically; only part of the core sample was tagged by hand. "
          "Accuracy on the core sample is therefore the figure closest to true accuracy; on the other parts it is "
          "agreement with the corpus's automatic tags.", "",
          "## Summary (test set, mean ± standard deviation over seeds)", "",
          "| Tagger | Training sentences | Seeds | Token accuracy | Macro-F1 | Unknown words | Sentence accuracy | Core sample | Other parts |",
          "|---|---|---|---|---|---|---|---|---|"]

    def other(t):
        return float(np.mean([t["by_part"][p] for p in AUTO_PARTS if p in t["by_part"]]))
    rows = []
    for (model, n), rs in groups.items():
        t = [r["test"] for r in rs]
        m = {"train_sentences": n, "seeds": len(rs), "token_accuracy": [x["token_accuracy"] for x in t], "macro_f1": [x["macro_f1"] for x in t],
             "unknown_word_accuracy": [x["unknown_word_accuracy"] for x in t], "sentence_accuracy": [x["sentence_accuracy"] for x in t],
             "core_sample": [x["by_part"].get("cs") for x in t], "other_parts": [other(x) for x in t],
             "params_millions": round(rs[0]["params"] / 1e6, 1), "tokens_per_second": int(np.mean([r.get("test_tokens_per_second", 0) for r in rs]))}
        out["models"][f"{model} | {n}"] = {k: (round(float(np.mean(v)), 4) if isinstance(v, list) else v) for k, v in m.items()}
        out["models"][f"{model} | {n}"]["token_accuracy_std"] = round(float(np.std(m["token_accuracy"])), 4)
        rows.append((np.mean(m["token_accuracy"]),
                     f"| {model} | {n:,} | {len(rs)} | {ms(m['token_accuracy'])} | {ms(m['macro_f1'])} | {ms(m['unknown_word_accuracy'])} | "
                     f"{ms(m['sentence_accuracy'])} | {ms(m['core_sample'])} | {ms(m['other_parts'])} |"))
    md += [r for _, r in sorted(rows, reverse=True)]
    md.append(f"| Lookup: most frequent tag per word | {len(sp['train']):,} | 1 | {base['token_accuracy']:.4f} | {base['macro_f1']:.4f} | "
              f"{base['unknown_word_accuracy']:.4f} | {base['sentence_accuracy']:.4f} | {base['by_part'].get('cs', 0):.4f} | {other(base):.4f} |")
    md += ["", "\"Unknown words\" are words that did not occur in the sentences that tagger was trained on, so the column is not "
           "directly comparable between taggers trained on different amounts of data.", ""]

    allruns = [r for rs in groups.values() for r in rs]
    if allruns:
        best = max(allruns, key=lambda r: max(h["dev_token_accuracy"] for h in r["history"]))
        out["best_run"] = best["name"]
        t = best["test"]
        md += [f"## Best run: {best['name']} (chosen on the dev set)", "",
               f"Token accuracy {t['token_accuracy']:.4f}; lookup baseline {base['token_accuracy']:.4f}; "
               f"difference {t['token_accuracy'] - base['token_accuracy']:+.4f}.", "",
               "| Corpus part | How it was tagged | Accuracy | Lookup baseline |", "|---|---|---|---|"]
        how = {"cs": "partly by hand", "newspaper-journal": "automatically", "books": "automatically", "webtext": "automatically"}
        for p in T.PARTS:
            if p in t["by_part"]:
                md.append(f"| {p} | {how[p]} | {t['by_part'][p]:.4f} | {base['by_part'].get(p, 0):.4f} |")
        pt = sorted(t["per_tag"].items(), key=lambda kv: -kv[1]["support"])
        md += ["", "### The 15 most frequent tags", "", "| Tag | Precision | Recall | F1 | Test tokens |", "|---|---|---|---|---|"]
        md += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']:,} |" for k, v in pt[:15]]
        weak = sorted([kv for kv in pt if kv[1]["support"] >= 500], key=lambda kv: kv[1]["f1"])[:12]
        md += ["", "### Weakest tags with at least 500 test tokens", "", "| Tag | Precision | Recall | F1 | Test tokens |", "|---|---|---|---|---|"]
        md += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']:,} |" for k, v in weak]
        rare = sum(1 for _, v in pt if v["support"] < 50)
        md += ["", f"{rare} of {len(pt)} tags have fewer than 50 test tokens; macro-F1 is sensitive to them.", "",
               "### Commonest confusions", "", "| Gold tag | Predicted | Count |", "|---|---|---|"]
        md += [f"| {g} | {h} | {c:,} |" for g, h, c in t["top_confusions"][:15]]
        md.append("")
    json.dump(out, open(os.path.join(rdir, "pos_evaluation.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    open(os.path.join(rdir, "pos_evaluation.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
