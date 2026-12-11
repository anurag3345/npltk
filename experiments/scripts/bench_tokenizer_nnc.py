"""Tokenizers against the Nepali National Corpus (Nelralec tagset).

The NNC is the standard POS-tagged corpus of Nepali; its tokens were defined by linguists
(case markers, plural and postpositions are separate tokens). Written text is rebuilt from
it by re-attaching the bound markers (see nnc_common.written_form).

Part 1  Word segmentation from written text, scored against the NNC tokens.
        Reported on written words made of Devanagari letters only, so that differences in
        how tools treat numbers and punctuation do not enter:
          - words the NNC splits (stem + markers): share segmented exactly as in the NNC
          - words the NNC keeps whole: share left whole
          - all words: share segmented exactly; and token-level F1
Part 2  POS tagging from written text. One CRF tagger is trained on NNC tokens; test
        sentences are tokenized by each tokenizer and tagged; a token counts as correct
        when both its span and its tag match the NNC.

Usage: python bench_tokenizer_nnc.py [--no-pos]
"""
import collections
import json
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import sklearn_crfsuite

import common as C
import nnc_common as N
import tok_common as T
import tok_systems as Y
from segmenter import Segmenter

N.BOUND["IKX"] = {"कै"}
DEVWORD = re.compile(r"^[ऀ-ॣ॰-ॿ‌‍]+$")
PER_PART = 4000


def systems():
    out = {}
    for k, f in Y.baseline_systems().items():
        if k != "NLTK wordpunct":
            out[k] = (lambda f: lambda t: Y.offsets_from_strings(t, f(t)))(f)
    import npltk.tokenizer as installed
    for label, pkg in (("NPLTK 0.3.3", installed), ("NPLTK new", Y.repo_tokenizer_pkg())):
        for m, tk in Y.npltk_objects(pkg).items():
            out[f"{label} {m}"] = (lambda tk: lambda t: [(x.start, x.end) for x in tk.tokenize(t)])(tk)
    out["Learned CRF segmenter (trained on EverestNER tokens)"] = Segmenter.load().tokenize
    return out


def seg_scores(data, tok):
    """data: list of (text, gold offsets)."""
    split_ok = split_n = whole_ok = whole_n = tp = ng = npred = 0
    for text, gold in data:
        pred = tok(text)
        gset, pset = set(gold), set(pred)
        for (s, e) in T.chunks(text):
            if not DEVWORD.match(text[s:e]):
                continue
            g = sorted(x for x in gset if s <= x[0] < e)
            p = sorted(x for x in pset if s <= x[0] < e)
            tp += len(set(g) & set(p))
            ng += len(g)
            npred += len(p)
            if len(g) > 1:
                split_n += 1
                split_ok += g == p
            else:
                whole_n += 1
                whole_ok += g == p
    pr, rc = tp / max(npred, 1), tp / max(ng, 1)
    return {"split_words_exact": round(split_ok / max(split_n, 1), 4), "whole_words_kept": round(whole_ok / max(whole_n, 1), 4),
            "all_words_exact": round((split_ok + whole_ok) / max(split_n + whole_n, 1), 4),
            "token_f1": round(2 * pr * rc / (pr + rc) if pr + rc else 0.0, 4),
            "n_split_words": split_n, "n_whole_words": whole_n}


def pos_feats(words, i):
    w = words[i]
    f = {"b": 1.0, "w": w, "s1": w[-1:], "s2": w[-2:], "s3": w[-3:], "s4": w[-4:], "p1": w[:1], "p2": w[:2], "p3": w[:3],
         "len": min(len(w), 8), "dig": any(c.isdigit() for c in w), "dev": bool(DEVWORD.match(w))}
    f["w-1"] = words[i - 1] if i > 0 else "<S>"
    f["w+1"] = words[i + 1] if i + 1 < len(words) else "</S>"
    f["w-2"] = words[i - 2] if i > 1 else "<S>"
    f["w+2"] = words[i + 2] if i + 2 < len(words) else "</S>"
    f["s2-1"] = f["w-1"][-2:]
    f["s2+1"] = f["w+1"][-2:]
    return f


def main():
    do_pos = "--no-pos" not in sys.argv
    res = {"segmentation": {}, "pos": {}}
    test = {p: N.sample(p, PER_PART, seed=17) for p in N.PARTS}
    sysms = systems()

    # ---------------- Part 1
    pooled = []
    for part, sents in test.items():
        data = [N.written_form(w, t) for w, t in sents]
        pooled += data
        res["segmentation"][part] = {}
        for name, tok in sysms.items():
            res["segmentation"][part][name] = seg_scores(data, tok)
    res["segmentation"]["all four parts"] = {}
    for name, tok in sysms.items():
        r = seg_scores(pooled, tok)
        res["segmentation"]["all four parts"][name] = r
        print(f"SEG {name:52s} split words exact {r['split_words_exact']:.4f}  whole words kept {r['whole_words_kept']:.4f}  "
              f"all words {r['all_words_exact']:.4f}  token F1 {r['token_f1']:.4f}", flush=True)
    r = next(iter(res["segmentation"]["all four parts"].values()))
    print(f"    ({len(pooled)} sentences; {r['n_split_words']} words the NNC splits, {r['n_whole_words']} it keeps whole)")
    for part in N.PARTS:
        print(f"SEG by part [{part}] all-words exact: " + " | ".join(
            f"{n.replace('NPLTK ', '')[:22]} {res['segmentation'][part][n]['all_words_exact']:.3f}" for n in sysms), flush=True)
    with open(os.path.join(C.RESULTS, "tokenizer_nnc.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    if not do_pos:
        return

    # ---------------- Part 2
    held = {(tuple(w)) for sents in test.values() for w, _ in sents}
    train = []
    for part in N.PARTS:
        for w, t in N.sample(part, 9000, seed=99):
            if tuple(w) not in held:
                train.append((w, t))
    train = train[:24000]
    t0 = time.time()
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.05, max_iterations=60, all_possible_transitions=False)
    crf.fit([[pos_feats(w, i) for i in range(len(w))] for w, _ in train], [t for _, t in train])
    print(f"POS tagger trained on {len(train)} NNC sentences ({sum(len(w) for w, _ in train)} tokens) in {time.time()-t0:.0f}s", flush=True)

    pos_test = [(w, t) for sents in test.values() for w, t in sents[:1000]]
    # reference: gold tokens
    ok = tot = 0
    for w, t in pos_test:
        p = crf.predict_single([pos_feats(w, i) for i in range(len(w))])
        ok += sum(a == b for a, b in zip(p, t))
        tot += len(t)
    res["pos"]["NNC tokens (upper bound)"] = {"f1": round(ok / tot, 4), "precision": round(ok / tot, 4), "recall": round(ok / tot, 4)}
    print(f"POS {'NNC tokens (upper bound)':52s} accuracy {ok/tot:.4f}", flush=True)
    for name, tok in sysms.items():
        tp = ng = npred = 0
        for w, t in pos_test:
            text, gold = N.written_form(w, t)
            offs = tok(text)
            words = [text[s:e] for s, e in offs]
            tags = crf.predict_single([pos_feats(words, i) for i in range(len(words))]) if words else []
            g = set(zip(gold, t))
            p = set(zip(offs, tags))
            tp += len(g & p)
            ng += len(g)
            npred += len(p)
        pr, rc = tp / max(npred, 1), tp / max(ng, 1)
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        res["pos"][name] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}
        print(f"POS {name:52s} P {pr:.4f} R {rc:.4f} F1 {f1:.4f}", flush=True)
    res["pos_setup"] = {"train_sentences": len(train), "test_sentences": len(pos_test), "tags": len(crf.classes_)}
    with open(os.path.join(C.RESULTS, "tokenizer_nnc.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
