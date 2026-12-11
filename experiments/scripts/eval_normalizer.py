"""Does the normalizer help the next step?  NER from raw text, with and without it.

Setup
  Data      EverestNER test set (1,950 sentences), raw text.
  Pipeline  [normalizer] -> word segmenter -> NER tagger.
  Taggers   (a) CRF trained on the EverestNER training split,
            (b) the BiLSTM-CRF shipped with NPLTK.
  Noise     Encoding errors of the kinds measured in the 5.6M-line corpus (vowels typed as
            two code points, doubled signs, invisible characters, odd spaces, visarga/colon
            confusion) are injected into a chosen share of test sentences. The labels do not
            change. This noise is synthetic: it shows what the normalizer protects against,
            not how often real text needs it.
  Scoring   An entity is correct when its type and its text match the gold entity, comparing
            texts after removing spaces and encoding differences (so a tagger that finds the
            right entity in noisy text is not penalised for the noise itself).
  Stats     Paired bootstrap over sentences (2,000 resamples): 95% interval of the F1 gain.

Usage: python eval_normalizer.py
"""
import importlib.util
import json
import os
import random
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import sklearn_crfsuite
import torch

import common as C
import tok_common as T
from eval_pipeline import crf_feats
from segmenter import Segmenter

torch.set_num_threads(4)
REPO_NORMALIZER = os.path.join(C.REPO_SRC, "npltk", "normalizer")


def load_repo_normalizer():
    """Import the normalizer from the npltk repo (the installed npltk supplies the taggers)."""
    spec = importlib.util.spec_from_file_location(
        "npltk_repo_normalizer", os.path.join(REPO_NORMALIZER, "__init__.py"),
        submodule_search_locations=[REPO_NORMALIZER])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["npltk_repo_normalizer"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ noise
_SPLIT = {"ो": "ाे", "ौ": "ाै", "आ": "अा", "ओ": "अो", "ऐ": "एे"}
_SIGNS = "ािीुूेैोौंँ"
_INVISIBLE = ["​", "﻿", "­", "‎"]
_VISARGA_WORDS = re.compile(r"(पुन|प्राय|क्रमश|अन्तत|स्वत)ः|(दु|नि)ः(?=[क-ह])")


def corrupt(text, rng, p=0.5):
    """Inject encoding noise at each eligible site with probability p."""
    text = _VISARGA_WORDS.sub(lambda m: (m.group(1) or m.group(2)) + (":" if rng.random() < p else "ः"), text)
    out, n = [], len(text)
    for i, ch in enumerate(text):
        r = rng.random()
        if ch == " ":
            out.append(" " if r < p * 0.3 else ("  " if r < p * 0.6 else " "))
            continue
        if ch in _SPLIT and r < p:
            out.append(_SPLIT[ch])                       # vowel typed as two code points
        elif ch == ":" and 0 < i < n - 1 and text[i - 1].isdigit() and text[i + 1].isdigit() and r < p:
            out.append("ः")                              # visarga used as a colon
        elif ch in _SIGNS and r < p * 0.25:
            out.append(ch + ch)                          # doubled dependent sign
        else:
            out.append(ch)
        if "ऄ" <= ch <= "ह" and i + 1 < n and "ऄ" <= text[i + 1] <= "्" and rng.random() < p * 0.08:
            out.append(rng.choice(_INVISIBLE))           # invisible character inside a word
    return "".join(out)


def make_noisy(texts, level, seed=11):
    rng = random.Random(seed)
    return [corrupt(t, rng) if rng.random() < level else t for t in texts]


# ------------------------------------------------------------------ scoring
def sent_counts(G, P):
    return [(len(g & p), len(p), len(g)) for g, p in zip(G, P)]


def f1_from(counts, idx=None):
    it = counts if idx is None else (counts[i] for i in idx)
    tp = npred = ng = 0
    for a, b, c in it:
        tp += a
        npred += b
        ng += c
    pr, rc = tp / max(npred, 1), tp / max(ng, 1)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def paired_bootstrap(c_without, c_with, n=2000, seed=5):
    rng, m, diffs = random.Random(seed), len(c_with), []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append(f1_from(c_with, idx) - f1_from(c_without, idx))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)], sum(d <= 0 for d in diffs) / n


def main():
    nm = load_repo_normalizer()
    full = nm.build_normalizer()
    canon = lambda s: re.sub(r"\s+", "", full.normalize(s).text)      # scoring key only

    tr_tok, _, _ = C.load_token_splits()
    _, _, test = T.load_gold_splits()
    clean = [t for t, _, _ in test]
    G = [{(canon(t[s:e]), ty) for s, e, ty in C.tags_to_spans(tags, offs)} for t, offs, tags in test]
    seg = Segmenter.load()

    t0 = time.time()
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150, all_possible_transitions=True)
    crf.fit([[crf_feats([w for w, _ in s], i) for i in range(len(s))] for s in tr_tok], [[t for _, t in s] for s in tr_tok])
    train_vocab = {w for s in tr_tok for w, _ in s}
    print(f"CRF trained in {time.time()-t0:.0f}s", flush=True)

    from npltk import NERTagger
    ner = NERTagger(device="cpu")

    def tag_crf(words):
        return list(crf.predict_single([crf_feats(words, i) for i in range(len(words))])) if words else []

    def tag_bilstm(words):
        if not words:
            return []
        ids = torch.tensor([ner._encode_tokens(words)])
        ch = torch.tensor([ner._encode_chars(words)])
        with torch.no_grad():
            p = ner.model(ids, ch, torch.ones_like(ids, dtype=torch.bool))[0]
        return [ner.id2label[i] for i in p]

    taggers = {"CRF": tag_crf, "BiLSTM-CRF": tag_bilstm}

    def run(texts, norm):
        """-> per tagger: per-sentence predicted entity sets; plus the out-of-vocabulary token rate."""
        preds = {k: [] for k in taggers}
        oov = tot = 0
        for tx in texts:
            tx = norm.normalize(tx).text if norm else tx
            offs = seg.tokenize(tx)
            words = [tx[s:e] for s, e in offs]
            oov += sum(w not in train_vocab for w in words)
            tot += len(words)
            for k, tg in taggers.items():
                preds[k].append({(canon(tx[s:e]), ty) for s, e, ty in C.tags_to_spans(tg(words), offs)})
        return preds, oov / max(tot, 1)

    res = {"test_sentences": len(clean), "gold_entities": sum(map(len, G)),
           "test_sentences_changed_by_normalizer": sum(full.normalize(t).text != t.strip() for t in clean),
           "levels": {}, "rule_ablation": {}}

    # ---- noise levels
    for level in (0.0, 0.02, 0.10, 0.25, 0.50, 1.00):
        texts = make_noisy(clean, level)
        p0, oov0 = run(texts, None)
        p1, oov1 = run(texts, full)
        row = {"sentences_with_noise": sum(a != b for a, b in zip(texts, clean)),
               "oov_rate_without": round(oov0, 4), "oov_rate_with": round(oov1, 4)}
        for k in taggers:
            c0, c1 = sent_counts(G, p0[k]), sent_counts(G, p1[k])
            lo, hi, pval = paired_bootstrap(c0, c1)
            row[k] = {"f1_without": round(f1_from(c0), 4), "f1_with": round(f1_from(c1), 4),
                      "gain": round(f1_from(c1) - f1_from(c0), 4), "gain_ci95": [round(lo, 4), round(hi, 4)],
                      "p_one_sided": round(pval, 4)}
        res["levels"][f"{int(level*100)}%"] = row
        print(f"noise {int(level*100):3d}% | OOV {oov0:.3f} -> {oov1:.3f} | " + " | ".join(
            f"{k}: {row[k]['f1_without']:.4f} -> {row[k]['f1_with']:.4f} (gain {row[k]['gain']:+.4f}, "
            f"CI {row[k]['gain_ci95'][0]:+.4f}..{row[k]['gain_ci95'][1]:+.4f})" for k in taggers), flush=True)

    # ---- which rules matter (every test sentence noisy; one rule switched off at a time)
    texts = make_noisy(clean, 1.0)
    flags = ["unicode_nfc", "whitespace", "invisible_chars", "zwj_zwnj", "halant_cleanup", "diacritic_dedupe",
             "vowel_repair", "visarga_normalize", "quotation_normalize"]
    base, _ = run(texts, full)
    base_f1 = {k: f1_from(sent_counts(G, base[k])) for k in taggers}
    for flag in flags:
        p, oov = run(texts, nm.build_normalizer(nm.NormalizerConfig(**{flag: False})))
        res["rule_ablation"][flag] = {"oov_rate": round(oov, 4), **{
            k: {"f1": round(f1_from(sent_counts(G, p[k])), 4),
                "loss_when_off": round(base_f1[k] - f1_from(sent_counts(G, p[k])), 4)} for k in taggers}}
        print(f"without {flag:20s} | OOV {oov:.3f} | " + " | ".join(
            f"{k}: {res['rule_ablation'][flag][k]['f1']:.4f} ({-res['rule_ablation'][flag][k]['loss_when_off']:+.4f})"
            for k in taggers), flush=True)

    res["elapsed_s"] = round(time.time() - t0)
    with open(os.path.join(C.RESULTS, "normalizer_downstream.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print("clean test sentences changed by the normalizer:", res["test_sentences_changed_by_normalizer"])


if __name__ == "__main__":
    main()
