"""Lemmatizer: behaviour on the National Corpus, effect on text classification, human-check sheet.

Usage: PYTHONPATH=../npltk/src python eval_lemmatizer_extra.py
"""
import collections
import csv
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

import common as C
import eval_normalizer_multi as M
import nnc_common as N
from npltk.lemmatizer import Lemmatizer
from npltk.tokenizer import create_tokenizer

EXT = os.path.join(C.ROOT, "data", "ext")


def main():
    L = Lemmatizer(cache_size=500_000)
    res = {}

    # ---- A. National Corpus: are verbs recognised, are non-verbs left alone?
    vt = vr = nt = nv = 0
    words = []
    for part in N.PARTS:
        for w, t in N.sample(part, 3000, seed=41):
            for a, b in zip(w, t):
                words.append(a)
                lem = L.lemmatize(a)
                if b[0] == "V":
                    vt += 1
                    vr += lem.endswith("नु")
                elif b[0] not in "YF":
                    nt += 1
                    nv += lem.endswith("नु") and not a.endswith("नु")
    types = set(words)
    L2 = Lemmatizer(cache_size=1)
    uniq = list(types)
    t0 = time.time()
    for w in uniq:
        L2._lemma(w)
    cold = len(uniq) / (time.time() - t0)
    res["national_corpus"] = {"sentences": 12000, "verb_tokens": vt, "verb_tokens_given_verb_lemma_pct": round(100 * vr / vt, 1),
                              "non_verb_tokens": nt, "non_verb_tokens_given_verb_lemma_pct": round(100 * nv / nt, 2),
                              "word_types": len(types), "lemma_types": len({L.lemmatize(w) for w in types}),
                              "distinct_words_per_second": round(cold)}
    print("A", res["national_corpus"], flush=True)

    # ---- B. Text classification with and without lemmatization
    rule, word = create_tokenizer(mode="rule"), create_tokenizer(mode="word")
    systems = {"words (rule tokens)": lambda x: [t.text for t in rule.tokenize(x)],
               "words + lemmatizer": lambda x: [L.lemmatize(t.text) for t in rule.tokenize(x)],
               "word mode tokens": lambda x: [t.text for t in word.tokenize(x)],
               "word mode tokens + lemmatizer": lambda x: [L.lemmatize(t.text) for t in word.tokenize(x)]}
    try:
        import snowballstemmer
        st = snowballstemmer.stemmer("nepali")
        systems["words + Snowball stemmer"] = lambda x: [st.stemWord(t.text) for t in rule.tokenize(x)]
    except Exception:
        pass
    try:
        sys.path.insert(0, os.path.join(EXT, "nepali_stemmer_oya163", "pkg"))
        from nepali_stemmer.stemmer import NepStemmer
        ns = NepStemmer()
        cache = {}

        def oya(w):
            if w not in cache:
                r = ns.nep_stem(w, clean=False)
                cache[w] = (r.split() or [w])[0] if isinstance(r, str) else w
            return cache[w]
        systems["words + nepali-stemmer"] = lambda x: [oya(t.text) for t in rule.tokenize(x)]
    except Exception as exc:
        print("nepali-stemmer unavailable", repr(exc)[:100])
    tables = {"Nepali tweets": M.keep_frequent(*M.table_tweets()), "Social-media sentiment": M.keep_frequent(*M.table_sentiment()),
              "YouTube comments (NepSA)": M.keep_frequent(*M.table_nepsa()), "News classification": M.keep_frequent(*M.table_news_cls())}
    res["classification"] = {}
    for dname, (texts, labels) in tables.items():
        idx = list(range(len(texts)))
        random.Random(2).shuffle(idx)
        idx = idx[:12000]
        texts, y = [texts[i] for i in idx], np.array([labels[i] for i in idx])
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(texts, y))
        scores, row = {}, {"_n": len(texts)}
        for name, fn in systems.items():
            docs = [" ".join(t for t in fn(x) if t.strip()) for x in texts]
            f1s, vocab = [], []
            for tr, te in folds:
                vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)
                clf = LogisticRegression(max_iter=300, C=10.0).fit(vec.fit_transform([docs[i] for i in tr]), y[tr])
                f1s.append(f1_score(y[te], clf.predict(vec.transform([docs[i] for i in te])), average="macro"))
                vocab.append(len({w for i in tr for w in docs[i].split()}))
            scores[name] = np.array(f1s)
            row[name] = {"macro_f1": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4), "word_types": int(np.mean(vocab))}
        base = scores["words (rule tokens)"]
        print(f"B {dname} (n={len(texts)})", flush=True)
        for name in systems:
            d = scores[name] - base
            row[name]["gain_over_words"] = [round(float(d.mean()), 4), round(float(d.std()), 4), int((d > 0).sum())]
            print(f"    {name:32s} macro-F1 {row[name]['macro_f1']:.4f} ±{row[name]['std']:.4f} types {row[name]['word_types']:6d} "
                  f"vs words {d.mean():+.4f} ±{d.std():.4f} ({int((d > 0).sum())}/5)", flush=True)
        res["classification"][dname] = row

    # ---- C. Sheet for a human check: 400 words the lemmatizer changes, sampled by token frequency from news text
    rng = random.Random(8)
    seen, rows = set(), []
    lines = M.lines_news_corpus()
    rng.shuffle(lines)
    for l in lines:
        toks = [t.text for t in rule.tokenize(l)]
        if not toks:
            continue
        w = rng.choice(toks)
        lem = L.lemmatize(w)
        if lem != w and w not in seen:
            seen.add(w)
            rows.append((w, lem, l[:140]))
        if len(rows) >= 400:
            break
    with open(os.path.join(C.RESULTS, "lemmatizer_human_check.csv"), "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "word", "npltk_lemma", "sentence", "annotator_1 (correct / wrong)", "correct_lemma_if_wrong", "annotator_2 (correct / wrong)", "note"])
        for i, r in enumerate(rows, 1):
            wr.writerow([i, *r, "", "", "", ""])
    res["human_check_rows"] = len(rows)
    with open(os.path.join(C.RESULTS, "lemmatizer_extra.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print("C sheet rows", len(rows), "| sample:", rows[:12])


if __name__ == "__main__":
    main()
