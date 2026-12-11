"""Stop-word lists compared: NPLTK (new), NPLTK before, spaCy Nepali, NLTK Nepali.

A. On the National Corpus test split (word-mode tokens with part-of-speech tags):
   share of tokens removed; purity (share of removed tokens that are function words or
   auxiliary forms by their tag); recall (share of such tokens removed); content words lost.
B. Text classification on four public datasets with and without removal (5-fold, macro-F1).

Usage: PYTHONPATH=../npltk/src python eval_stopwords.py
"""
import collections
import json
import os
import random
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

import common as C
import eval_normalizer_multi as M
import pos_common as P
from build_stopwords import FUNCTION, tag_class
from npltk.lemmatizer import Lemmatizer
from npltk.tokenizer import create_tokenizer


def load_lists():
    def read(path):
        return {l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")}
    lists = {"NPLTK new": read(os.path.join(C.REPO_SRC, "npltk", "stop_word", "nepali_stopwords.txt")),
             "NPLTK before (0.3.0)": set("र कि पनि को का मा बाट लाई ले हरू छ छन् थियो थिए हो".split())}
    import spacy
    lists["spaCy Nepali"] = set(spacy.blank("ne").Defaults.stop_words)
    import nltk
    nltk.data.path.insert(0, os.path.join(C.ROOT, "data", "ext", "nltk_data"))
    from nltk.corpus import stopwords
    lists["NLTK Nepali"] = set(stopwords.words("nepali"))
    return lists


def main():
    lists = load_lists()
    L = Lemmatizer(cache_size=500_000)
    res = {"sizes": {k: len(v) for k, v in lists.items()}, "corpus": {}, "classification": {}}
    test = P.load_split(want=("test",))["test"]
    random.Random(3).shuffle(test)
    test = test[:12000]
    toks = [(a, b) for w, t, _ in test for a, b in zip(w, t) if b[0] != "Y"]
    is_func = []
    for a, b in toks:
        c = tag_class(b)
        is_func.append(c in FUNCTION or (c == "verb" and L.lemmatize(a) in ("हुनु", "रहनु")))
    is_func = np.array(is_func)
    words = np.array([a for a, _ in toks], dtype=object)
    for name, sw in lists.items():
        rem = np.array([w in sw for w in words])
        lost = collections.Counter(w for w, r, f in zip(words, rem, is_func) if r and not f)
        res["corpus"][name] = {"tokens_removed_pct": round(100 * rem.mean(), 1),
                               "purity_pct": round(100 * (rem & is_func).sum() / max(rem.sum(), 1), 1),
                               "function_tokens_removed_pct": round(100 * (rem & is_func).sum() / is_func.sum(), 1),
                               "content_tokens_removed_pct": round(100 * (rem & ~is_func).sum() / (~is_func).sum(), 2),
                               "commonest_content_words_removed": [w for w, _ in lost.most_common(12)]}
        r = res["corpus"][name]
        print(f"A {name:22s} size {len(sw):3d} removes {r['tokens_removed_pct']:5.1f}% | purity {r['purity_pct']:5.1f}% | "
              f"function tokens removed {r['function_tokens_removed_pct']:5.1f}% | content tokens removed {r['content_tokens_removed_pct']:5.2f}% | "
              f"{' '.join(r['commonest_content_words_removed'][:10])}", flush=True)
    res["corpus_tokens"] = int(len(toks))
    res["function_token_share_pct"] = round(100 * float(is_func.mean()), 1)

    word = create_tokenizer(mode="word")
    tables = {"Nepali tweets": M.keep_frequent(*M.table_tweets()), "Social-media sentiment": M.keep_frequent(*M.table_sentiment()),
              "YouTube comments (NepSA)": M.keep_frequent(*M.table_nepsa()), "News classification": M.keep_frequent(*M.table_news_cls())}
    for dname, (texts, labels) in tables.items():
        idx = list(range(len(texts)))
        random.Random(2).shuffle(idx)
        idx = idx[:12000]
        texts, y = [texts[i] for i in idx], np.array([labels[i] for i in idx])
        tokd = [[t.text for t in word.tokenize(x)] for x in texts]
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(texts, y))
        variants = {"no removal": None, **lists}
        scores, row = {}, {"_n": len(texts)}
        for name, sw in variants.items():
            docs = [" ".join(t for t in d if sw is None or t not in sw) for d in tokd]
            f1s, feats = [], []
            for tr, te in folds:
                vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)
                Xtr = vec.fit_transform([docs[i] for i in tr])
                clf = LogisticRegression(max_iter=300, C=10.0).fit(Xtr, y[tr])
                f1s.append(f1_score(y[te], clf.predict(vec.transform([docs[i] for i in te])), average="macro"))
                feats.append(Xtr.shape[1])
            scores[name] = np.array(f1s)
            row[name] = {"macro_f1": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4), "features": int(np.mean(feats)),
                         "tokens_kept_pct": round(100 * sum(len(d.split()) for d in docs) / sum(len(d) for d in tokd), 1)}
        print(f"B {dname} (n={len(texts)})", flush=True)
        for name in variants:
            d = scores[name] - scores["no removal"]
            row[name]["gain"] = [round(float(d.mean()), 4), round(float(d.std()), 4), int((d > 0).sum())]
            print(f"    {name:22s} macro-F1 {row[name]['macro_f1']:.4f} ±{row[name]['std']:.4f} features {row[name]['features']:6d} "
                  f"tokens kept {row[name]['tokens_kept_pct']:5.1f}% vs none {d.mean():+.4f} ±{d.std():.4f} ({int((d > 0).sum())}/5)", flush=True)
        res["classification"][dname] = row
    with open(os.path.join(C.RESULTS, "stopwords_eval.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
