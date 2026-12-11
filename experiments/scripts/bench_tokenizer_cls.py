"""Tokenizers compared on text classification (four public Nepali datasets).

Each text is tokenized by the tokenizer under test; the tokens become TF-IDF features
(unigrams and bigrams) for a logistic-regression classifier. Same folds, features and
settings for every tokenizer; 5-fold cross-validation; macro-F1.

Usage: python bench_tokenizer_cls.py
"""
import json
import os
import random
import warnings

warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

import common as C
import eval_normalizer_multi as M
import tok_systems as Y

MAX_TEXTS = 12000


def main():
    systems = {k: f for k, f in Y.baseline_systems().items() if k != "NLTK wordpunct"}
    import npltk.tokenizer as installed
    systems.update(Y.npltk_systems(installed, "NPLTK 0.3.3", modes=("word",)))
    systems.update(Y.npltk_systems(Y.repo_tokenizer_pkg(), "NPLTK new"))
    tables = {"Nepali tweets": M.keep_frequent(*M.table_tweets()),
              "Social-media sentiment": M.keep_frequent(*M.table_sentiment()),
              "YouTube comments (NepSA)": M.keep_frequent(*M.table_nepsa()),
              "News classification": M.keep_frequent(*M.table_news_cls())}
    res = {}
    for dname, (texts, labels) in tables.items():
        idx = list(range(len(texts)))
        random.Random(2).shuffle(idx)
        idx = idx[:MAX_TEXTS]
        texts, y = [texts[i] for i in idx], np.array([labels[i] for i in idx])
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(texts, y))
        res[dname] = {"_n": len(texts)}
        scores = {}
        for name, fn in systems.items():
            docs = [" ".join(t for t in fn(x) if t.strip()) for x in texts]
            f1s, accs, vocab = [], [], []
            for tr, te in folds:
                vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)
                Xtr = vec.fit_transform([docs[i] for i in tr])
                clf = LogisticRegression(max_iter=300, C=10.0).fit(Xtr, y[tr])
                pred = clf.predict(vec.transform([docs[i] for i in te]))
                f1s.append(f1_score(y[te], pred, average="macro"))
                accs.append(accuracy_score(y[te], pred))
                vocab.append(len({w for i in tr for w in docs[i].split()}))
            scores[name] = f1s
            res[dname][name] = {"macro_f1": round(float(np.mean(f1s)), 4), "std": round(float(np.std(f1s)), 4),
                                "accuracy": round(float(np.mean(accs)), 4), "word_types": int(np.mean(vocab))}
        ref = np.array(scores["NPLTK new word"])
        print(f"{dname} (n={len(texts)})", flush=True)
        for name, f1s in scores.items():
            d = ref - np.array(f1s)
            res[dname][name]["new_word_minus_this"] = [round(float(d.mean()), 4), round(float(d.std()), 4), int((d > 0).sum())]
            r = res[dname][name]
            print(f"   {name:22s} macro-F1 {r['macro_f1']:.4f} ±{r['std']:.4f}  acc {r['accuracy']:.4f}  types {r['word_types']:6d}  "
                  f"new word − this: {d.mean():+.4f} ±{d.std():.4f} ({int((d > 0).sum())}/5 folds)", flush=True)
    with open(os.path.join(C.RESULTS, "tokenizer_classification.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
