"""Normalizer evaluation across several Nepali datasets.

Part A (every dataset): how often each rule fires, safety checks, vocabulary effect.
Part B (labelled datasets): text classification with and without normalization,
        on the text as it is (no synthetic noise) and with injected encoding noise.

Datasets (see DATASETS below): the project's news corpus, EverestNER, Nepali Wikipedia,
Nepali tweets, a social-media sentiment set, YouTube comments (NepSA) and a news
classification set.

Usage: python eval_normalizer_multi.py
"""
import collections
import csv
import json
import os
import random
import re
import sys
import time
import unicodedata
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

import common as C
from eval_normalizer import load_repo_normalizer, make_noisy

EXT = os.path.join(C.ROOT, "data", "ext")
PROJECT = os.path.dirname(C.ROOT)
DEV = re.compile(r"[ऀ-ॿ]")
STRIP = " \t\n।॥!?.,;:…—–-(){}[]<>«»\"'‘’“”/\\|@#%^&*_+=~`"
MAX_LINES = 200_000


# ------------------------------------------------------------------ loading
def lines_news_corpus():
    path = os.path.join(PROJECT, "Dataset", "dataset_raw.txt")
    out = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, l in enumerate(fh):
            if i % 27 == 0 and l.strip():
                out.append(l.rstrip("\n"))
    return out


def lines_everest():
    return [t for sp in ("train", "test") for t, _ in C.read_char(sp)]


def lines_wikipedia():
    df = pd.read_parquet(os.path.join(EXT, "wikipedia_ne", "train.parquet"))
    out = [l.strip() for txt in df["text"] for l in txt.split("\n") if len(l.strip()) > 20 and DEV.search(l)]
    random.Random(1).shuffle(out)
    return out[:MAX_LINES]


def table_tweets():
    df = pd.read_parquet(os.path.join(EXT, "nepali_tweets", "train.parquet"))
    return [str(x) for x in df["Sentences"]], [str(x) for x in df["Sentiment"]]


def table_sentiment():
    df = pd.concat([pd.read_parquet(os.path.join(EXT, "nepali_sentiment", f"{s}.parquet")) for s in ("train", "test")])
    df = df[df["label"].astype(str).isin(["0", "1", "2"])].drop_duplicates("text")
    return [str(x) for x in df["text"]], [str(x) for x in df["label"]]


def table_news_cls():
    df = pd.concat([pd.read_parquet(os.path.join(EXT, "news_classification", f"{s}.parquet")) for s in ("train", "test")])
    df = df.drop_duplicates("text")
    return [str(x) for x in df["text"]], [str(x) for x in df["label"]]


def table_nepsa():
    texts, labels, seen = [], [], set()
    with open(os.path.join(EXT, "nepsa_youtube", "nepsa.csv"), encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 4 and row[3] not in seen and row[0] in ("0", "1"):
                seen.add(row[3])
                texts.append(row[3])
                labels.append(row[0])
    return texts, labels


def keep_frequent(texts, labels, min_count=100):
    cnt = collections.Counter(labels)
    keep = [i for i, y in enumerate(labels) if cnt[y] >= min_count and DEV.search(texts[i])]
    return [texts[i] for i in keep], [labels[i] for i in keep]


# ------------------------------------------------------------------ part A
def letters(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u200c", "").replace("\u200d", "")   # a joiner can hide a split vowel (अ + ZWJ + ो)
    for bad, good in (("र्इ", "ई"), ("ाे", "ो"), ("ाै", "ौ"), ("अा", "आ"), ("अो", "ओ"), ("अौ", "औ"),
                      ("आे", "ओ"), ("आै", "औ"), ("एे", "ऐ")):
        s = s.replace(bad, good)
    return collections.Counter(c for c in s if "ऄ" <= c <= "ह" or "क़" <= c <= "ॡ" or c.isdigit())


def intrinsic(lines, norm, freq):
    t0 = time.time()
    n = changed = nonidem = lost = 0
    rules = collections.Counter()
    before, after = collections.Counter(), collections.Counter()
    ch_tok = ch_att = 0
    examples = collections.defaultdict(collections.Counter)
    for raw in lines:
        for l in raw.split("\n"):
            if not l.strip():
                continue
            n += 1
            res = norm.normalize(l)
            out = res.text
            b = [w.strip(STRIP) for w in l.split()]
            a = [w.strip(STRIP) for w in out.split()]
            before.update(w for w in b if w)
            after.update(w for w in a if w)
            if out == l:
                continue
            fired = {t.rule for t in res.transforms}
            if fired - {"whitespace_normalize"} or out != l.strip():
                changed += 1
            for r in fired:
                rules[r] += 1
            if norm.normalize(out).text != out:
                nonidem += 1
            if letters(l) - letters(out):
                lost += 1
            if len(a) == len(b):
                for x, y in zip(b, a):
                    if x != y and x and y:
                        ch_tok += 1
                        ch_att += freq.get(y, 0) >= 3
                        for t in res.transforms:
                            if t.rule not in ("whitespace_normalize", "quotation_normalize"):
                                if len(examples[t.rule]) < 3000:
                                    examples[t.rule][f"{x} → {y}"] += 1
                                break
    return {"lines": n, "changed_pct": round(100 * changed / n, 2),
            "rule_pct": {k: round(100 * v / n, 3) for k, v in rules.most_common()},
            "not_idempotent": nonidem, "lines_losing_letters_or_digits": lost,
            "word_types_before": len(before), "word_types_after": len(after),
            "types_merged_pct": round(100 * (len(before) - len(after)) / max(len(before), 1), 2),
            "changed_word_tokens": ch_tok,
            "changed_words_attested_pct": round(100 * ch_att / ch_tok, 1) if ch_tok else None,
            "examples": {k: [e for e, _ in v.most_common(4)] for k, v in examples.items()},
            "lines_per_second": round(n / max(time.time() - t0, 1e-9))}


# ------------------------------------------------------------------ part B
def cv_classify(texts, labels, variants, folds=5, seed=0):
    """variants: {name: (train_transform, test_transform)}; same folds for every variant."""
    y = np.array(labels)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    out = {k: {"acc": [], "f1": [], "vocab": [], "oov": []} for k in variants}
    cache = {}
    for name, (ftr, fte) in variants.items():
        for f in (ftr, fte):
            if f not in cache:
                cache[f] = [f(t) for t in texts]
    for tr, te in skf.split(texts, y):
        for name, (ftr, fte) in variants.items():
            xtr = [cache[ftr][i] for i in tr]
            xte = [cache[fte][i] for i in te]
            vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)
            Xtr = vec.fit_transform(xtr)
            clf = LogisticRegression(max_iter=300, C=10.0)
            clf.fit(Xtr, y[tr])
            pred = clf.predict(vec.transform(xte))
            train_words = {w for t in xtr for w in t.split()}
            test_words = [w for t in xte for w in t.split()]
            out[name]["acc"].append(accuracy_score(y[te], pred))
            out[name]["f1"].append(f1_score(y[te], pred, average="macro"))
            out[name]["vocab"].append(len(train_words))
            out[name]["oov"].append(sum(w not in train_words for w in test_words) / max(len(test_words), 1))
    res = {}
    for name, d in out.items():
        res[name] = {"accuracy": round(float(np.mean(d["acc"])), 4), "macro_f1": round(float(np.mean(d["f1"])), 4),
                     "macro_f1_std": round(float(np.std(d["f1"])), 4), "train_vocab": int(np.mean(d["vocab"])),
                     "oov_rate": round(float(np.mean(d["oov"])), 4), "_f1_folds": d["f1"]}
    return res


def diff(res, a, b):
    """Mean and std over folds of macro-F1(b) - macro-F1(a)."""
    d = np.array(res[b]["_f1_folds"]) - np.array(res[a]["_f1_folds"])
    return {"mean": round(float(d.mean()), 4), "std": round(float(d.std()), 4),
            "folds_improved": int((d > 0).sum()), "folds": len(d)}


def main():
    nm = load_repo_normalizer()
    default = nm.build_normalizer()
    social = nm.build_normalizer(nm.NormalizerConfig.social_media())
    freq = {}
    with open(os.path.join(C.ROOT, "data", "corpus_wordfreq.tsv"), encoding="utf-8") as fh:
        for l in fh:
            w, f = l.rstrip("\n").split("\t")
            freq[w] = int(f)

    tables = {"Nepali tweets": keep_frequent(*table_tweets()),
              "Social-media sentiment": keep_frequent(*table_sentiment()),
              "YouTube comments (NepSA)": keep_frequent(*table_nepsa()),
              "News classification": keep_frequent(*table_news_cls())}
    sources = {"News corpus (project)": ("news, pre-cleaned", lines_news_corpus()),
               "EverestNER": ("news, curated benchmark", lines_everest()),
               "Nepali Wikipedia": ("encyclopedic", lines_wikipedia()),
               "Nepali tweets": ("social media", tables["Nepali tweets"][0]),
               "Social-media sentiment": ("social media", tables["Social-media sentiment"][0]),
               "YouTube comments (NepSA)": ("social media, pre-tokenized", tables["YouTube comments (NepSA)"][0]),
               "News classification": ("news articles", tables["News classification"][0])}
    res = {"intrinsic": {}, "classification": {}}

    for name, (genre, lines) in sources.items():
        r = intrinsic(lines, default, freq)
        r["genre"] = genre
        r["social_preset_changed_pct"] = round(
            100 * sum(social.normalize(l).text != l for l in lines[:20000]) / max(min(len(lines), 20000), 1), 2)
        res["intrinsic"][name] = r
        print(f"A {name:26s} lines {r['lines']:7d} changed {r['changed_pct']:6.2f}% types merged {r['types_merged_pct']:5.2f}% "
              f"attested {r['changed_words_attested_pct']} non-idem {r['not_idempotent']} loss {r['lines_losing_letters_or_digits']} "
              f"| {r['rule_pct']}", flush=True)

    ident = lambda t: t
    n_def = lambda t: default.normalize(t).text
    n_soc = lambda t: social.normalize(t).text
    for name, (texts, labels) in tables.items():
        noisy25 = dict(zip(texts, make_noisy(texts, 0.25, seed=21)))
        noisy100 = dict(zip(texts, make_noisy(texts, 1.0, seed=22)))
        nz25, nz100 = (lambda t: noisy25[t]), (lambda t: noisy100[t])
        nz25n, nz100n = (lambda t: n_def(noisy25[t])), (lambda t: n_def(noisy100[t]))
        variants = {"as is, no normalizer": (ident, ident),
                    "as is, default normalizer": (n_def, n_def),
                    "as is, social preset": (n_soc, n_soc),
                    "noise 25% (train and test), no normalizer": (nz25, nz25),
                    "noise 25% (train and test), default normalizer": (nz25n, nz25n),
                    "noise in test only, no normalizer": (ident, nz100),
                    "noise in test only, default normalizer": (n_def, nz100n)}
        r = cv_classify(texts, labels, variants)
        r["_gain_as_is_default"] = diff(r, "as is, no normalizer", "as is, default normalizer")
        r["_gain_as_is_social"] = diff(r, "as is, no normalizer", "as is, social preset")
        r["_gain_noise25"] = diff(r, "noise 25% (train and test), no normalizer", "noise 25% (train and test), default normalizer")
        r["_gain_noise_test_only"] = diff(r, "noise in test only, no normalizer", "noise in test only, default normalizer")
        r["_n"] = len(texts)
        r["_classes"] = dict(collections.Counter(labels))
        res["classification"][name] = r
        print(f"B {name} (n={len(texts)}, classes={r['_classes']})", flush=True)
        for k, v in r.items():
            if not k.startswith("_"):
                print(f"    {k:48s} acc {v['accuracy']:.4f} macroF1 {v['macro_f1']:.4f} ±{v['macro_f1_std']:.4f} "
                      f"vocab {v['train_vocab']:6d} OOV {v['oov_rate']:.4f}", flush=True)
        for k in ("_gain_as_is_default", "_gain_as_is_social", "_gain_noise25", "_gain_noise_test_only"):
            print(f"    {k:48s} {r[k]}", flush=True)

    with open(os.path.join(C.RESULTS, "normalizer_multi_dataset.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
