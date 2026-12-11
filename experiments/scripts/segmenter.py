"""Learned Nepali word segmenter: word segmentation as character tagging (Xue, 2003).

Each whitespace-delimited chunk is tagged character by character (B = starts a
token, I = continues one) by a linear-chain CRF. Besides character context, the
features use word frequencies from an unlabelled Nepali corpus: a split
"नेपाल|को" is supported when "नेपाल" is itself a frequent word.

Train:  python segmenter.py train
"""
import json
import math
import os
import pickle
import sys
import time

import sklearn_crfsuite

import common as C
import tok_common as T

MODEL = os.path.join(C.ROOT, "runs", "segmenter_crf.pkl")
FREQ = os.path.join(C.ROOT, "data", "corpus_wordfreq.tsv")


def load_freq(path=FREQ, min_freq=3):
    freq = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            w, f = line.rstrip("\n").split("\t")
            f = int(f)
            if f < min_freq:
                break
            freq[w] = f
    return freq


def char_class(ch):
    o = ord(ch)
    if 0x0966 <= o <= 0x096F or ch.isdigit():
        return "D"
    if 0x0900 <= o <= 0x0903 or 0x093A <= o <= 0x094F or 0x0951 <= o <= 0x0957 or 0x0962 <= o <= 0x0963:
        return "M"  # dependent sign: cannot start a token
    if 0x0904 <= o <= 0x097F:
        return "L"
    if ch.isalpha():
        return "A"
    if ch in "‌‍":
        return "Z"
    return "P"


def bucket(f):
    return 0 if f <= 0 else min(7, 1 + int(math.log10(f)))


class Segmenter:
    def __init__(self, crf=None, freq=None):
        self.crf = crf
        self.freq = freq if freq is not None else load_freq()
        self._cache = {}

    def features(self, w):
        n, fq = len(w), self.freq
        whole = bucket(fq.get(w, 0))
        cls = [char_class(c) for c in w]
        out = []
        for i in range(n):
            f = {"b": 1.0, "c0": w[i], "k0": cls[i], "whole": whole, "first": i == 0}
            if i > 0:
                f["c-1"] = w[i - 1]
                f["c-1c0"] = w[i - 1:i + 1]
                f["k-1k0"] = cls[i - 1] + cls[i]
                pre = w[:i]
                pb = bucket(fq.get(pre, 0))
                f["pre"] = pb
                f["pre>whole"] = pb - whole
                f["prelen"] = min(i, 6)
                rest = w[i:]
                f["rest"] = rest if len(rest) <= 6 else "LONG"
                f["rest2"] = rest[:2]
                f["rest3"] = rest[:3]
                rb = bucket(fq.get(rest, 0))
                f["restfreq"] = rb
                f["pre&rest"] = f"{min(pb, 4)}|{f['rest']}"
            if i > 1:
                f["c-2"] = w[i - 2]
                f["c-2c-1"] = w[i - 2:i]
            if i + 1 < n:
                f["c+1"] = w[i + 1]
                f["c0c+1"] = w[i:i + 2]
            if i + 2 < n:
                f["c+2"] = w[i + 2]
            out.append(f)
        return out

    def cuts(self, w):
        """End offsets of the tokens inside chunk w."""
        hit = self._cache.get(w)
        if hit is None:
            tags = self.crf.predict_single(self.features(w))
            starts = [i for i, t in enumerate(tags) if t == "B" or i == 0]
            hit = tuple(starts[1:] + [len(w)])
            if len(self._cache) < 500_000:
                self._cache[w] = hit
        return hit

    def tokenize(self, text):
        out = []
        for (s, e) in T.chunks(text):
            prev = 0
            for c in self.cuts(text[s:e]):
                out.append((s + prev, s + c))
                prev = c
        return out

    def save(self, path=MODEL):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self.crf, fh)

    @classmethod
    def load(cls, path=MODEL, freq=None):
        with open(path, "rb") as fh:
            return cls(pickle.load(fh), freq)


def chunk_examples(data):
    """(chunk text, B/I labels) for every whitespace chunk of every sentence."""
    out = []
    for text, offs, _ in data:
        starts = {s for s, _ in offs}
        for (s, e) in T.chunks(text):
            out.append((text[s:e], ["B" if (i == s or i in starts) else "I" for i in range(s, e)]))
    return out


def train():
    tr, dv, te = T.load_gold_splits()
    seg = Segmenter()
    ex = chunk_examples(tr)
    t0 = time.time()
    X = [seg.features(w) for w, _ in ex]
    Y = [y for _, y in ex]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.01, max_iterations=120, all_possible_transitions=True)
    crf.fit(X, Y)
    seg.crf = crf
    seg.save()
    res = {"train_chunks": len(ex), "train_time_s": time.time() - t0}
    for name, d in (("dev", dv), ("test", te)):
        res[name] = T.score_segmentation([o for _, o, _ in d], [seg.tokenize(t) for t, _, _ in d])
    print(json.dumps(res, indent=1))
    with open(os.path.join(C.RESULTS, "segmenter_crf.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
