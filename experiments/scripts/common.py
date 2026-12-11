"""Shared data loading and scoring for the NPLTK experiments.

Data: EverestNER (Niraula & Chapagain, 2022), non-commercial licence.
  git clone https://github.com/nowalab/everest-ner experiments/data/everest-ner
"""
import ast
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _repo_src():
    """The npltk source folder (the one holding the npltk package).

    Works both when experiments/ is inside the npltk repository (../src) and when it sits
    next to a checkout called npltk (../npltk/src).
    """
    up = os.path.dirname(ROOT)
    for cand in (os.path.join(up, "src"), os.path.join(up, "npltk", "src")):
        if os.path.isdir(os.path.join(cand, "npltk")):
            return cand
    return os.path.join(up, "src")


REPO_SRC = _repo_src()
DATA = os.path.join(ROOT, "data", "everest-ner")
RESULTS = os.path.join(ROOT, "results")

LABELS = {"Person": "PER", "Location": "LOC", "Organization": "ORG", "Date": "DATE", "Event": "EVENT"}
TYPES = ["PER", "LOC", "ORG", "DATE", "EVENT"]
TAGS = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]
DEV_SEED = 13
DEV_FRACTION = 0.10


def _short(tag):
    return tag if tag == "O" else tag[:2] + LABELS[tag[2:]]


def read_bio(split):
    """Token-level file -> list of sentences, each a list of (word, tag)."""
    sents, cur = [], []
    with open(os.path.join(DATA, f"EverestNER-{split}-bio.txt"), encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line.strip():
                if cur:
                    sents.append(cur)
                    cur = []
                continue
            w, t = line.rsplit(" ", 1)
            cur.append((w, _short(t)))
    if cur:
        sents.append(cur)
    return sents


def read_char(split):
    """Raw-text file -> list of (text, [(start, end, type), ...])."""
    with open(os.path.join(DATA, f"EverestNER-{split}-char.txt"), encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    out, i = [], 0
    while i + 1 < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        ents = [(s, e, LABELS[ty]) for (s, e, ty, _sf) in ast.literal_eval(lines[i + 1])]
        out.append((lines[i], sorted(ents)))
        i += 2
    return out


def split_indices(n):
    """Deterministic train/dev split of the official training set (same for every model)."""
    idx = list(range(n))
    random.Random(DEV_SEED).shuffle(idx)
    k = int(round(n * DEV_FRACTION))
    dev = sorted(idx[:k])
    train = sorted(idx[k:])
    return train, dev


def load_token_splits():
    full = read_bio("train")
    tr, dv = split_indices(len(full))
    return [full[i] for i in tr], [full[i] for i in dv], read_bio("test")


def load_char_splits():
    full = read_char("train")
    tr, dv = split_indices(len(full))
    return [full[i] for i in tr], [full[i] for i in dv], read_char("test")


def seqeval_scores(gold, pred):
    """Entity-level scores (seqeval default mode, as in the EverestNER paper)."""
    from seqeval.metrics import classification_report
    rep = classification_report(gold, pred, digits=4, output_dict=True, zero_division=0)
    out = {"micro_f1": rep["micro avg"]["f1-score"], "micro_p": rep["micro avg"]["precision"],
           "micro_r": rep["micro avg"]["recall"], "macro_f1": rep["macro avg"]["f1-score"], "per_type": {}}
    for t in TYPES:
        if t in rep:
            out["per_type"][t] = {"p": rep[t]["precision"], "r": rep[t]["recall"], "f1": rep[t]["f1-score"],
                                  "support": rep[t]["support"]}
    return out


def span_scores(gold, pred):
    """Exact character-span scores. gold/pred: list (per sentence) of sets of (start, end, type)."""
    out, f1s = {"per_type": {}}, []
    tp = sum(len(set(g) & set(p)) for g, p in zip(gold, pred))
    ng, np_ = sum(len(set(g)) for g in gold), sum(len(set(p)) for p in pred)
    pr, rc = tp / max(np_, 1), tp / max(ng, 1)
    out.update(micro_p=pr, micro_r=rc, micro_f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    for t in TYPES:
        g = [{x for x in s if x[2] == t} for s in gold]
        p = [{x for x in s if x[2] == t} for s in pred]
        tp = sum(len(a & b) for a, b in zip(g, p))
        ng, np_ = sum(map(len, g)), sum(map(len, p))
        pr, rc = tp / max(np_, 1), tp / max(ng, 1)
        f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out["per_type"][t] = {"p": pr, "r": rc, "f1": f, "support": ng}
        f1s.append(f)
    out["macro_f1"] = sum(f1s) / len(f1s)
    return out


def tags_to_spans(tags, offsets):
    """BIO tags + per-token (start, end) -> set of (start, end, type)."""
    ents, cur = set(), None
    for tag, (s, e) in zip(tags, offsets):
        if tag == "O" or tag[:2] == "B-" or cur is None or tag[2:] != cur[2]:
            if cur:
                ents.add(tuple(cur))
                cur = None
            if tag != "O":
                cur = [s, e, tag[2:]]
        else:
            cur[1] = e
    if cur:
        ents.add(tuple(cur))
    return ents
