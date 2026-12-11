"""Nepali National Corpus (NNC), POS-tagged with the Nelralec tagset, as a segmentation standard.

Source: github.com/naamiinepal/POS-Tagger (output_dir/*.gz), a parsed copy of the NNC
(Nelralec / Bhasha Sanchar project; Hardie et al., 2005; Yadava et al., 2008).

In the NNC, case markers, the plural marker and postpositions are separate tokens with
their own tags (IE ले, IA लाई, IK* को/का/की, IH हरू, II मा/बाट/...). Nepali orthography
writes the bound ones attached to the preceding word. `written_form` rebuilds the
sentence as it is written by re-attaching exactly those bound markers, which gives pairs
of (written text, NNC tokens) for scoring word segmentation from raw text.
"""
import ast
import csv
import gzip
import os
import random

import common as C

NNC_DIR = os.path.join(C.ROOT, "data", "ext", "pos_naamii")
PARTS = ("cs", "newspaper-journal", "books", "webtext")

# Markers that Nepali orthography writes attached to the preceding word. Postpositions
# normally written as separate words (लागि, बारे, अनुसार, तर्फ ...) are left separate.
BOUND = {
    "IE": {"ले"},
    "IA": {"लाई"},
    "IKM": {"को"}, "IKO": {"का"}, "IKF": {"की"}, "IKX": {"को", "का", "की"},
    "IH": {"हरू", "हरु"},
    "II": {"मा", "बाट", "देखि", "सम्म", "सँग", "सित", "द्वारा"},
}
csv.field_size_limit(10 ** 9)


def read_part(part, limit=None):
    """-> list of (words, tags)."""
    out = []
    with gzip.open(os.path.join(NNC_DIR, part + ".gz"), "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for row in rd:
            if len(row) != 2:
                continue
            try:
                w, t = ast.literal_eval(row[0]), ast.literal_eval(row[1])
            except (ValueError, SyntaxError):
                continue
            if len(w) == len(t) and w:
                out.append((w, t))
            if limit and len(out) >= limit:
                break
    return out


def is_bound(word, tag, prev_word):
    return (word in BOUND.get(tag, ()) and prev_word is not None
            and "ऀ" <= prev_word[-1] <= "ॿ" and prev_word[-1] not in "।॥")


def written_form(words, tags):
    """-> (text, [(start, end)] for each NNC token)."""
    text, offs = "", []
    for i, (w, t) in enumerate(zip(words, tags)):
        glue = i > 0 and is_bound(w, t, words[i - 1])
        if i > 0 and not glue:
            text += " "
        s = len(text)
        text += w
        offs.append((s, len(text)))
    return text, offs


def sample(part, n, seed=17, min_len=5, max_len=60):
    data = [d for d in read_part(part) if min_len <= len(d[0]) <= max_len and all(w.strip() and " " not in w for w in d[0])]
    random.Random(seed).shuffle(data)
    return data[:n]
