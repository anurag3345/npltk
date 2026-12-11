"""Fixed train / dev / test split of the Nepali National Corpus for POS tagging.

A sentence's split is decided by a hash of its words, so the split is the same on any
machine and identical sentences always land in the same split (no duplicate can sit in
both train and test). 90% train, 5% dev, 5% test, within each of the four corpus parts.
"""
import hashlib

import nnc_common as N


def split_of(words):
    h = int(hashlib.md5(" ".join(words).encode("utf-8")).hexdigest()[:8], 16) % 100
    return "test" if h < 5 else ("dev" if h < 10 else "train")


def load_split(parts=N.PARTS, want=("train", "dev", "test"), limit_per_part=None):
    out = {k: [] for k in want}
    for part in parts:
        n = 0
        for w, t in N.read_part(part):
            if not all(x.strip() for x in w):
                continue
            s = split_of(w)
            if s in out:
                out[s].append((w, t, part))
                n += 1
                if limit_per_part and n >= limit_per_part:
                    break
    return out
