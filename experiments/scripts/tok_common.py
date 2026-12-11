"""Gold word segmentation from EverestNER: raw sentence + gold tokens -> token character offsets.

The -char file holds each sentence as it was written; the -bio file holds the same
sentence as tokens (case markers and plural split off: नेपालको -> नेपाल को). Aligning
the two gives a gold segmentation of raw text that tokenizers can be scored against.
"""
import common as C


def align(text, words):
    """Return [(start, end)] for each gold word in text, or None if they do not line up."""
    offs, pos = [], 0
    for w in words:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        w2 = w.replace(" ", "")
        if text.startswith(w, pos):
            offs.append((pos, pos + len(w)))
            pos += len(w)
        elif text.startswith(w2, pos):
            offs.append((pos, pos + len(w2)))
            pos += len(w2)
        else:
            return None
    if text[pos:].strip():
        return None
    return offs


def load_gold(split):
    """-> list of (text, [(start, end)], [tag]); sentences that fail to align are dropped."""
    bio, ch = C.read_bio(split), C.read_char(split)
    out, dropped = [], 0
    for sent, (text, _ents) in zip(bio, ch):
        offs = align(text, [w for w, _ in sent])
        if offs is None:
            dropped += 1
            continue
        out.append((text, offs, [t for _, t in sent]))
    return out, dropped


def load_gold_splits():
    full_bio, full_ch = C.read_bio("train"), C.read_char("train")
    tr_i, dv_i = C.split_indices(len(full_bio))

    def take(idx):
        out = []
        for i in idx:
            text = full_ch[i][0]
            offs = align(text, [w for w, _ in full_bio[i]])
            if offs is not None:
                out.append((text, offs, [t for _, t in full_bio[i]]))
        return out
    test, _ = load_gold("test")
    return take(tr_i), take(dv_i), test


def chunks(text):
    """Whitespace-delimited chunks with offsets."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        out.append((i, j))
        i = j
    return out


def score_segmentation(gold, pred):
    """gold/pred: list (per sentence) of lists of (start, end). Token-level exact-span P/R/F1."""
    tp = ng = npred = exact = 0
    for g, p in zip(gold, pred):
        gs, ps = set(g), set(p)
        tp += len(gs & ps)
        ng += len(gs)
        npred += len(ps)
        exact += gs == ps
    pr, rc = tp / max(npred, 1), tp / max(ng, 1)
    return {"p": pr, "r": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
            "sentence_exact": exact / max(len(gold), 1), "gold_tokens": ng, "pred_tokens": npred}
