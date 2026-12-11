"""Effect of each NPLTK component on NER (EverestNER test, raw text unless stated).

  E1  tokenizer   -> NER   (whitespace / rule / hybrid / word / learned / gold tokens)
  E2  lemma and POS as NER features (CRF)
  E3  normalizer  -> NER   (clean text and text with synthetic encoding noise)
  E4  stop-word removal and lemmatized input -> NER (expected to hurt; shows why they are off)

NER models: a CRF trained here on the training split, and the shipped BiLSTM-CRF.
Raw-text scores are exact character-span matches against spans derived from the gold tokens.

Usage: python eval_pipeline.py
"""
import json
import os
import pickle
import random
import time
import unicodedata
import warnings

warnings.filterwarnings("ignore")
import sklearn_crfsuite
import torch

import common as C
import tok_common as T
from segmenter import Segmenter

torch.set_num_threads(4)
CACHE = os.path.join(C.ROOT, "runs", "pipeline_cache.pkl")


# ---------------------------------------------------------------- NER models
def crf_feats(words, i, lem=None, pos=None):
    w = words[i]
    f = {"bias": 1.0, "w": w, "suf1": w[-1:], "suf2": w[-2:], "suf3": w[-3:], "pre2": w[:2], "pre3": w[:3],
         "len": min(len(w), 10), "isdigit": any(c.isdigit() for c in w),
         "isdev": all("ऀ" <= c <= "ॿ" for c in w)}
    for k in (-2, -1, 1, 2):
        j = i + k
        f[f"w{k}"] = words[j] if 0 <= j < len(words) else ("<S>" if j < 0 else "</S>")
    f["w-1|w"] = f["w-1"] + "|" + w
    f["w|w+1"] = w + "|" + f["w1"]
    if lem is not None:
        f["lem"] = lem[i]
        f["lem-1"] = lem[i - 1] if i > 0 else "<S>"
        f["lem+1"] = lem[i + 1] if i + 1 < len(words) else "</S>"
    if pos is not None:
        f["pos"] = pos[i]
        f["pos-1"] = pos[i - 1] if i > 0 else "<S>"
        f["pos+1"] = pos[i + 1] if i + 1 < len(words) else "</S>"
        f["pos-1|pos"] = f["pos-1"] + "|" + pos[i]
        f["pos|pos+1"] = pos[i] + "|" + f["pos+1"]
    return f


class Tools:
    """Lazy NPLTK components with per-word / per-sentence caches."""

    def __init__(self):
        from npltk import Lemmatizer, NERTagger, POSTagger
        self.lemmatizer = Lemmatizer(cache_size=500_000)
        self.pos = POSTagger(device="cpu")
        self.ner = NERTagger(device="cpu")
        self._pos_cache = {}

    def lemmas(self, words):
        return [self.lemmatizer.lemmatize(w) for w in words]

    def pos_tags(self, words):
        key = tuple(words)
        if key not in self._pos_cache:
            self._pos_cache[key] = self.pos.tag(list(words)) if words else []
        return self._pos_cache[key]

    def bilstm(self, words):
        if not words:
            return []
        ner = self.ner
        ids = torch.tensor([ner._encode_tokens(list(words))])
        ch = torch.tensor([ner._encode_chars(list(words))])
        with torch.no_grad():
            p = ner.model(ids, ch, torch.ones_like(ids, dtype=torch.bool))[0]
        return [ner.id2label[i] for i in p]


class CRFNer:
    def __init__(self, tools, use_lem=False, use_pos=False):
        self.tools, self.use_lem, self.use_pos = tools, use_lem, use_pos
        self.crf = None

    def _x(self, words):
        lem = self.tools.lemmas(words) if self.use_lem else None
        pos = self.tools.pos_tags(words) if self.use_pos else None
        return [crf_feats(words, i, lem, pos) for i in range(len(words))]

    def fit(self, sents):
        X = [self._x([w for w, _ in s]) for s in sents]
        Y = [[t for _, t in s] for s in sents]
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150,
                                        all_possible_transitions=True)
        self.crf.fit(X, Y)
        return self

    def tag(self, words):
        return list(self.crf.predict_single(self._x(list(words)))) if words else []


# ---------------------------------------------------------------- helpers
def gold_spans(test):
    return [C.tags_to_spans(tags, offs) for _, offs, tags in test]


def run_raw(tagger, tokenize, test):
    """tokenize(text) -> [(s, e)]; tagger(words) -> tags; returns predicted char spans per sentence."""
    out = []
    for text, _, _ in test:
        offs = tokenize(text)
        out.append(C.tags_to_spans(tagger([text[s:e] for s, e in offs]), offs))
    return out


def brief(sc):
    return {"p": round(sc["micro_p"], 4), "r": round(sc["micro_r"], 4), "micro_f1": round(sc["micro_f1"], 4),
            "macro_f1": round(sc["macro_f1"], 4), "per_type_f1": {t: round(v["f1"], 4) for t, v in sc["per_type"].items()}}


def surface_set(text, spans):
    """Entities as (surface without spaces or zero-width chars, type): comparable across normalization."""
    drop = {"​", "‌", "‍", "﻿", "­"}
    out = set()
    for s, e, t in spans:
        surf = unicodedata.normalize("NFC", "".join(c for c in text[s:e] if not c.isspace() and c not in drop))
        out.add((surf, t))
    return out


def prf_sets(G, P):
    tp = sum(len(g & p) for g, p in zip(G, P))
    ng, np_ = sum(map(len, G)), sum(map(len, P))
    pr, rc = tp / max(np_, 1), tp / max(ng, 1)
    return {"p": round(pr, 4), "r": round(rc, 4), "f1": round(2 * pr * rc / (pr + rc) if pr + rc else 0.0, 4)}


def add_noise(text, rng):
    """Synthetic encoding noise of the kinds the normalizer targets (labels are unaffected)."""
    out = []
    for ch in text:
        r = rng.random()
        if ch == " ":
            out.append(" " if r < 0.10 else ("  " if r < 0.25 else " "))
            continue
        out.append(ch)
        if "ऀ" <= ch <= "ॿ":
            if r < 0.03:
                out.append("​")            # zero-width space inside a word
            elif r < 0.05:
                out.append("﻿")            # stray BOM
            elif r < 0.07 and "ा" <= ch <= "ौ":
                out.append(ch)                  # doubled vowel sign
    return unicodedata.normalize("NFD", "".join(out)) if rng.random() < 0.5 else "".join(out)


# ---------------------------------------------------------------- main
def main():
    res = {}
    tr_tok, dv_tok, te_tok = C.load_token_splits()
    _, _, test = T.load_gold_splits()
    G = gold_spans(test)
    tools = Tools()
    t0 = time.time()

    from npltk import create_tokenizer
    npl = {m: create_tokenizer(mode=m) for m in ("rule", "hybrid", "word")}
    seg = Segmenter.load()
    tokenizers = {
        "gold tokens (upper bound)": None,
        "whitespace": T.chunks,
        "NPLTK rule": lambda t: [(x.start, x.end) for x in npl["rule"].tokenize(t)],
        "NPLTK hybrid (SentencePiece)": lambda t: [(x.start, x.end) for x in npl["hybrid"].tokenize(t)],
        "NPLTK word mode (lexicon)": lambda t: [(x.start, x.end) for x in npl["word"].tokenize(t)],
        "learned segmenter (CRF)": seg.tokenize,
    }

    # ---- NER models
    crf = {}
    for name, (ul, up) in {"base": (False, False), "+lemma": (True, False), "+POS": (False, True),
                           "+lemma+POS": (True, True)}.items():
        t1 = time.time()
        crf[name] = CRFNer(tools, ul, up).fit(tr_tok)
        print(f"trained CRF {name} in {time.time()-t1:.0f}s", flush=True)
    taggers = {"CRF": crf["base"].tag, "BiLSTM-CRF (shipped)": tools.bilstm}

    # ---- E1 tokenizer -> NER
    res["E1_tokenizer_to_ner"] = {}
    gold_offs = [o for _, o, _ in test]
    for tname, tk in tokenizers.items():
        row = {}
        if tk is not None:
            row["segmentation_agreement_f1"] = round(
                T.score_segmentation(gold_offs, [tk(t) for t, _, _ in test])["f1"], 4)
        for nname, tg in taggers.items():
            if tk is None:
                P = [C.tags_to_spans(tg([text[s:e] for s, e in offs]), offs) for text, offs, _ in test]
            else:
                P = run_raw(tg, tk, test)
            row[nname] = brief(C.span_scores(G, P))
        res["E1_tokenizer_to_ner"][tname] = row
        print("E1", tname, {k: (v if isinstance(v, float) else v["micro_f1"]) for k, v in row.items()}, flush=True)

    # ---- E2 lemma / POS features
    res["E2_features"] = {}
    gold_tags = [[t for _, t in s] for s in te_tok]
    for name, m in crf.items():
        pred = [m.tag([w for w, _ in s]) for s in te_tok]
        row = {"gold_tokens_seqeval": brief(C.seqeval_scores(gold_tags, pred)),
               "raw_text_learned_segmenter": brief(C.span_scores(G, run_raw(m.tag, seg.tokenize, test)))}
        res["E2_features"][name] = row
        print("E2", name, row["gold_tokens_seqeval"]["micro_f1"], row["raw_text_learned_segmenter"]["micro_f1"], flush=True)

    # ---- E3 normalizer
    from npltk.normalizer import NormalizerConfig, build_normalizer
    norm_default = build_normalizer()
    norm_digits = build_normalizer(NormalizerConfig(digit_normalize=True))
    rng = random.Random(7)
    noisy = [add_noise(text, rng) for text, _, _ in test]
    Gs = [surface_set(text, g) for (text, _, _), g in zip(test, G)]
    res["E3_normalizer"] = {}

    def e3(texts, norm):
        P = []
        for tx in texts:
            tx2 = norm.normalize(tx).text if norm else tx
            offs = seg.tokenize(tx2)
            P.append(surface_set(tx2, C.tags_to_spans(crf["base"].tag([tx2[s:e] for s, e in offs]), offs)))
        return prf_sets(Gs, P)

    clean = [text for text, _, _ in test]
    for label, texts, norm in [("clean text, no normalizer", clean, None),
                               ("clean text, default normalizer", clean, norm_default),
                               ("clean text, normalizer + digits to ASCII", clean, norm_digits),
                               ("noisy text, no normalizer", noisy, None),
                               ("noisy text, default normalizer", noisy, norm_default)]:
        res["E3_normalizer"][label] = e3(texts, norm)
        print("E3", label, res["E3_normalizer"][label], flush=True)
    res["E3_noise_note"] = ("Synthetic noise: no-break and doubled spaces, zero-width spaces and BOMs inside words, "
                            "doubled vowel signs, NFD decomposition for half the sentences (seed 7).")
    res["E3_noisy_sentences_changed"] = sum(a != b for a, b in zip(noisy, clean))

    # ---- E4 stop words and lemmatized input
    from npltk.stop_word.remover import StopWordRemover
    sw = StopWordRemover()
    stop = set(getattr(sw, "stopwords", None) or getattr(sw, "_stopwords", None) or [])
    res["E4_destructive_steps"] = {"stop_word_list_size": len(stop)}

    def no_stop(text):
        return [(s, e) for s, e in seg.tokenize(text) if text[s:e] not in stop]

    res["E4_destructive_steps"]["baseline (learned segmenter, CRF)"] = brief(
        C.span_scores(G, run_raw(crf["base"].tag, seg.tokenize, test)))
    res["E4_destructive_steps"]["stop words removed before NER"] = brief(
        C.span_scores(G, run_raw(crf["base"].tag, no_stop, test)))
    res["E4_destructive_steps"]["words replaced by lemmas before NER"] = brief(
        C.span_scores(G, run_raw(lambda ws: crf["base"].tag(tools.lemmas(ws)), seg.tokenize, test)))
    for k, v in res["E4_destructive_steps"].items():
        print("E4", k, v if isinstance(v, int) else v["micro_f1"], flush=True)

    res["elapsed_s"] = round(time.time() - t0)
    with open(os.path.join(C.RESULTS, "pipeline_ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
