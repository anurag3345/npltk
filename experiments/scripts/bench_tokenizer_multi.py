"""Tokenizer checks on seven Nepali datasets.

Part A  Safety on real text (NPLTK rule / word / hybrid): exact offsets, nothing skipped,
        detokenize round trip; tokens per line; speed; sentence counts.
Part B  What the rule engine's special patterns catch (abbreviations, numbers, URLs ...),
        with the most frequent matches, so false positives are visible.
Part C  Sub-word tokenizers compared (NPLTK hybrid vs the tokenizers of pre-trained models):
        pieces per word, share of words kept whole, share of piece boundaries that cut
        inside a written syllable, unknown-token rate.

Usage: python bench_tokenizer_multi.py
"""
import collections
import json
import os
import random
import re
import time
import unicodedata
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import common as C
import eval_normalizer_multi as M
import tok_systems as Y

WS = " \t\n 　​‌‍﻿­‎‏⁠  "
DEVWORD = re.compile(r"^[ऀ-ॣ॰-ॿ]+$")
N_LINES = 4000

HF_MODELS = {
    "mBERT (WordPiece)": "bert-base-multilingual-cased",
    "XLM-R (SentencePiece)": "xlm-roberta-base",
    "MuRIL (WordPiece)": "google/muril-base-cased",
    "IndicBERT v2": "ai4bharat/IndicBERTv2-MLM-only",
    "Nepali DeBERTa (Sakonii)": "Sakonii/deberta-base-nepali",
    "Nepali DistilBERT (Sakonii)": "Sakonii/distilbert-base-nepali",
}


def datasets():
    src = {"News corpus (project)": M.lines_news_corpus(), "EverestNER": M.lines_everest(),
           "Nepali Wikipedia": M.lines_wikipedia(), "Nepali tweets": M.table_tweets()[0],
           "Social-media sentiment": M.table_sentiment()[0], "YouTube comments (NepSA)": M.table_nepsa()[0],
           "News classification": M.table_news_cls()[0]}
    out = {}
    for k, lines in src.items():
        lines = [l for l in lines if l.strip()]
        random.Random(4).shuffle(lines)
        out[k] = lines[:N_LINES]
    return out


def inside_syllable(word, i):
    """True if a cut before word[i] falls inside a written syllable (akshara)."""
    if i <= 0 or i >= len(word):
        return False
    ch, prev = word[i], word[i - 1]
    return unicodedata.category(ch) in ("Mn", "Mc") or prev == "्" or ch in "‌‍" or prev in "‌‍"


def main():
    data = datasets()
    pkg = Y.repo_tokenizer_pkg()
    npl = Y.npltk_objects(pkg)
    split_sentences = __import__("sys").modules[pkg.__name__ + ".sentence_splitter"].split_sentences
    res = {"safety": {}, "patterns": {}, "subword": {}}

    # ---------------- Part A
    for dname, lines in data.items():
        row = {"lines": len(lines)}
        for mode, tk in npl.items():
            bad_off = skipped = bad_rt = ntok = 0
            t0 = time.time()
            toks_all = [tk.tokenize(l) for l in lines]
            dt = time.time() - t0
            for l, toks in zip(lines, toks_all):
                prev = 0
                for t in toks:
                    bad_off += l[t.start:t.end] != t.text or t.start < prev
                    skipped += bool(l[prev:t.start].strip(WS))
                    prev = t.end
                skipped += bool(l[prev:].strip(WS))
                ntok += len(toks)
                want = re.sub(r"[\s​﻿­‎‏⁠]+", " ", l).strip()
                got = re.sub(r"[‌‍]+(?= |$)|(?<= )[‌‍]+|^[‌‍]+", "", tk.detokenize(toks))
                want = re.sub(r"[‌‍]+(?= |$)|(?<= )[‌‍]+|^[‌‍]+", "", want)
                bad_rt += re.sub(" +", " ", got).strip() != re.sub(" +", " ", want).strip()
            row[mode] = {"tokens_per_line": round(ntok / len(lines), 2), "offset_errors": int(bad_off),
                         "skipped_text": int(skipped), "round_trip_failures": int(bad_rt),
                         "tokens_per_second": round(ntok / max(dt, 1e-9))}
        row["sentences_per_line"] = round(sum(len(split_sentences(l)) for l in lines) / len(lines), 2)
        res["safety"][dname] = row
        print(f"A {dname:26s} " + " | ".join(
            f"{m}: {row[m]['tokens_per_line']:.1f} tok/line, off {row[m]['offset_errors']}, skip {row[m]['skipped_text']}, "
            f"rt {row[m]['round_trip_failures']}, {row[m]['tokens_per_second']/1000:.0f}k/s" for m in npl), flush=True)

    # ---------------- Part B
    rule = npl["rule"]
    for dname, lines in data.items():
        kinds = collections.Counter()
        ex = collections.defaultdict(collections.Counter)
        for l in lines:
            for t in rule.tokenize(l):
                kinds[t.type.value] += 1
                if t.type.value in ("ABBR", "URL", "EMAIL", "HASHTAG", "MENTION", "EMOJI", "SYMBOL"):
                    ex[t.type.value][t.text] += 1
        tot = sum(kinds.values())
        res["patterns"][dname] = {"share_pct": {k: round(100 * v / tot, 3) for k, v in kinds.most_common()},
                                  "top": {k: v.most_common(12) for k, v in ex.items()}}
        print(f"B {dname:26s} " + " ".join(f"{k}={100*v/tot:.2f}%" for k, v in kinds.most_common()), flush=True)
        for k in ("ABBR", "SYMBOL"):
            if ex[k]:
                print(f"     {k}: " + " ".join(f"{w}({c})" for w, c in ex[k].most_common(14)), flush=True)

    # ---------------- Part C
    subword = {}
    hyb = npl["hybrid"]

    def npltk_cuts(w):
        toks = hyb.tokenize(w)
        return [t.start for t in toks][1:], False
    subword["NPLTK hybrid (64k unigram)"] = npltk_cuts
    from transformers import AutoTokenizer
    for label, name in HF_MODELS.items():
        try:
            tk = AutoTokenizer.from_pretrained(name)
        except Exception as exc:
            print("C  could not load", name, repr(exc)[:100])
            continue

        def cuts(w, tk=tk):
            enc = tk(w, add_special_tokens=False, return_offsets_mapping=True)
            offs = [o for o in enc["offset_mapping"] if o[1] > o[0]]
            unk = tk.unk_token_id is not None and tk.unk_token_id in enc["input_ids"]
            starts = sorted({s for s, _ in offs})
            return [s for s in starts if s > 0], unk
        subword[label] = cuts

    for dname, lines in data.items():
        words = [w.strip("।॥!?.,;:…—–-(){}[]<>«»\"'‘’“”/\\|") for l in lines[:1500] for w in l.split()]
        words = [w for w in words if DEVWORD.match(w)]
        res["subword"][dname] = {"words": len(words)}
        for label, fn in subword.items():
            pieces = whole = cut = bad = unk = 0
            cache = {}
            for w in words:
                if w not in cache:
                    try:
                        cache[w] = fn(w)
                    except Exception:
                        cache[w] = ([], True)
                c, u = cache[w]
                pieces += len(c) + 1
                whole += not c
                cut += len(c)
                bad += sum(inside_syllable(w, i) for i in c)
                unk += u
            res["subword"][dname][label] = {
                "pieces_per_word": round(pieces / len(words), 3), "words_kept_whole_pct": round(100 * whole / len(words), 1),
                "cuts_inside_syllable_pct": round(100 * bad / max(cut, 1), 1), "unknown_word_pct": round(100 * unk / len(words), 2)}
        print(f"C {dname} ({len(words)} Devanagari words)", flush=True)
        for label in subword:
            r = res["subword"][dname][label]
            print(f"     {label:30s} pieces/word {r['pieces_per_word']:.2f}  whole {r['words_kept_whole_pct']:5.1f}%  "
                  f"cuts inside a syllable {r['cuts_inside_syllable_pct']:5.1f}%  unknown {r['unknown_word_pct']:.2f}%", flush=True)

    with open(os.path.join(C.RESULTS, "tokenizer_multi_dataset.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
