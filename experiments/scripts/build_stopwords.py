"""Build the NPLTK stop-word list from the Nepali National Corpus (training split only).

A stop word here is a frequent word that carries grammar rather than content. The list is
derived, not hand-picked:

  1. function words: a word whose occurrences in the corpus are at least 70% tagged as a
     postposition or case marker, particle, conjunction, pronoun, determiner, or
     demonstrative / interrogative / relative adverb, and that occurs at least MIN_COUNT times;
  2. auxiliary and light-verb forms: frequent forms of हुनु, रहनु, गर्नु, भन्नु, जानु, आउनu-type
     helpers are limited to हुनु and रहनु (copula and progressive auxiliary), plus the very
     frequent forms of गर्नु ("do", used to build compound verbs);
  3. punctuation, numbers, nouns, adjectives and other verbs are never included.

The corpus's tokens have case markers split off, so the list is meant for word-mode tokens.

Usage: PYTHONPATH=../npltk/src python build_stopwords.py
"""
import collections
import json
import os

import common as C
import nnc_common as N
import pos_common as P

MIN_COUNT = 300            # in 12.9M training tokens: about 23 per million
FUNCTION_SHARE = 0.70
OUT = os.path.join(C.REPO_SRC, "npltk", "stop_word", "nepali_stopwords.txt")
STATS = os.path.join(C.ROOT, "data", "nnc_train_tagclass.json")


def tag_class(t):
    if t[0] == "I":
        return "postposition"
    if t in ("TT", "QQ"):
        return "particle"
    if t[0] == "C":
        return "conjunction"
    if t[0] == "P":
        return "pronoun"
    if t[0] == "D":
        return "determiner"
    if t in ("RD", "RK", "RJ"):
        return "adverb (demonstrative, interrogative, relative)"
    if t[0] == "V":
        return "verb"
    if t[0] == "Y":
        return "punctuation"
    if t[0] == "M":
        return "number"
    return "content"


FUNCTION = {"postposition", "particle", "conjunction", "pronoun", "determiner", "adverb (demonstrative, interrogative, relative)"}


def main():
    from npltk.lemmatizer import Lemmatizer
    L = Lemmatizer()
    cls = collections.defaultdict(collections.Counter)
    for w, t, _ in P.load_split(want=("train",))["train"]:
        for a, b in zip(w, t):
            cls[a][tag_class(b)] += 1
    total_tokens = sum(sum(c.values()) for c in cls.values())
    rows = []
    for w, c in cls.items():
        n = sum(c.values())
        if n < MIN_COUNT or not ("ऀ" <= w[0] <= "ॿ") or w[0] in "।॥":
            continue
        f_share = sum(c[k] for k in FUNCTION) / n
        v_share = c["verb"] / n
        top = c.most_common(1)[0][0]
        why = None
        if f_share >= FUNCTION_SHARE:
            why = max(FUNCTION, key=lambda k: c[k])
        elif v_share >= 0.7:
            lem = L.lemmatize(w)
            if lem in ("हुनु", "रहनु") or (lem == "गर्नु" and n >= 3000):
                why = "auxiliary or light verb (" + lem + ")"
        if why:
            rows.append((w, n, why))
    rows.sort(key=lambda r: -r[1])
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("# NPLTK Nepali stop words. Derived from the Nepali National Corpus (see build_stopwords.py):\n")
        fh.write("# frequent function words, and forms of the auxiliaries हुनु, रहनु and the light verb गर्नु.\n")
        fh.write("# For word-mode tokens (case markers split off). One word per line, most frequent first.\n")
        for w, n, why in rows:
            fh.write(w + "\n")
    by = collections.Counter(r[2].split(" (")[0] for r in rows)
    cover = sum(n for _, n, _ in rows) / total_tokens
    json.dump({"size": len(rows), "by_class": dict(by), "share_of_training_tokens": round(cover, 4),
               "words": [[w, n, why] for w, n, why in rows]}, open(os.path.join(C.RESULTS, "stopwords_built.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("stop words:", len(rows), dict(by), f"cover {100*cover:.1f}% of training tokens")
    print("top 60:", " ".join(w for w, _, _ in rows[:60]))
    print("last 40:", " ".join(w for w, _, _ in rows[-40:]))


if __name__ == "__main__":
    main()
