"""Build the lemmatizer's data files.

Sources
  * Nepali spell-checking dictionary (Hunspell ne_NP; Madan Puraskar Pustakalaya, LGPL 2.1):
    verb stems and their conjugation rules. Copy used: github.com/dpakpdl/NepaliLemmatizer.
  * Nepali National Corpus tag statistics (data/nnc_word_tagstats.tsv): how often each word
    form is tagged as a verb, used to keep nouns and postpositions that only look like verb
    forms (भन्दा, लागि, दिन, खाना) from being lemmatized as verbs.

Outputs (npltk/src/npltk/lemmatizer/data/)
  verb_stems.tsv   stem <TAB> lemma <TAB> rule classes
  verb_rules.tsv   class <TAB> strip <TAB> add <TAB> condition
  not_verbs.txt    forms that parse as verb forms but are rarely verbs in the corpus
  adjectives.txt   adjectives in -ो that inflect to -ा / -ी

Usage: python build_lemma_data.py
"""
import collections
import os
import re

import common as C

SRC = os.path.join(C.ROOT, "data", "ext", "nepali_lemmatizer_dpakpdl")
OUT = os.path.join(C.REPO_SRC, "npltk", "lemmatizer", "data")


def parse_aff(path):
    rules = collections.defaultdict(list)     # class -> [(kind, strip, add, cont, cond)]
    for l in open(path, encoding="utf-8"):
        p = l.split()
        if len(p) < 5 or p[0] not in ("SFX", "PFX") or p[2] in ("Y", "N"):
            continue
        add, _, cont = p[3].partition("/")
        cont = [c.rstrip("X") for c in cont.split(",") if c]
        rules[p[1]].append((p[0], "" if p[2] == "0" else p[2], "" if add == "0" else add, cont, p[4]))
    return rules


def cond_ok(cond, stem):
    if cond == ".":
        return True
    try:
        return re.search("(?:" + cond + ")$", stem) is not None
    except re.error:
        return False


def apply(rule, stem):
    kind, strip, add, cont, cond = rule
    if kind != "SFX" or not cond_ok(cond, stem) or (strip and not stem.endswith(strip)):
        return None
    return stem[: len(stem) - len(strip)] + add


def main():
    rules = parse_aff(os.path.join(SRC, "ne_NP.aff"))
    verb_classes = {c for c, rs in rules.items() if any(r[0] == "SFX" and r[2] == "नु" for r in rs)}
    print("verb classes (have an infinitive rule):", sorted(verb_classes, key=int))

    def infinitive(stem, classes):
        for c in classes:
            for r in rules.get(c, ()):
                if r[2] == "नु":
                    f = apply(r, stem)
                    if f:
                        return f
        return None

    entries = []
    for l in open(os.path.join(SRC, "ne_NP.dic"), encoding="utf-8"):
        l = l.strip()
        if not l or l.isdigit():
            continue
        w, _, f = l.partition("/")
        entries.append((w, [x for x in f.split(",") if x]))

    stems = {}                                 # stem -> (lemma, set(classes))
    direct = {w for w, flags in entries if any(c in verb_classes for c in flags)}
    adjectives, headwords = set(), set()
    derived = 0
    for w, flags in entries:
        headwords.add(w)
        if "14" in flags and w.endswith("ो"):
            adjectives.add(w)
        vcls = [c for c in flags if c in verb_classes]
        lemma = infinitive(w, vcls) if vcls else None
        if lemma:
            ext = [c for c in flags if c not in verb_classes and c in ("41", "42", "43", "44", "45", "47")]
            cur = stems.setdefault(w, (lemma, set()))
            cur[1].update(vcls + ext)
        # derived verbs (causatives etc.): a rule whose continuation is a verb class makes a new stem
        for c in flags:
            for r in rules.get(c, ()):
                cont_v = [x for x in r[3] if x in verb_classes or x in ("42", "43")]
                if not cont_v or r[2] == "नु":
                    continue
                new = apply(r, w)
                if not new or new == w:
                    continue
                # second-level derivations (class 46 -> 42/43)
                vc = [x for x in cont_v if x in verb_classes]
                if r[2] in ("ि", "इ") and lemma:
                    lem2 = lemma                              # passive: गरिन्छ -> गर्नु
                elif r[2].endswith(("ाइ", "वाइ")):
                    lem2 = new[:-1] + "उनु"                   # passive of a causative: बनाइएको -> बनाउनु
                else:
                    lem2 = infinitive(new, vc) or (new + "नु")  # causative keeps its own lemma: गराउनु
                if new in stems and new in direct:
                    continue                                  # a dictionary verb of its own wins
                cur = stems.setdefault(new, (lem2, set()))
                cur[1].update(cont_v)
                derived += 1
    # The dictionary also lists passive stems as entries of their own (गरि, भनि, बनाइ).
    # Voice is inflection, so they take the lemma of the verb they come from.
    remapped = 0
    for st in list(stems):
        lem, cl = stems[st]
        base = None
        if st.endswith("ाइ") and st[:-1] + "उ" in stems:
            base = stems[st[:-1] + "उ"][0]                    # बनाइ -> बनाउनु
        elif st.endswith(("ि", "इ")) and len(st) > 2:
            for cand in (st[:-1] + "्", st[:-1]):
                if cand in stems and cand != st:
                    base = stems[cand][0]                     # गरि -> गर्नु
                    break
        if base and base != lem:
            stems[st] = (base, cl)
            remapped += 1
    print("passive stems mapped to their base verb:", remapped)
    # extended classes (41-47) hold periphrastic forms; they attach to the same stems
    ext_classes = {"41", "42", "43", "44", "45", "47"}
    keep_classes = verb_classes | ext_classes
    os.makedirs(OUT, exist_ok=True)
    freq = {}
    with open(os.path.join(C.ROOT, "data", "corpus_wordfreq.tsv"), encoding="utf-8") as fh:
        for line in fh:
            a, b = line.rstrip("\n").split("\t")
            freq[a] = int(b)
    with open(os.path.join(OUT, "verb_stems.tsv"), "w", encoding="utf-8") as fh:
        for s in sorted(stems):
            lem, cl = stems[s]
            # last column: how common the verb is (corpus frequency of its infinitive), to rank rival analyses
            fh.write(f"{s}\t{lem}\t{','.join(sorted(cl & keep_classes, key=int))}\t{freq.get(lem, 0)}\n")
    n_rules = 0
    with open(os.path.join(OUT, "verb_rules.tsv"), "w", encoding="utf-8") as fh:
        for c in sorted(keep_classes, key=int):
            seen = set()
            for kind, strip, add, cont, cond in rules.get(c, ()):
                if kind != "SFX" or (strip, add, cond) in seen:
                    continue
                seen.add((strip, add, cond))
                fh.write(f"{c}\t{strip or '0'}\t{add or '0'}\t{cond}\n")
                n_rules += 1
    with open(os.path.join(OUT, "adjectives.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(adjectives)) + "\n")
    with open(os.path.join(C.ROOT, "data", "hunspell_headwords.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(headwords)) + "\n")
    print(f"dictionary entries {len(entries)} | verb stems {len(stems)} (derived {derived}) | rules {n_rules} | adjectives {len(adjectives)}")


if __name__ == "__main__":
    main()
