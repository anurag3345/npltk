"""Lemmatizers and stemmers compared on gold Nepali lemmas.

Gold sets
  UD Nepali-BK   Universal Dependencies treebank, manually annotated (69 sentences, 801 tokens;
                 a folk narrative and a school-textbook essay). CC BY-SA 4.0.
  Affix set      3,401 word forms with lemmas from github.com/dpakpdl/NepaliLemmatizer. The forms
                 are dictionary words with postpositions attached, so it tests marker stripping
                 on rare words, not verbs.

Scores
  lemma accuracy   prediction equals the gold lemma.
  stem accuracy    equal after removing the infinitive ending -नु from both sides. Stemmers
                   return stems (गर्), not lemmas (गर्नु); this score does not penalise that.

Usage: python bench_lemmatizer.py [--show NAME]
"""
import collections
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import common as C
import tok_systems as Y

EXT = os.path.join(C.ROOT, "data", "ext")
SKIP_POS = {"PUNCT", "X", "NUM", "SYM"}


def read_ud():
    rows = []
    for l in open(os.path.join(EXT, "ud_nepali_bk", "ne_bk-ud-test.conllu"), encoding="utf-8"):
        if not l.strip() or l.startswith("#"):
            continue
        c = l.rstrip("\n").split("\t")
        if "-" in c[0] or "." in c[0] or c[3] in SKIP_POS:
            continue
        if c[2] in ("noun", "_", "-"):           # annotation slips in the treebank
            continue
        rows.append((c[1], c[2], c[3]))
    return rows


def read_affix_gold():
    rows = []
    for l in open(os.path.join(EXT, "nepali_lemmatizer_dpakpdl", "gold_data.txt"), encoding="utf-8"):
        p = l.rstrip("\n").split(",", 2)
        if len(p) >= 2 and p[0] and p[1]:
            rows.append((p[0], p[1], "AFFIX"))
    return rows


def destem(w):
    for end in ("्नु", "नु"):
        if w.endswith(end) and len(w) > len(end) + 1:
            return w[: -len(end)]
    return w[:-1] if w.endswith("्") else w


def systems():
    out = {"No lemmatizer (word unchanged)": lambda w: w}
    try:
        import snowballstemmer
        st = snowballstemmer.stemmer("nepali")
        out["Snowball Nepali stemmer"] = st.stemWord
    except Exception as exc:
        print("snowball unavailable", exc)
    try:
        sys.path.insert(0, os.path.join(EXT, "nepali_stemmer_oya163", "pkg"))
        from nepali_stemmer.stemmer import NepStemmer
        ns = NepStemmer()

        def oya(w):
            r = ns.nep_stem(w, clean=False)
            return (r.split() or [w])[0] if isinstance(r, str) else w
        oya("नेपालको")
        out["nepali-stemmer (Koirala and Shakya dictionary)"] = oya
    except Exception as exc:
        print("nepali-stemmer unavailable:", repr(exc)[:150])
    # NPLTK 0.3.3 patch: the build installed in the virtual environment, run in its own process
    # (the new lemmatizer below is imported from the repository under the same package name).
    try:
        import subprocess
        words = sorted({w for rows in (read_ud(), read_affix_gold()) for w, _, _ in rows})
        code = ("import sys, json, warnings; warnings.filterwarnings('ignore'); from npltk import Lemmatizer; l = Lemmatizer(); "
                "print(json.dumps({w: l.lemmatize(w) for w in json.load(sys.stdin)}, ensure_ascii=False))")
        r = subprocess.run([sys.executable, "-c", code], input=json.dumps(words, ensure_ascii=False), capture_output=True, text=True)
        table = json.loads(r.stdout.strip().split("\n")[-1])
        out["NPLTK 0.3.3 patch"] = lambda w: table.get(w, w)
    except Exception as exc:
        print("npltk 0.3.3 unavailable:", repr(exc)[:150])
    try:
        old = Y.load_subpackage("lemmatizer", os.path.join(C.ROOT, "baselines", "npltk_0_3_0"), "npltk_030_lemmatizer")
        out["NPLTK before (0.3.0)"] = old.Lemmatizer().lemmatize
    except Exception as exc:
        print("npltk 0.3.0 baseline unavailable:", repr(exc)[:150])
    try:
        sys.path.insert(0, os.path.join(C.REPO_SRC))
        for m in [k for k in sys.modules if k == "npltk" or k.startswith("npltk.")]:
            del sys.modules[m]
        from npltk.lemmatizer import Lemmatizer as NewLemmatizer
        out["NPLTK new"] = NewLemmatizer().lemmatize
    except Exception as exc:
        print("new npltk lemmatizer unavailable:", repr(exc)[:200])
    return out


def main():
    show = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None
    sets = {"UD Nepali-BK": read_ud(), "Affix set": read_affix_gold()}
    sysms = systems()
    res = {}
    for sname, rows in sets.items():
        res[sname] = {"_n": len(rows)}
        groups = collections.Counter(p for _, _, p in rows)
        print(f"\n{sname}: {len(rows)} words  " + " ".join(f"{k}={v}" for k, v in groups.most_common(8)))
        for name, fn in sysms.items():
            ok = st = 0
            by = collections.Counter()
            changed_wrong = 0
            errs = []
            for w, lem, pos in rows:
                try:
                    p = fn(w)
                except Exception:
                    p = w
                good = p == lem
                ok += good
                st += destem(p) == destem(lem)
                by[pos] += good
                if not good:
                    errs.append((w, lem, p, pos))
                    changed_wrong += (w == lem)
            r = {"lemma_accuracy": round(ok / len(rows), 4), "stem_accuracy": round(st / len(rows), 4),
                 "by_pos": {k: round(by[k] / groups[k], 4) for k in groups},
                 "correct_words_damaged": changed_wrong}
            res[sname][name] = r
            extra = "  ".join(f"{k} {r['by_pos'][k]:.2f}" for k in ("VERB", "NOUN", "AUX", "PRON", "ADV", "PART") if k in r["by_pos"])
            print(f"  {name:48s} lemma {r['lemma_accuracy']:.4f}  stem {r['stem_accuracy']:.4f}  damaged {changed_wrong:3d}  {extra}")
            if show and show in name:
                c = collections.Counter((w, l, p, pos) for w, l, p, pos in errs)
                for (w, l, p, pos), n in c.most_common(70):
                    print(f"       {pos:5s} {w} → gold {l} | got {p}" + (f"  x{n}" if n > 1 else ""))
    with open(os.path.join(C.RESULTS, "lemmatizer_benchmark.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
