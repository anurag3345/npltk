"""Run every tokenizer on the challenge set (tok_suite.py) and report pass rates by category.

Usage: python bench_tokenizer_suite.py [--show-failures NAME]
"""
import collections
import json
import os
import sys

import common as C
import tok_suite as S
import tok_systems as Y


def main():
    show = sys.argv[sys.argv.index("--show-failures") + 1] if "--show-failures" in sys.argv else None
    systems = dict(Y.baseline_systems())
    import npltk.tokenizer as installed
    systems.update(Y.npltk_systems(installed, "NPLTK 0.3.3"))
    repo = Y.repo_tokenizer_pkg()
    systems.update(Y.npltk_systems(repo, "NPLTK (repo)"))

    cats = list(dict.fromkeys(c for c, _, _ in S.WORD_CASES))
    res = {}
    for name, fn in systems.items():
        per = collections.Counter()
        fails = []
        for cat, text, want in S.WORD_CASES:
            try:
                got = [t for t in fn(text) if t.strip()]
            except Exception as exc:
                got = [f"<error {exc!r}>"]
            if got == want:
                per[cat] += 1
            else:
                fails.append((cat, text, want, got))
        res[name] = {"passed": sum(per.values()), "total": len(S.WORD_CASES),
                     "by_category": {c: [per[c], sum(1 for x in S.WORD_CASES if x[0] == c)] for c in cats},
                     "failures": [{"category": c, "text": t, "expected": w, "got": g} for c, t, w, g in fails]}
        print(f"{name:26s} {res[name]['passed']:2d}/{len(S.WORD_CASES)}  " +
              "  ".join(f"{c}: {per[c]}/{res[name]['by_category'][c][1]}" for c in cats))
        if show and show in name:
            for c, t, w, g in fails:
                print(f"     [{c}] {t!r}\n        want {w}\n        got  {g}")

    sent = dict(Y.baseline_sentence_splitters())
    for label, pkg in (("NPLTK 0.3.3", installed), ("NPLTK (repo)", repo)):
        mod = sys.modules[pkg.__name__ + ".sentence_splitter"]
        sent[label] = (lambda m: lambda t: [s.text for s in m.split_sentences(t)])(mod)
    res_s = {}
    print()
    for name, fn in sent.items():
        fails = []
        for text, want in S.SENTENCE_CASES:
            try:
                got = list(fn(text))
            except Exception as exc:
                got = [f"<error {exc!r}>"]
            if got != want:
                fails.append({"text": text, "expected": want, "got": got})
        res_s[name] = {"passed": len(S.SENTENCE_CASES) - len(fails), "total": len(S.SENTENCE_CASES), "failures": fails}
        print(f"sentences: {name:22s} {res_s[name]['passed']:2d}/{len(S.SENTENCE_CASES)}")
        if show and show in name:
            for f in fails:
                print(f"     {f['text']!r}\n        want {f['expected']}\n        got  {f['got']}")

    with open(os.path.join(C.RESULTS, "tokenizer_suite.json"), "w", encoding="utf-8") as fh:
        json.dump({"word": res, "sentence": res_s}, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
