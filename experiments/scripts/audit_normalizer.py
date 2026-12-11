"""Audit a normalizer build: hand-written probe cases + behaviour on real corpus lines.

Usage: PYTHONPATH=<path to npltk/src> python audit_normalizer.py [corpus.txt] [n_lines]

Probes say what a correct normalizer must output. The corpus pass measures, for
the default configuration and for each rule alone, how many lines change, shows
the most frequent word-level changes, and checks two safety properties:
  - idempotence: normalizing twice equals normalizing once;
  - no letter loss: Devanagari letters and digits are never deleted.
"""
import collections
import dataclasses
import json
import sys
import time
import unicodedata

from npltk.normalizer import NormalizerConfig, build_normalizer

ZWJ, ZWNJ, ZWSP, BOM, NBSP = "‍", "‌", "​", "﻿", " "

# (name, input, expected output under the DEFAULT configuration)
PROBES = [
    ("clean sentence unchanged", "नेपालको राजधानी काठमाडौं हो ।", "नेपालको राजधानी काठमाडौं हो ।"),
    ("place name not split", "अमेरिका र भारत सीमा", "अमेरिका र भारत सीमा"),
    ("words ending in suffix-like letters", "जानकारी समय अहिले निर्भर", "जानकारी समय अहिले निर्भर"),
    ("space after halant kept", "उनीहरू आउँछन् र जान्छन् ।", "उनीहरू आउँछन् र जान्छन् ।"),
    ("numbers keep their zeros", "रु २०००० र 1000 जना", "रु २०००० र 1000 जना"),
    ("Devanagari digits kept", "२०८१ साल", "२०८१ साल"),
    ("ellipsis kept", "हेरौं... के हुन्छ", "हेरौं... के हुन्छ"),
    ("double letters kept", "उत्तर बच्चा अन्न पक्का", "उत्तर बच्चा अन्न पक्का"),
    ("ZWJ after halant kept (गर्‍यो)", "उसले गर्" + ZWJ + "यो", "उसले गर्" + ZWJ + "यो"),
    ("ZWNJ after halant kept", "श्रीमान्" + ZWNJ + "को", "श्रीमान्" + ZWNJ + "को"),
    ("stray ZWJ removed", "नेपा" + ZWJ + "ल", "नेपाल"),
    ("zero-width space removed", "काठ" + ZWSP + "माडौं", "काठमाडौं"),
    ("BOM removed", BOM + "नेपाल", "नेपाल"),
    ("NBSP and repeated spaces", "नेपाल" + NBSP + "र   भारत", "नेपाल र भारत"),
    ("NFD recomposed (nukta)", unicodedata.normalize("NFD", "फ़ोन क़ानून"), unicodedata.normalize("NFC", "फ़ोन क़ानून")),
    ("repeated anusvara", "संंसद", "संसद"),
    ("repeated vowel sign", "रामाा", "रामा"),
    ("repeated halant", "विद्््या", "विद्या"),
    ("danda kept", "ऊ आयो। म गएँ॥", "ऊ आयो। म गएँ॥"),
    ("abbreviation kept", "डा. शर्मा आए", "डा. शर्मा आए"),
    ("no placeholder leaks", "मा.वि. र प्रा. ले", "मा.वि. र प्रा. ले"),
    ("URL untouched", "हेर्नुहोस् https://example.com/a_b?x=1", "हेर्नुहोस् https://example.com/a_b?x=1"),
    ("email untouched", "इमेल info@example.com मा", "इमेल info@example.com मा"),
    ("Latin words untouched", "Coffee shop मा Google", "Coffee shop मा Google"),
    ("repeated sign fixed, emphasis kept by default", "धेरैैैैै राम्रो!!!!!!", "धेरै राम्रो!!!!!!"),
    ("abbreviations with tripled letters kept", "पीपीपी मोडेल र आईईई", "पीपीपी मोडेल र आईईई"),
    ("split vowel signs repaired", "काठमाडाैं याे अर्काे गरेकोे", "काठमाडौं यो अर्को गरेको"),
    ("split independent vowels repaired", "अाज अोली एेन", "आज ओली ऐन"),
    ("legacy-font ई repaired", "दुर्इ तपार्इं सरकारलार्इ", "दुई तपाईं सरकारलाई"),
    ("stacked nasal signs", "छौंँ काठमाडौंँ", "छौं काठमाडौं"),
    ("visarga used as colon in a time", "बिहान १०ः३० बजे", "बिहान १०:३० बजे"),
    ("colon used as visarga", "पुन: दु:ख नि:शुल्क प्राय:", "पुनः दुःख निःशुल्क प्रायः"),
    ("label colon kept", "तस्बिर: रासस", "तस्बिर: रासस"),
    ("real visarga kept", "दुःख अतः", "दुःख अतः"),
    ("emoji joiner sequence kept", "खुसी \U0001F468\u200d\U0001F469\u200d\U0001F467", "खुसी \U0001F468\u200d\U0001F469\u200d\U0001F467"),
    ("hashtag kept by default", "#नेपाल @ram", "#नेपाल @ram"),
    ("mixed script kept by default", "Facebookमा", "Facebookमा"),
    ("soft hyphen and direction mark removed", "नेपा\u00adल\u200e भारत", "नेपाल भारत"),
    ("ideographic and thin spaces", "नेपाल\u3000र\u2009भारत", "नेपाल र भारत"),
    ("social: emphasis compressed", "धेरैैैैै राम्रो!!!!!!", "धेरै राम्रो!!", "social"),
    ("social: laughter compressed", "हाहाहाहाहाहा", "हाहा", "social"),
    ("social: numbers still safe", "रु २०००० र 1000...", "रु २०००० र 1000...", "social"),
    ("social: mixed script split", "Facebookमा lockdownको", "Facebook मा lockdown को", "social"),
    ("social: hashtag and mention split", "#नेपाल @ram", "# नेपाल @ ram", "social"),
    ("social: email and URL untouched", "info@example.com https://ex.com/नेपाल#top", "info@example.com https://ex.com/नेपाल#top", "social"),
    ("control characters removed", "नेपाल\x00\x07 भारत", "नेपाल भारत"),
    ("leading/trailing space", "  नेपाल  ", "नेपाल"),
    ("empty string", "", ""),
]


def letters(s):
    """Multiset of Devanagari letters and all digits (what must never be lost)."""
    c = collections.Counter()
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\u200c", "").replace("\u200d", "")   # a joiner can hide a split vowel (अ + ZWJ + ो)
    # the vowel repairs merge two code points into one letter on purpose (अ + ा → आ, र् + इ → ई)
    for bad, good in (("र्इ", "ई"), ("ाे", "ो"), ("ाै", "ौ"), ("अा", "आ"), ("अो", "ओ"), ("अौ", "औ"),
                      ("आे", "ओ"), ("आै", "औ"), ("एे", "ऐ")):
        s = s.replace(bad, good)
    for ch in s:
        o = ord(ch)
        if (0x0904 <= o <= 0x0939) or (0x0958 <= o <= 0x0961) or (0x0966 <= o <= 0x096F) or ch.isdigit():
            c[ch] += 1
    return c


def word_changes(before, after, limit=1):
    """Cheap diff: words of `before` missing from `after`, paired with the words that replaced them."""
    b, a = before.split(), after.split()
    if len(b) == len(a):
        return [(x, y) for x, y in zip(b, a) if x != y][:limit]
    sb, sa = set(b), set(a)
    gone, new = [w for w in b if w not in sa], [w for w in a if w not in sb]
    return [(" ".join(gone[:2]), " ".join(new[:3]))][:limit] if gone or new else [("<spacing>", "<spacing>")]


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else None
    n_lines = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    report = {}

    norm = build_normalizer()
    social = build_normalizer(NormalizerConfig.social_media()) if hasattr(NormalizerConfig, "social_media") else norm
    fails = []
    for name, src, want, *preset in PROBES:
        got = (social if preset else norm).normalize(src).text
        if got != want:
            fails.append({"probe": name, "input": src, "expected": want, "got": got})
    report["probes"] = {"total": len(PROBES), "passed": len(PROBES) - len(fails), "failures": fails}
    print(f"PROBES: {len(PROBES)-len(fails)}/{len(PROBES)} passed")
    for f in fails:
        print(f"  FAIL {f['probe']}: {f['input']!r} -> {f['got']!r} (expected {f['expected']!r})")

    if not corpus:
        return report
    total = sum(1 for _ in open(corpus, encoding="utf-8", errors="ignore"))
    step = max(1, total // n_lines)
    lines = [l.rstrip("\n") for i, l in enumerate(open(corpus, encoding="utf-8", errors="ignore")) if i % step == 0 and l.strip()]
    print(f"\nCORPUS: {len(lines)} lines sampled (every {step}th of {total})")

    t0 = time.time()
    changed = nonidem = lost = 0
    lost_examples = []
    for l in lines:
        out = norm.normalize(l).text
        if out != l.strip():
            changed += 1
        if norm.normalize(out).text != out:
            nonidem += 1
        if letters(l) - letters(out):
            lost += 1
            if len(lost_examples) < 5:
                lost_examples.append((l[:70], out[:70]))
    dt = time.time() - t0
    report["default"] = {"lines": len(lines), "changed_pct": round(100 * changed / len(lines), 2),
                         "not_idempotent": nonidem, "lines_losing_letters_or_digits": lost,
                         "lines_per_second": round(len(lines) / (dt / 2))}
    print(f"default config: {100*changed/len(lines):.2f}% lines changed | non-idempotent {nonidem} | "
          f"lines losing letters/digits {lost} | {len(lines)/(dt/2):.0f} lines/s")
    for b, a in lost_examples:
        print(f"   LOSS {b!r}\n     -> {a!r}")

    flags = [f.name for f in dataclasses.fields(NormalizerConfig) if f.type in (bool, "bool") and f.name != "digit_to_nepali"]
    report["rules"] = {}
    print("\nEach rule alone (on NFC text):")
    for flag in flags:
        cfg = NormalizerConfig(**{f: (f == flag) for f in flags})
        one = build_normalizer(cfg)
        n, ctr = 0, collections.Counter()
        try:
            one.normalize("नेपालको")
        except RuntimeError as exc:
            print(f"  {flag:22s} unavailable: {exc}")
            report["rules"][flag] = {"unavailable": str(exc)}
            continue
        for l in lines:
            src = unicodedata.normalize("NFC", l) if flag != "unicode_nfc" else l
            out = one.normalize(src).text
            if out != src:
                n += 1
                for ch in word_changes(src, out):
                    ctr[ch] += 1
        top = ctr.most_common(8)
        report["rules"][flag] = {"lines_changed_pct": round(100 * n / len(lines), 3),
                                 "top_changes": [[b, a, c] for (b, a), c in top]}
        print(f"  {flag:22s} {100*n/len(lines):7.3f}% lines | " + " ; ".join(f"{b!r}->{a!r} x{c}" for (b, a), c in top[:6]))
    return report


if __name__ == "__main__":
    rep = main()
    if len(sys.argv) > 3:
        json.dump(rep, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
