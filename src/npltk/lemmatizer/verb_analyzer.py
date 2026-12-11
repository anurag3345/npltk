"""
verb_analyzer.py
----------------
Analysis of Nepali verb forms: गर्छन्, गरेको, गर्दै, गरिन्छ, नगर्ने -> गर्नु.

A verb form is recognised by undoing one conjugation rule and checking that
what remains is a known verb stem of the right class. The stems
(``data/verb_stems.tsv``) and rules (``data/verb_rules.tsv``) come from the
Nepali spell-checking dictionary compiled by Madan Puraskar Pustakalaya
(Hunspell ne_NP, LGPL 2.1), which describes how each verb class conjugates.

Because the stem must be a real verb, words that merely end like a verb form
are left alone. Conventions:

  * passive forms take the lemma of the active verb (गरिन्छ, गरिएको -> गर्नु);
  * causatives are verbs of their own (गराउँछ -> गराउनु);
  * a main verb written together with an auxiliary takes the main verb's
    lemma (गर्नुपर्छ, गरिरहेको, बस्थियो -> गर्नु, गर्नु, बस्नु);
  * when a form fits two verbs (जाने: जानु or जान्नु) the more common verb wins.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

DATA = Path(__file__).parent / "data"

# Verbs that follow a main verb in compound forms.
AUXILIARIES = frozenset({
    "हुनु", "रहनु", "सक्नु", "पर्नु", "दिनु", "हाल्नु", "राख्नु", "थाल्नु", "लाग्नु", "जानु", "आउनु",
    "लिनु", "छाड्नु", "छोड्नु", "पठाउनु", "बक्सनु", "पाउनु", "चाहनु", "खोज्नु",
})
# What a main verb may end in when an auxiliary is attached to it.
_LINKERS = ("नु", "न", "ने", "दै", "ि", "इ", "ी", "ई", "ेर", "एर", "े", "ए")
# The formal present in -दछ (गर्दछ, पर्दछन्), which the dictionary's rules leave
# out. It attaches to consonant stems (rule class 1).
_FORMAL_PRESENT = ("दछ", "दछन्", "दछु", "दछौ", "दछौँ", "दछौं", "दछस्", "दछे", "दछिन्", "दथ्यो", "दथे", "दथिन्")


class VerbAnalyzer:
    def __init__(
        self,
        stems_path: Optional[Path] = None,
        rules_path: Optional[Path] = None,
        irregular: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self.irregular = irregular or (lambda w: None)
        # stem -> (lemma, classes, frequency of the verb)
        self.stems: Dict[str, Tuple[str, Set[str], int]] = {}
        with open(stems_path or DATA / "verb_stems.tsv", encoding="utf-8") as fh:
            for line in fh:
                stem, lemma, classes, freq = line.rstrip("\n").split("\t")
                self.stems[stem] = (lemma, set(classes.split(",")), int(freq))
        # ending -> [(class, strip, condition)]
        self.rules: Dict[str, List[Tuple[str, str, Optional[re.Pattern]]]] = {}
        self.max_add = 0
        with open(rules_path or DATA / "verb_rules.tsv", encoding="utf-8") as fh:
            for line in fh:
                cls, strip, add, cond = line.rstrip("\n").split("\t")
                strip = "" if strip == "0" else strip
                add = "" if add == "0" else add
                try:
                    pattern = None if cond == "." else re.compile("(?:" + cond + ")$")
                except re.error:
                    continue
                self.rules.setdefault(add, []).append((cls, strip, pattern))
                self.max_add = max(self.max_add, len(add))
        for add in _FORMAL_PRESENT:
            self.rules.setdefault(add, []).append(("1", "", None))

    # ------------------------------------------------------------------
    def _parse(self, word: str) -> Optional[str]:
        """Lemma of the most common verb that *word* is a simple form of."""
        best: Optional[Tuple[int, int, str]] = None
        for k in range(0, min(len(word) - 1, self.max_add) + 1):
            add = word[len(word) - k:] if k else ""
            for cls, strip, pattern in self.rules.get(add, ()):
                base = word[: len(word) - k] + strip
                entry = self.stems.get(base)
                if entry is None or cls not in entry[1]:
                    continue
                if pattern is not None and not pattern.search(base):
                    continue
                cand = (entry[2], len(base), entry[0])
                if best is None or cand > best:
                    best = cand
        return best[2] if best else None

    def _main_verb(self, left: str) -> Optional[str]:
        """Lemma of *left* as the main-verb part of a compound (गर्नु-, गरि-, बस्-)."""
        entry = self.stems.get(left)
        if entry is not None:
            return entry[0]
        if left.endswith(_LINKERS):
            return self._parse(left)
        return None

    def _compound(self, word: str) -> Optional[str]:
        for i in range(2, len(word) - 1):
            right = word[i:]
            aux = self.irregular(right) or self._parse(right)
            if aux not in AUXILIARIES:
                continue
            main = self._main_verb(word[:i])
            if main is not None:
                return main
        return None

    def lemma(self, word: str) -> Optional[str]:
        """Infinitive of *word* if it is a form of a known verb, else None."""
        found = self._parse(word) or self._compound(word)
        if found is None and "ं" in word:
            # anusvara written for chandrabindu: गरौं for गरौँ, जांदा for जाँदा
            alt = word.replace("ं", "ँ")
            found = self._parse(alt) or self._compound(alt)
        if found is None and word.startswith("न") and len(word) > 2:
            rest = word[1:]                      # negative prefix: नगर्ने, नभएको, नहुने
            found = self.irregular(rest) or self._parse(rest) or self._compound(rest)
        return found
