"""
postposition.py
---------------
Splitting attached case markers, the plural marker and postpositions off
Nepali words: नेपालको -> नेपाल को, केटाहरूले -> केटा हरू ले.

Nepali writes these attached to the word, while annotated corpora (the
Nelralec tagset used for POS tagging) treat them as separate tokens. A blind
suffix match is not usable: it cuts अमेरिका into अमेरि + का and सीमा into
सी + मा.

The decision is made from corpus evidence, held in ``data/lexemes.txt``: the
words of a 5.6-million-line Nepali corpus that are regularly attested with
case markers of their own (नेपाल: नेपालको, नेपालले, नेपालमा, ...).
Such a word behaves like a dictionary word. For a word w = stem + marker:

  * the stem must be such a word, otherwise nothing is split
    (अमेरिका: "अमेरि" is not a word);
  * if w itself is such a word, it is kept whole
    (सीमा takes its own markers: सीमाको, सीमामा; so does एमाले);
  * unambiguous markers (लाई, बाट, हरू, ...) are split from any known stem,
    and from an unknown stem of three or more characters; postpositions that
    are words of their own (पछि, बीच, ...) are split from known stems only;
  * को, ले, मा and का are also split from an unknown stem of four or more
    characters when the whole word is unknown, which covers rare names;
  * को/का/की after a verb e-form is split (गरेको -> गरे को), as in the
    Nelralec convention.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, List, Optional, Tuple

# Unambiguous: these strings at the end of a word are almost always the marker.
STRONG: Tuple[str, ...] = (
    "लाई", "बाट", "देखि", "सम्म", "सँग", "सित", "संग", "द्वारा", "हरू", "हरु",
    "भित्र", "बाहिर", "भन्दा", "मध्ये", "अनुसार", "समेत", "बाहेक", "सहित",
    "स्थित", "विरुद्ध", "विरूद्ध", "लगायत", "मार्फत", "तर्फ",
)
# Postpositions that are whole words of their own. They are split from any
# known stem, but never from an unknown one. (A word such as नेताहरूबीच takes
# को/का itself, so "is the whole word attested with markers" says nothing here.)
MEDIUM: Tuple[str, ...] = (
    "तिर", "माथि", "मुनि", "पछि", "अघि", "बीच", "बिच", "प्रति", "बारे", "बिना", "विना", "भरि",
    "जस्ता", "जस्तो", "जस्ती", "जस्तै", "सामु", "सामू",
)
# Ambiguous: also common as the ordinary ending of a word (सीमा, बाँकी, पहिले).
WEAK: Tuple[str, ...] = ("को", "का", "की", "ले", "मा", "मै", "कै", "नै", "जी")
# Case markers that may also be split from a stem that is NOT a known word,
# when the stem has four or more characters and the whole word is unknown too.
# This is what handles rare names (विष्णुकुमारीको, तिलकरामले). Among the words
# of the corpus, at least 99% of those ending this way are stem + marker;
# का is not split after "ि" because of the many nouns in -िका (पत्रिका).
_UNKNOWN_STEM_OK = frozenset({"को", "ले", "मा", "का"})
_UNKNOWN_STEM_MIN = 4
SUFFIXES: Tuple[str, ...] = tuple(sorted(set(STRONG) | set(MEDIUM) | set(WEAK), key=len, reverse=True))
_STRONG = frozenset(STRONG)
_MEDIUM = frozenset(MEDIUM)
_GENITIVE = frozenset({"को", "का", "की"})
_PLURAL = frozenset({"हरू", "हरु"})
# A word carrying the dative marker takes no further case marker, so a
# word that is itself attested with markers (जुलाई: जुलाईको, जुलाईमा) is not
# stem + marker, even when its "stem" (जु) happens to be a word.
_FINAL_CASE = frozenset({"लाई"})
# One-letter stems that do take markers (मलाई, मसँग).
_SHORT_STEMS = frozenset({"म"})
# Ordinary words that happen to end in a marker and whose "stem" is also a word.
EXCEPTIONS = frozenset({
    "बोलाई", "सिलाई", "धुलाई", "ढलाई", "गोलाई", "खुलाई", "भलाई", "कलाई", "सलाई", "चलाई",
    "पिलाई", "खेलाई", "मिलाई",
})

DEFAULT_LEXICON_PATH = Path(__file__).parent / "data" / "lexemes.txt"


@lru_cache(maxsize=4)
def load_lexicon(path: Optional[str] = None) -> FrozenSet[str]:
    p = Path(path) if path else DEFAULT_LEXICON_PATH
    with open(p, encoding="utf-8") as f:
        return frozenset(line.strip() for line in f if line.strip())


class PostpositionSplitter:
    """Split a single Devanagari word into stem + attached markers."""

    def __init__(self, lexicon: Optional[FrozenSet[str]] = None, *, max_depth: int = 4) -> None:
        self.lex = lexicon if lexicon is not None else load_lexicon()
        self.max_depth = max_depth
        self._split = lru_cache(maxsize=200_000)(self._segment)

    def _is_stem(self, s: str) -> bool:
        return s in self.lex or s in _SHORT_STEMS

    def _segment(self, word: str, depth: int = 0) -> Tuple[str, ...]:
        if depth >= self.max_depth or len(word) < 2 or word in EXCEPTIONS:
            return (word,)
        known = word in self.lex
        for suf in SUFFIXES:
            if not word.endswith(suf):
                continue
            stem = word[: -len(suf)]
            if not stem:
                continue
            if self._is_stem(stem) or self._segment(stem, depth + 1) != (stem,):
                if suf in _FINAL_CASE:
                    ok = not known
                elif suf in _STRONG or suf in _MEDIUM:
                    ok = True
                elif suf in _GENITIVE and stem[-1] in "ेए" and len(stem) >= 2:
                    ok = True                       # गरेको -> गरे को
                else:
                    ok = not known
            elif suf in _PLURAL:
                ok = len(stem) >= 2                 # the plural marker has no look-alikes
            elif suf in _STRONG:
                ok = len(stem) >= 3 and not known
            elif suf in _UNKNOWN_STEM_OK:
                ok = (not known and len(stem) >= _UNKNOWN_STEM_MIN
                      and not (suf == "का" and stem[-1] == "ि"))
            else:
                ok = False
            if ok:
                return self._segment(stem, depth + 1) + (suf,)
        return (word,)

    def split(self, word: str) -> List[str]:
        """Return the word split into stem + attached markers (or ``[word]``)."""
        return list(self._split(word))
