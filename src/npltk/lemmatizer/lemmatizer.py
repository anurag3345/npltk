"""
lemmatizer.py
-------------
Dictionary form of a Nepali word.

    नेपालको      -> नेपाल        case markers and the plural are removed
    केटाहरूले    -> केटा
    गर्छन्, गरेको -> गर्नु        verb forms go to the infinitive
    गरिएको      -> गर्नु        passives go to the active verb
    छ, थियो, भयो -> हुनु         irregular verbs
    राम्रा, राम्री -> राम्रो       adjectives go to the -ो form
    अमेरिका, सीमा -> unchanged   words that only look inflected are left alone

Steps, in order:
  1. the dictionary of irregular forms (``data/lemma_dict.json``; also the
     place for your own entries);
  2. splitting of attached markers with the tokenizer's corpus-guided
     splitter, which here also knows the words of the Nepali spell-checking
     dictionary; the stem then goes through steps 1, 3 and 4;
  3. verb analysis against a list of 6,000 verb stems and their conjugation
     rules (see ``verb_analyzer``), skipped for words the National Corpus
     shows are rarely verbs (भन्दा, लागि, दिन);
  4. adjective agreement.
A word none of these recognise is returned unchanged.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path
from typing import FrozenSet, Optional

from .dict_lookup import LemmaDictionary
from .verb_analyzer import VerbAnalyzer

DATA = Path(__file__).parent / "data"
_DEVANAGARI = re.compile(r"^[\u0900-\u0963\u0970-\u097F\u200c\u200d]+$")
# Particles sometimes written attached; removed only from a known word.
_PARTICLES = ("सम्बन्धी", "मात्र", "पट्टि", "सँगै", "संगै", "झैँ", "झैं", "पनि")
# Oblique pronoun stems. With a case marker they are forms of the pronoun
# (यसको -> यो); with a postposition they form adverbs of their own (त्यसपछि).
_OBLIQUE = frozenset({"यस", "त्यस", "उस", "जस", "कस"})
_CASE = frozenset({"को", "का", "की", "कै", "ले", "लाई", "मा", "मै", "बाट", "देखि", "सम्म", "सँग", "सित", "संग", "द्वारा", "हरू", "हरु"})


def _load_set(path: Path) -> FrozenSet[str]:
    if not path.exists():
        return frozenset()
    with open(path, encoding="utf-8") as fh:
        return frozenset(line.strip() for line in fh if line.strip())


class Lemmatizer:
    def __init__(
        self,
        dictionary_path: str | Path | None = None,
        *,
        cache_size: int = 50_000,
        min_root_len: int = 2,
    ) -> None:
        self.dictionary = LemmaDictionary(dictionary_path or DATA / "lemma_dict.json")
        self.verbs = VerbAnalyzer(irregular=self.dictionary.lookup)
        self.not_verbs = _load_set(DATA / "not_verbs.txt")
        self.adjectives = _load_set(DATA / "adjectives.txt")
        self.not_adjective_forms = _load_set(DATA / "adjective_exceptions.txt")
        from ..tokenizer.postposition import PostpositionSplitter, load_lexicon
        self.lexicon = load_lexicon() | _load_set(DATA / "dictionary_words.txt")
        self.splitter = PostpositionSplitter(self.lexicon)
        self.min_root_len = min_root_len          # kept for backward compatibility
        self.cache_size = max(1, cache_size)
        self.cache: "OrderedDict[str, str]" = OrderedDict()

    # ------------------------------------------------------------------
    def lemmatize(self, word: str) -> str:
        cached = self.cache.get(word)
        if cached is not None:
            self.cache.move_to_end(word)
            return cached
        lemma = self._lemma(word)
        self.cache[word] = lemma
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return lemma

    def lemmatize_many(self, words) -> list[str]:
        """Lemmas for a list of words: strings or the tokenizer's ``Token`` objects."""
        return [self.lemmatize(w if isinstance(w, str) else w.text) for w in words]

    # ------------------------------------------------------------------
    def _lemma(self, word: str) -> str:
        if not word or not _DEVANAGARI.match(word):
            return word
        lemma = self.dictionary.lookup(word)
        if lemma is not None:
            return lemma
        base = self._strip_particles(word)
        parts = self.splitter.split(base)
        if len(parts) > 1 and self._plausible_split(parts):
            stem = parts[0]
            if stem in _OBLIQUE and parts[1] not in _CASE:
                return base                       # त्यसपछि, यसअघि: adverbs of their own
            # गरेको = गरे + को: before को/का/की an e-form is a participle, so it is
            # read as a verb even if the same letters are usually a particle (भने).
            participle = parts[1] in ("को", "का", "की") and stem[-1] in "ेए"
            return (self.dictionary.lookup(stem) or self._verb(stem, force=participle)
                    or self._adjective(stem) or stem)
        # A postposition carrying a case marker (बारेमा = बारे + मा) is not a verb form.
        for marker in ("मा", "को", "का", "की", "ले"):
            if not base.endswith(marker) or len(base) <= len(marker) + 1 or base in self.lexicon:
                continue
            stem = base[: -len(marker)]
            if stem.endswith("्"):
                continue
            if marker in ("को", "का", "की") and stem[-1] in "ेए":
                verb = self._verb(stem, force=True)       # नभएको = नभए + को
                if verb is not None:
                    return verb
            if stem in self.not_verbs:
                return stem
        return self._verb(base) or self._adjective(base) or base

    def _strip_particles(self, word: str) -> str:
        changed = True
        while changed:
            changed = False
            for p in _PARTICLES:
                if word.endswith(p) and word[: -len(p)] in self.lexicon:
                    word, changed = word[: -len(p)], True
                    break
        return word

    def _plausible_split(self, parts) -> bool:
        # A stem ending in a halant that is not a known word is the first half
        # of a conjunct, not a word: ठिक्का is not ठिक् + का.
        stem = parts[0]
        return not (stem.endswith("्") and stem not in self.lexicon)

    def _verb(self, word: str, force: bool = False) -> Optional[str]:
        if word in self.not_verbs and not force:
            return None
        return self.verbs.lemma(word)

    def _adjective(self, word: str) -> Optional[str]:
        """राम्रा / राम्री -> राम्रो, for adjectives that inflect for gender and number."""
        if len(word) > 2 and word[-1] in "ाी" and word not in self.not_adjective_forms:
            base = word[:-1] + "ो"
            if base in self.adjectives:
                return base
        return None
