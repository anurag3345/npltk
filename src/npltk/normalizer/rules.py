"""
rules.py
--------
All normalization rules for Nepali text.

Each rule is a dataclass with a ``name`` attribute and an ``apply(text)``
method that returns ``(transformed_text, metadata_dict)``.

Rules are designed to be composed in a pipeline (see ``core.Normalizer``).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, List, Set



#  Constants

DEVANAGARI_WORD = re.compile(r"^[\u0900-\u097F]+$")

SPACE_MAP = {
    "\u00A0": " ",   # NBSP
    "\u202F": " ",   # narrow NBSP
    "\u2009": " ",   # thin space
    "\u200B": "",    # ZWSP → remove
    "\uFEFF": "",    # BOM → remove
}

# Every Unicode space separator (category Zs) other than the plain space.
_UNICODE_SPACES = re.compile("[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]")

# Dependent signs: a base letter can carry each of these only once, so an
# immediate repeat is always a typing or conversion error.
_DEPENDENT_SIGNS = "\u0900-\u0903\u093C\u093E-\u094C\u0962\u0963"
_REPEATED_SIGN = re.compile("([" + _DEPENDENT_SIGNS + "])\\1+")
_MIXED_NASAL = re.compile("([\u0901\u0902])[\u0901\u0902]+")   # ंँ / ँं → keep the first

# Vowels typed as two code points that render like one. Ordered: earlier
# repairs feed later ones (अ + ा + े → अ + ो → ओ).
_VOWEL_REPAIRS = (
    ("र्इ", "ई"),      # legacy-font ई:  दुर्इ → दुई, तपार्इं → तपाईं
    ("ाे", "ो"),       # याे → यो
    ("ाै", "ौ"),       # काठमाडाैं → काठमाडौं
    ("अा", "आ"),
    ("अो", "ओ"),
    ("अौ", "औ"),
    ("आे", "ओ"),
    ("आै", "औ"),
    ("एे", "ऐ"),
)
# A vowel sign that already fills the top of the syllable, followed by a stray े / ै.
_REDUNDANT_TOP_SIGN = re.compile("([ोौी])[ेै]+")

_DIGITS = "0-9\u0966-\u096F"
_VISARGA_AS_COLON = re.compile("(?<=[" + _DIGITS + "])ः(?=[" + _DIGITS + "])")
# Words whose final visarga is often typed as an ASCII colon (पुन: → पुनः).
_VISARGA_FINAL = (
    "पुन", "प्राय", "क्रमश", "स्वत", "अन्तत", "सम्भवत", "अत", "मूलत", "विशेषत",
    "सामान्यत", "साधारणत", "पूर्णत", "वस्तुत", "मुख्यत", "फलत", "प्रात", "अन्त",
    "शनै", "मन", "तप", "अध",
)
# Prefixes whose visarga is word-internal (दु:ख → दुःख, नि:शुल्क → निःशुल्क).
_VISARGA_INNER = ("दु", "नि")
_COLON_AS_VISARGA = re.compile(
    "(?<![\u0900-\u097F])(?:(" + "|".join(_VISARGA_FINAL) + "):"
    "|(" + "|".join(_VISARGA_INNER) + "):(?=[\u0915-\u0939]))"
)

#  Nepali digit ↔ ASCII digit 
NEPALI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
ASCII_TO_NEPALI = str.maketrans("0123456789", "०१२३४५६७८९")

#  Quotation marks → standard ASCII quotes 
QUOTE_MAP = {
    "\u201C": '"',   # left double quotation mark  "
    "\u201D": '"',   # right double quotation mark "
    "\u2018": "'",   # left single quotation mark  '
    "\u2019": "'",   # right single quotation mark '
    "\u00AB": '"',   # left guillemet  «
    "\u00BB": '"',   # right guillemet »
    "\u201E": '"',   # double low-9 quotation mark „
    "\u201A": "'",   # single low-9 quotation mark ‚
}

#  Common Nepali abbreviations that contain a dot 
# These should NOT trigger sentence splits.
ABBREVIATIONS: Set[str] = {
    "डा.", "प्रा.", "श्री.", "सु.", "श्रीमती.", "प्रो.",
    "डि.", "नं.", "क.", "ख.", "ग.", "घ.",
    "ई.", "पू.", "उ.", "द.", "रु.",
    "मा.वि.", "ला.वि.", "प्र.अ.", "उ.म.", "जि.",
}

#  Expanded postposition list  (sorted longest-first for greedy match) 
POSTPOSITIONS = sorted({
    # locative / ablative / dative / instrumental
    "देखि", "सम्म", "बाट", "लाई", "सँग", "द्वारा",
    "प्रति", "अनुसार", "भन्दा", "बारेमा", "बारे",
    # genitive
    "को", "का", "की",
    # locative
    "मा",
    # ergative / emphatic / pluralizer
    "ले", "त", "नि", "नै", "पनि",
    "हरू", "हरु",               # plural suffix (both spellings)
    # spatial postpositions
    "भित्र", "बाहिर", "माथि", "तल",
    "अगाडि", "पछाडि", "नजिक", "बिच", "बीच",
    # others
    "सित", "तिर", "भरि", "भर",
    "विना", "बिना",
    "लागि",
    "मुनि",
    "वरिपरि",
}, key=len, reverse=True)

#  Rule 1 — Unicode NFC

@dataclass
class UnicodeNFC:
    """Normalize text to NFC form (canonical decomposition → composition)."""
    name: str = "unicode_nfc"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        out = unicodedata.normalize("NFC", text)
        return out, {"changed": out != text}



#  Rule 2 — Whitespace normalization

@dataclass
class WhitespaceNormalize:
    """Collapse exotic/invisible spaces & multiple blanks into single space."""
    name: str = "whitespace_normalize"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        for k, v in SPACE_MAP.items():
            text = text.replace(k, v)
        text = _UNICODE_SPACES.sub(" ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        return text, {"changed": before != text}



#  Rule 3 — Remove invisible control characters
@dataclass
class RemoveInvisibleChars:
    """Strip control characters (except \\n and \\t) and invisible format
    characters such as the BOM, soft hyphen, word joiner and direction marks.

    ZWJ and ZWNJ are format characters too, but they can be meaningful in
    Devanagari, so they are left to ``ZWJZWNJCleanup``.
    """
    name: str = "remove_invisible_chars"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        removed = 0
        out_chars = []
        for ch in text:
            cat = unicodedata.category(ch)
            if (cat == "Cc" and ch not in ("\n", "\t")) or (cat == "Cf" and ch not in ("\u200C", "\u200D")):
                removed += 1
                continue
            out_chars.append(ch)
        out = "".join(out_chars)
        return out, {"removed": removed, "changed": before != out}


#  Rule 4 — ZWJ / ZWNJ cleanup

@dataclass
class ZWJZWNJCleanup:
    """Remove ZWJ/ZWNJ except where they are meaningful.

    After a halant they select how a conjunct is drawn (गर्\u200dयो, संसद्\u200cमा)
    and are kept. Elsewhere next to Devanagari, digits or spaces they are
    invisible noise and are removed. Between other characters (emoji
    sequences such as family emoji) they are left alone.
    """
    name: str = "zwj_zwnj_cleanup"

    _STRAY = re.compile("(?:(?<=[\u0900-\u094C\u094E-\u097F0-9\\s])|^)[\u200C\u200D]+")

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        out = self._STRAY.sub("", text)
        out = re.sub("(?<=्)([\u200C\u200D])[\u200C\u200D]+", r"\1", out)
        return out, {"changed": before != out}



#  Rule 5 — Halant (virama) cleanup

@dataclass
class HalantCleanup:
    """Collapse repeated halants.

    Joining a halant to the following word is opt-in (``join_space=True``, for
    OCR-damaged text). Many Nepali words end in a halant (छन्, संसद्, विद्युत्),
    so deleting the space after one merges separate words: "आउँछन् र" would
    become "आउँछन्र".
    """
    name: str = "halant_cleanup"
    join_space: bool = False

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        if self.join_space:
            text = re.sub(r"्[ \t]+(?=[\u0915-\u0939\u0958-\u095F])", "्", text)
        text = re.sub(r"्{2,}", "्", text)   # repeated halant
        return text, {"changed": before != text}

#  Rule 6 — Diacritic deduplication

@dataclass
class DiacriticDedupe:
    """Collapse an immediately repeated dependent sign (दुुई → दुई, संंसद → संसद).

    Covers vowel signs, anusvara, chandrabindu, visarga and nukta. When
    anusvara and chandrabindu are stacked (छौंँ) the first one is kept.
    """
    name: str = "diacritic_dedupe"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        text = _REPEATED_SIGN.sub(r"\1", text)
        text = _MIXED_NASAL.sub(r"\1", text)
        return text, {"changed": before != text}


#  Rule 6b — Vowel repair

@dataclass
class VowelRepair:
    """Repair vowels typed as two code points that look like one.

    Legacy-font conversion and some keyboards produce sequences that render
    like the intended vowel but are different strings, so "काठमाडाैं" and
    "काठमाडौं" become two vocabulary entries:

        ा + े → ो      ा + ै → ौ      अ + ा → आ      ए + े → ऐ
        र + ् + इ → ई  (दुर्इ → दुई)   ो + े → ो      (गरेकोे → गरेको)

    Unicode NFC does not unify these, because they are not canonically
    equivalent.
    """
    name: str = "vowel_repair"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        for _ in range(3):                      # repairs can expose new ones
            start = text
            for bad, good in _VOWEL_REPAIRS:
                if bad in text:
                    text = text.replace(bad, good)
            text = _REDUNDANT_TOP_SIGN.sub(r"\1", text)
            text = _REPEATED_SIGN.sub(r"\1", text)
            if text == start:
                break
        return text, {"changed": before != text}


#  Rule 6c — Visarga / colon confusion

@dataclass
class VisargaNormalize:
    """Fix visarga (ः) and colon (:) used for each other.

        १०ः३० → १०:३०   (visarga between digits is a colon)
        पुन:  → पुनः     दु:ख → दुःख   (colon after a known visarga word)

    Only a fixed list of words is touched; a colon after any other word
    ("तस्बिर: रासस") is left as it is.
    """
    name: str = "visarga_normalize"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        text = _VISARGA_AS_COLON.sub(":", text)
        text = _COLON_AS_VISARGA.sub(lambda m: (m.group(1) or m.group(2)) + "ः", text)
        return text, {"changed": before != text}


#  Rule 7 — Quotation mark normalization  

@dataclass
class QuotationNormalize:
    """Normalize fancy/curly quotation marks to plain ASCII quotes."""
    name: str = "quotation_normalize"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        for fancy, plain in QUOTE_MAP.items():
            text = text.replace(fancy, plain)
        return text, {"changed": before != text}


#  Rule 8 — Nepali digit normalization  

@dataclass
class NepaliDigitNormalize:
    """
    Unify digit representations to avoid duplicate vocab entries.
    Default direction: Nepali → ASCII  (२०२६ → 2026).
    Set ``to_nepali=True`` for the reverse.
    """
    name: str = "digit_normalize"
    to_nepali: bool = False

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        table = ASCII_TO_NEPALI if self.to_nepali else NEPALI_TO_ASCII
        text = text.translate(table)
        return text, {"changed": before != text}


#  Rule 9 — Repetition compression (social media)  
@dataclass
class RepetitionCompress:
    """
    Compress characters repeated more than ``max_repeat`` times.
    Handles both single-char runs (हाहाहाहाहा) and multi-char
    syllable-level repetitions.

    Examples:
        हाहाहाहाहा → हाहा
        !!!!!!!    → !!
        aaaaaaa    → aa

    Off by default: in edited text a tripled letter is usually real
    (पीपीपी, आईईई, रासससिन्ह्वा). Enable it for social-media text.
    """
    name: str = "repetition_compress"
    max_repeat: int = 2

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        n = self.max_repeat
        # Digits, dots and whitespace are never compressed: 20000, २०००० and
        # "..." are legitimate.
        safe = r"[^\d\u0966-\u096F.\s]"
        # Single-char runs: (x){n+1,} → x * n
        text = re.sub(r"(" + safe + r")\1{" + str(n) + r",}", r"\1" * n, text)
        # Two-char syllable runs: (xy){n+1,} → xy * n   (catches हाहाहा…)
        text = re.sub(r"(" + safe + r"{2})\1{" + str(n) + r",}", r"\1" * n, text)
        return text, {"changed": before != text}


#  Rule 10 — Script-boundary splitter  

# Patterns to detect Devanagari and Latin blocks
_DEV_CHAR = re.compile(r"[\u0900-\u097F]")
_LAT_CHAR = re.compile(r"[A-Za-z]")
_URL_LIKE = re.compile(r"://|^www\.|[A-Za-z0-9]@[A-Za-z0-9]")


@dataclass
class ScriptBoundarySplit:
    """
    Insert a space at script transitions within a single 'word'.
    Handles mixed tokens common in Nepali social media:
        Facebookमा → Facebook मा
        lockdownको → lockdown को
        #NepaliPride → # NepaliPride (handled separately by HashtagSplit)
    """
    name: str = "script_boundary_split"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        splits = 0

        words = text.split(" ")
        out: List[str] = []

        for word in words:
            if not word:
                out.append(word)
                continue

            # Check if the word contains BOTH Devanagari and Latin chars
            has_dev = bool(_DEV_CHAR.search(word))
            has_lat = bool(_LAT_CHAR.search(word))

            if has_dev and has_lat and not _URL_LIKE.search(word):
                # Insert space at every Dev↔Lat boundary
                new_word = self._split_at_boundaries(word)
                out.append(new_word)
                if new_word != word:
                    splits += 1
            else:
                out.append(word)

        after = " ".join(out)
        return after, {"splits": splits, "changed": before != after}

    @staticmethod
    def _split_at_boundaries(word: str) -> str:
        """Insert spaces at Devanagari ↔ Latin transitions."""
        if len(word) < 2:
            return word

        parts: List[str] = [word[0]]
        for i in range(1, len(word)):
            prev_dev = bool(_DEV_CHAR.match(word[i - 1]))
            curr_dev = bool(_DEV_CHAR.match(word[i]))
            prev_lat = bool(_LAT_CHAR.match(word[i - 1]))
            curr_lat = bool(_LAT_CHAR.match(word[i]))

            # Transition: Devanagari → Latin  or  Latin → Devanagari
            if (prev_dev and curr_lat) or (prev_lat and curr_dev):
                parts.append(" ")
            parts.append(word[i])

        return "".join(parts)


#  Rule 11 — Hashtag / Mention splitter 

# Only at the start of a token, so e-mail addresses (info@example.com) and
# URL fragments (page#top) are not broken.
_HASHTAG_RE = re.compile(r"(?<!\S)([#@])([\w\u0900-\u097F]+)")


@dataclass
class HashtagMentionSplit:
    """
    Separate # and @ symbols from the word that follows them.
        #नेपाल → # नेपाल
        @username → @ username
    """
    name: str = "hashtag_mention_split"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        text = _HASHTAG_RE.sub(r"\1 \2", text)
        count = len(_HASHTAG_RE.findall(before))
        return text, {"splits": count, "changed": before != text}


#  Rule 12 — Abbreviation protector  

# Build a regex that replaces known abbreviation dots with a placeholder
# so that downstream sentence splitters don't break on them.
_ABBR_PLACEHOLDER = "\uFFF9"   # private-use char, extremely unlikely in text


@dataclass
class AbbreviationProtect:
    """
    Replace dots inside known abbreviations with a placeholder so that
    sentence splitters don't break on them.

    The companion ``AbbreviationRestore`` rule should run AFTER sentence
    splitting to put the dots back.

    Example:
        डा. शर्मा → डा\uFFF9 शर्मा  (internally)
    """
    name: str = "abbreviation_protect"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        protected = 0
        for abbr in sorted(ABBREVIATIONS, key=len, reverse=True):
            if abbr in text:
                safe = abbr.replace(".", _ABBR_PLACEHOLDER)
                text = text.replace(abbr, safe)
                protected += 1
        return text, {"protected": protected, "changed": before != text}


@dataclass
class AbbreviationRestore:
    """Restore abbreviation dots that were protected earlier."""
    name: str = "abbreviation_restore"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        before = text
        text = text.replace(_ABBR_PLACEHOLDER, ".")
        return text, {"changed": before != text}


#  Rule 13 — Postposition split (lexicon-guided, opt-in)
@dataclass
class PostpositionSplit:
    """
    Split attached Nepali postpositions from their root words.
        नेपालबाट → नेपाल बाट
        केटाहरूले → केटा हरू ले

    This changes the text, so it is off by default; word segmentation belongs
    to the tokenizer (``create_tokenizer(mode="word")``), and this rule only
    delegates to the tokenizer's splitter. A blind suffix match must not be
    used here: it splits अमेरिका → अमेरि का, सीमा → सी मा and भारत → भार त.
    """
    name: str = "postposition_split"

    def apply(self, text: str) -> Tuple[str, Dict[str, Any]]:
        splitter = _get_splitter()
        before = text
        out: List[str] = []
        splits = 0
        for tok in text.split(" "):
            if tok and DEVANAGARI_WORD.match(tok):
                parts = splitter.split(tok)
                splits += len(parts) > 1
                out.extend(parts)
            else:
                out.append(tok)
        after = " ".join(out)
        return after, {"splits": splits, "changed": before != after}


_SPLITTER = None


def _get_splitter():
    global _SPLITTER
    if _SPLITTER is None:
        try:
            from npltk.tokenizer.postposition import PostpositionSplitter
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "postposition_split needs the tokenizer's lexicon-guided splitter "
                "(npltk.tokenizer.postposition), which this build does not include."
            ) from exc
        _SPLITTER = PostpositionSplitter()
    return _SPLITTER
