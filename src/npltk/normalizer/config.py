"""
config.py
---------
Toggle individual normalization rules on/off via ``NormalizerConfig``.
"""
from dataclasses import dataclass


@dataclass
class NormalizerConfig:
    """Toggle individual rules.

    The defaults are safe for any Nepali text: they only unify different
    encodings of the same text and never change which words or numbers it
    contains. Rules that do change the text (digit conversion, repetition
    compression, the splitting rules) are off by default; switch them on one
    by one, or start from :meth:`social_media`.
    """

    # ── Encoding clean-up (safe, on by default) ──────────────────────────
    unicode_nfc: bool = True
    whitespace: bool = True
    invisible_chars: bool = True
    zwj_zwnj: bool = True
    halant_cleanup: bool = True
    diacritic_dedupe: bool = True
    vowel_repair: bool = True
    visarga_normalize: bool = True
    quotation_normalize: bool = True
    # Protect-then-restore inside one normalize() call changes nothing. Use the
    # AbbreviationProtect / AbbreviationRestore rules directly around a
    # sentence splitter instead; the flag is kept for compatibility.
    abbreviation_protect: bool = False

    # ── Rules that change the text (off by default) ──────────────────────
    # Converting digits loses the original script and lowers NER accuracy on
    # dates when the model was trained on Devanagari digits.
    digit_normalize: bool = False
    digit_to_nepali: bool = False     # direction: False=Nepali→ASCII, True=ASCII→Nepali
    # In edited text a tripled letter is usually real (पीपीपी, आईईई).
    repetition_compress: bool = False
    # These insert spaces; the tokenizer already separates scripts and symbols.
    script_boundary_split: bool = False
    hashtag_mention_split: bool = False
    # Word segmentation belongs to the tokenizer (mode="word").
    postposition_split: bool = False

    @classmethod
    def social_media(cls) -> "NormalizerConfig":
        """Preset for informal text: also compresses repeated characters and
        separates mixed-script words, hashtags and mentions."""
        return cls(repetition_compress=True, script_boundary_split=True, hashtag_mention_split=True)

    @classmethod
    def minimal(cls) -> "NormalizerConfig":
        """Only Unicode NFC, whitespace and invisible-character clean-up."""
        return cls(zwj_zwnj=False, halant_cleanup=False, diacritic_dedupe=False, vowel_repair=False,
                   visarga_normalize=False, quotation_normalize=False)
