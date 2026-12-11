"""
hybrid_tokenizer.py
-------------------
Stage-2 router: combines the rule engine pre-tokens with a trained
SentencePiece Unigram model to produce sub-word-aware tokens for
Devanagari text while leaving all other token types untouched.

Optionally integrates the StopWordRemover to filter Nepali stopwords
from the tokenization output.
"""
from __future__ import annotations

import os
import unicodedata
from typing import Callable, List, Optional

from .detokenize import detokenize_tokens
from .rule_engine import PreToken, pre_tokenize
from .sentence_splitter import split_sentences, SentenceSpan
from .types import Token, TokenType, TokenizedSentence


# ---------------------------------------------------------------------------
# Lazy import of sentencepiece so the package stays importable even if
# sentencepiece is not installed (users get a clear error only when they
# try to use the hybrid tokenizer, not at import time).
# ---------------------------------------------------------------------------
def _load_sp(model_path: str):
    try:
        import sentencepiece as spm  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sentencepiece is required for NepaliHybridTokenizer. "
            "Install it with:  pip install sentencepiece"
        ) from exc
    proc = spm.SentencePieceProcessor()
    # sentencepiece stubs often expose `Load` while runtime may also allow
    # lowercase `load`; resolve dynamically to keep type-checkers happy.
    loader = getattr(proc, "Load", None) or getattr(proc, "load", None)
    if not callable(loader):
        raise AttributeError("SentencePieceProcessor has no Load/load method")
    loader(model_path)
    return proc


# Default model path — bundled inside the package
_DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "models", "nepali_tokenizer.model")


# ---------------------------------------------------------------------------
# Core helper: expand a WORD_DEV PreToken using the SP model
# ---------------------------------------------------------------------------
def _starts_inside_syllable(piece: str, previous: str) -> bool:
    """True if cutting between *previous* and *piece* would split a written syllable:
    the piece starts with a dependent sign (vowel sign, anusvara, halant, nukta ...)
    or a joiner, or the previous piece ends in a halant or a joiner (a conjunct)."""
    first, last = piece[0], previous[-1]
    return (unicodedata.category(first) in ("Mn", "Mc") or first in "\u200c\u200d"
            or last == "\u094d" or last in "\u200c\u200d")


def _merge_inside_syllable(pieces: List[str]) -> List[str]:
    out: List[str] = []
    for p in pieces:
        if out and p and _starts_inside_syllable(p, out[-1]):
            out[-1] += p
        elif p:
            out.append(p)
    return out


def _expand_dev_token(pt: PreToken, sp, respect_syllables: bool = True) -> List[Token]:
    """
    Run SentencePiece on a single Devanagari word chunk and return its
    pieces with exact character offsets.
    """
    pieces: List[str] = sp.encode(pt.text, out_type=str)

    # If SP returns the word as-is (single piece), emit as WORD_DEV
    if len(pieces) == 1:
        clean = pieces[0].lstrip("\u2581")
        return [Token(clean or pt.text, pt.start, pt.end, TokenType.WORD_DEV)]

    cleaned = [p.lstrip("\u2581") for p in pieces]
    if respect_syllables:
        cleaned = _merge_inside_syllable(cleaned)
        if len(cleaned) == 1:
            return [Token(pt.text, pt.start, pt.end, TokenType.WORD_DEV)]
    if "".join(cleaned) == pt.text:
        # The pieces spell the word exactly: offsets follow from their lengths.
        tokens = []
        pos = pt.start
        for clean in cleaned:
            if clean:
                tokens.append(Token(clean, pos, pos + len(clean), TokenType.SUBWORD_DEV))
                pos += len(clean)
        return tokens

    # SentencePiece normalized the text (for example it dropped a joiner), so
    # the pieces no longer spell the word. Keep the word whole rather than
    # emit pieces with made-up offsets.
    return [Token(pt.text, pt.start, pt.end, TokenType.WORD_DEV)]


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------
class NepaliHybridTokenizer:
    """
    Hybrid rule-based + SentencePiece tokenizer for Nepali text.

    Stage 1 — rule engine:
        Fast regex pre-tokenizer classifies chunks by script type.

    Stage 2 — model router:
        Devanagari (WORD_DEV) chunks → SentencePiece Unigram sub-word model.
        Latin / numbers / punctuation / emoji → passed through unchanged.

    Stopword removal is available via the ``filter_stopwords()`` method,
    which can be called on any token list after tokenization.

    Parameters
    ----------
    model_path : str, optional
        Path to the trained ``nepali_sp.model`` file.
        Defaults to the model bundled inside the package.
    split_into_sentences : bool
        If True (default), ``tokenize_sentences`` groups tokens by sentence.
    keep_punct : bool
        If True (default), punctuation is emitted as PUNCT tokens.
    subword : bool
        If True (default), Devanagari words are segmented into sub-word
        pieces by the SP model.  Set to False to fall back to pure rule-based.
    respect_syllables : bool
        If True (default), a piece never starts inside a written syllable:
        SentencePiece pieces that begin with a dependent sign (आउँछ + ौ) or
        that would break a conjunct are joined to the piece before them. Set
        to False to get the model's raw pieces.
    preprocess : callable, optional
        Optional text preprocessor applied before tokenization (for example,
        normalizer output used during model training). If preprocessing
        changes text length, spans are relative to the preprocessed text.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        split_into_sentences: bool = True,
        keep_punct: bool = True,
        subword: bool = True,
        respect_syllables: bool = True,
        preprocess: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.split_into_sentences = split_into_sentences
        self.keep_punct = keep_punct
        self.subword = subword
        self.respect_syllables = respect_syllables
        self.preprocess = preprocess
        self._sp = None

        if subword:
            path = model_path or _DEFAULT_MODEL
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"SentencePiece model not found at: {path}\n"
                    "Train a model first with:  python scripts/train_tokenizer.py\n"
                    "Then place 'nepali_sp.model' in src/npltk/tokenizer/models/"
                )
            self._sp = _load_sp(path)

    # -------------------------------------------------------------------
    # Internal
    # -------------------------------------------------------------------
    def _pre_to_tokens(self, pre_tokens: List[PreToken]) -> List[Token]:
        """Convert a flat list of PreTokens to final Tokens."""
        out: List[Token] = []
        for pt in pre_tokens:
            if pt.type == TokenType.WORD_DEV and self.subword and self._sp is not None:
                out.extend(_expand_dev_token(pt, self._sp, self.respect_syllables))
            else:
                out.append(Token(pt.text, pt.start, pt.end, pt.type))
        return out

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------
    def tokenize(self, text: str) -> List[Token]:
        """Tokenize *text* into a flat list of Tokens (no sentence grouping)."""
        prepared = self.preprocess(text) if self.preprocess is not None else text
        pre = pre_tokenize(prepared, keep_punct=self.keep_punct)
        return self._pre_to_tokens(pre)

    def tokenize_sentences(self, text: str) -> List[TokenizedSentence]:
        """
        Split *text* into sentences then tokenize each one.
        Token spans are global (relative to the original *text*).
        """
        prepared = self.preprocess(text) if self.preprocess is not None else text

        if not self.split_into_sentences:
            pre = pre_tokenize(prepared, keep_punct=self.keep_punct)
            toks = self._pre_to_tokens(pre)
            return [TokenizedSentence(sentence=prepared, start=0, end=len(prepared), tokens=toks)]

        spans: List[SentenceSpan] = split_sentences(prepared)
        result: List[TokenizedSentence] = []

        for s in spans:
            pre = pre_tokenize(s.text, keep_punct=self.keep_punct)
            local_tokens = self._pre_to_tokens(pre)
            # shift local offsets → global offsets
            global_tokens = [
                Token(t.text, t.start + s.start, t.end + s.start, t.type)
                for t in local_tokens
            ]
            result.append(
                TokenizedSentence(sentence=s.text, start=s.start, end=s.end, tokens=global_tokens)
            )

        return result

    def detokenize(self, tokens: List[Token]) -> str:
        """Reconstruct text from tokens."""
        return detokenize_tokens(tokens)
