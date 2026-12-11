from __future__ import annotations

from typing import Callable, Literal, Optional, Union

from .hybrid_tokenizer import NepaliHybridTokenizer
from .tokenizer import NepaliTokenizer
from .word_segmenter import NepaliWordSegmenter

TokenizerMode = Literal["hybrid", "rule", "word"]
TokenizerLike = Union[NepaliTokenizer, NepaliHybridTokenizer, NepaliWordSegmenter]


def create_tokenizer(
    *,
    mode: TokenizerMode = "hybrid",
    split_into_sentences: bool = True,
    keep_punct: bool = True,
    model_path: Optional[str] = None,
    subword: bool = True,
    preprocess: Optional[Callable[[str], str]] = None,
    fallback_to_rule: bool = True,
) -> TokenizerLike:
    """
    Create a tokenizer using one unified API.

    Parameters
    ----------
    mode : {"hybrid", "rule", "word"}
        ``rule`` cuts text into words, numbers, punctuation, URLs and so on.
        ``word`` does the same and also splits attached case markers and the
        plural off words (नेपालको -> नेपाल को); this is the tokenization the
        POS and NER taggers work on.
        ``hybrid`` (default) further cuts Devanagari words into SentencePiece
        sub-word pieces, for use as neural-model input.
    split_into_sentences : bool
        Enable sentence grouping for ``tokenize_sentences``.
    keep_punct : bool
        Preserve punctuation tokens.
    model_path : str, optional
        Path to SentencePiece model when using hybrid mode.
    subword : bool
        Enable subword segmentation in hybrid mode.
    preprocess : callable, optional
        Optional preprocessor used before hybrid tokenization.
    fallback_to_rule : bool
        If True, hybrid init failures fall back to NepaliTokenizer.
    """
    if mode == "rule":
        return NepaliTokenizer(
            split_into_sentences=split_into_sentences,
            keep_punct=keep_punct,
        )

    if mode == "word":
        return NepaliWordSegmenter(
            split_into_sentences=split_into_sentences,
            keep_punct=keep_punct,
        )

    if mode != "hybrid":
        raise ValueError("mode must be one of 'hybrid', 'rule' or 'word'")

    try:
        return NepaliHybridTokenizer(
            model_path=model_path,
            split_into_sentences=split_into_sentences,
            keep_punct=keep_punct,
            subword=subword,
            preprocess=preprocess,
        )
    except Exception as exc:
        if not fallback_to_rule:
            raise
        import warnings
        warnings.warn(
            f"Hybrid tokenizer unavailable ({exc!r}); falling back to rule mode. "
            "Results will differ from the hybrid tokenizer.",
            RuntimeWarning,
            stacklevel=2,
        )
        return NepaliTokenizer(
            split_into_sentences=split_into_sentences,
            keep_punct=keep_punct,
        )
