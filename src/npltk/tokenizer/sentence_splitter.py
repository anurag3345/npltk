"""
sentence_splitter.py
--------------------
Sentence splitter for Nepali text, built on the rule engine's tokens.

Because numbers, abbreviations, URLs and e-mail addresses are already single
tokens, their dots can never end a sentence ("डा. शर्मा", "३.५", "वि.सं.").

A sentence ends
  * after । ॥ ? ! (or a run such as "?!"), together with any closing quotes
    or brackets that follow;
  * after a full stop "." that follows a word and is followed by a space and
    a new word (text that uses "." in place of the danda);
  * at a blank line.
A terminator inside a short parenthesis does not end the sentence:
"उनी (जो हिजो आए।) आज गए।" is one sentence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

from .rule_engine import pre_tokenize
from .types import TokenType


@dataclass(frozen=True)
class SentenceSpan:
    text: str
    start: int
    end: int


DEFAULT_ENDERS: Tuple[str, ...] = ("।", "॥", "?", "!")

_CLOSERS = {'"', "'", "”", "’", ")", "]", "}", "»"}
_OPEN, _CLOSE = {"(", "[", "{"}, {")", "]", "}"}
_PAREN_WINDOW = 12            # an unclosed "(" stops protecting after this many tokens
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_WORDLIKE = {TokenType.WORD_DEV, TokenType.WORD_LAT}


def _is_terminator(tok, enders) -> bool:
    return tok.type == TokenType.PUNCT and all(ch in enders for ch in tok.text)


def split_sentences(text: str, enders: Tuple[str, ...] = DEFAULT_ENDERS) -> List[SentenceSpan]:
    """Split *text* into sentences. Spans index into *text*; the ender stays in its sentence."""
    toks = pre_tokenize(text)
    cuts: List[int] = [m.start() for m in _BLANK_LINE.finditer(text)]

    opened_at: List[int] = []            # token indices of currently open brackets
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        if t.type == TokenType.PUNCT and t.text in _OPEN:
            opened_at.append(i)
        elif t.type == TokenType.PUNCT and t.text in _CLOSE and opened_at:
            opened_at.pop()
        opened_at = [k for k in opened_at if i - k <= _PAREN_WINDOW]

        end = None
        if _is_terminator(t, enders):
            end = i
        elif (t.type == TokenType.PUNCT and t.text == "." and 0 < i < n - 1
              and toks[i - 1].type in _WORDLIKE and toks[i - 1].end == t.start
              and len(toks[i - 1].text) >= 3
              and toks[i + 1].start > t.end
              and (toks[i + 1].type == TokenType.WORD_DEV
                   or (toks[i + 1].type == TokenType.WORD_LAT and toks[i + 1].text[0].isupper()))):
            end = i
        if end is not None:
            inside = bool(opened_at)          # terminator inside a parenthesis
            j = end
            while j + 1 < n and toks[j + 1].type == TokenType.PUNCT and toks[j + 1].text in _CLOSERS \
                    and toks[j + 1].start - toks[j].end <= 1:
                j += 1
                if toks[j].text in _CLOSE and opened_at:
                    opened_at.pop()
            if not inside:
                cuts.append(toks[j].end)
            i = j
        i += 1

    spans: List[SentenceSpan] = []
    prev = 0
    for c in sorted(set(cuts)) + [len(text)]:
        raw = text[prev:c]
        start = prev + (len(raw) - len(raw.lstrip()))
        end = prev + len(raw.rstrip())
        if start < end:
            spans.append(SentenceSpan(text=text[start:end], start=start, end=end))
        prev = c
    return spans
