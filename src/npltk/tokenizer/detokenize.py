from __future__ import annotations

from typing import List

from .types import Token, TokenType


_OPENING_PUNCT = ("(", "[", "{", "«", "“", "‘")


def detokenize_tokens(tokens: List[Token]) -> str:
    """
    Reconstruct text from tokens.

    Tokens carry their character offsets, so two tokens are joined without a
    space exactly when they were adjacent in the source (``prev.end ==
    tok.start``). The result equals the source text with every run of
    whitespace reduced to one space. Tokens whose offsets do not follow on
    from the previous token (for example a hand-built list) fall back to
    spacing rules by token type.
    """
    parts: List[str] = []
    for i, tok in enumerate(tokens):
        if i == 0:
            parts.append(tok.text)
            continue
        prev = tokens[i - 1]
        if tok.start >= prev.end and tok.end - tok.start == len(tok.text):
            parts.append(tok.text if tok.start == prev.end else " " + tok.text)
        elif tok.type in (TokenType.SUBWORD_DEV, TokenType.PUNCT):
            parts.append(tok.text)
        elif prev.type == TokenType.PUNCT and prev.text in _OPENING_PUNCT:
            parts.append(tok.text)
        else:
            parts.append(" " + tok.text)
    return "".join(parts)
