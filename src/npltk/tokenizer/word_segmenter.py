"""
word_segmenter.py
-----------------
Word-level tokenizer: the rule engine plus corpus-guided splitting of attached
case markers, the plural marker and postpositions (नेपालको -> नेपाल को).

This is the tokenization the POS and NER taggers work on. Every token keeps
its character offsets into the input, so ``text[t.start:t.end] == t.text``.
"""
from __future__ import annotations

from typing import List, Optional

from .detokenize import detokenize_tokens
from .postposition import PostpositionSplitter
from .rule_engine import pre_tokenize
from .sentence_splitter import split_sentences
from .types import Token, TokenType, TokenizedSentence


class NepaliWordSegmenter:
    def __init__(
        self,
        *,
        split_into_sentences: bool = True,
        keep_punct: bool = True,
        splitter: Optional[PostpositionSplitter] = None,
    ) -> None:
        self.split_into_sentences = split_into_sentences
        self.keep_punct = keep_punct
        self.splitter = splitter or PostpositionSplitter()

    def tokenize(self, text: str) -> List[Token]:
        out: List[Token] = []
        for pt in pre_tokenize(text, keep_punct=self.keep_punct):
            if pt.type == TokenType.WORD_DEV:
                pos = pt.start
                for part in self.splitter.split(pt.text):
                    out.append(Token(part, pos, pos + len(part), TokenType.WORD_DEV))
                    pos += len(part)
            else:
                out.append(Token(pt.text, pt.start, pt.end, pt.type))
        return out

    def tokenize_sentences(self, text: str) -> List[TokenizedSentence]:
        if not self.split_into_sentences:
            return [TokenizedSentence(sentence=text, start=0, end=len(text), tokens=self.tokenize(text))]
        out: List[TokenizedSentence] = []
        for s in split_sentences(text):
            toks = [Token(t.text, t.start + s.start, t.end + s.start, t.type) for t in self.tokenize(s.text)]
            out.append(TokenizedSentence(sentence=s.text, start=s.start, end=s.end, tokens=toks))
        return out

    def detokenize(self, tokens: List[Token]) -> str:
        return detokenize_tokens(tokens)
