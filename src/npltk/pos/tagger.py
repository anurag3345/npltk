from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import torch

from ..models import model_path as _cached_model_path
from ..tokenizer.types import Token


def _as_text(tokens: Sequence[Union[str, Token]]) -> List[str]:
    return [t.text if isinstance(t, Token) else t for t in tokens]


class POSTagger:
    """Part-of-speech tagger (Nelralec tagset).

    It tags words from the word-mode tokenizer. The model file is downloaded
    the first time it is needed (see ``npltk.models``); pass ``model_path`` to
    use a file you already have.
    """

    def __init__(self, model_path: str | None = None, device: str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        from .._neural import LoadedTagger  # here, to avoid a circular import

        self.model_path = str(model_path or _cached_model_path("pos"))
        self._tagger = LoadedTagger(self.model_path, self.device)
        self.model = self._tagger.model
        self.word2idx = self._tagger.word2idx
        self.char2idx = self._tagger.char2idx
        self.tags = list(self._tagger.tags)
        self.tag2idx = {t: i for i, t in enumerate(self.tags)}
        self.idx2tag = dict(enumerate(self.tags))

    def tag(self, tokens: Sequence[Union[str, Token]]) -> List[str]:
        """Tags for a list of words, one per word.

        The words may be strings or the ``Token`` objects the tokenizer returns.
        """
        return self._tagger.tag(_as_text(tokens))

    def tag_with_tokens(self, tokens: Sequence[Union[str, Token]]) -> List[Tuple[str, str]]:
        """(word, tag) pairs for a list of words (strings or ``Token`` objects)."""
        words = _as_text(tokens)
        return list(zip(words, self._tagger.tag(words)))

    def tag_text(self, text: str) -> List[Tuple[str, str]]:
        """Tokenize ``text`` in word mode and tag it."""
        from ..tokenizer.factory import create_tokenizer

        if not hasattr(self, "_tokenizer"):
            self._tokenizer = create_tokenizer(mode="word")
        return self.tag_with_tokens([t.text for t in self._tokenizer.tokenize(text)])
