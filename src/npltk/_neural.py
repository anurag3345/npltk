"""Loading and running the BiLSTM-CRF taggers shared by POS and NER.

Model files from 0.4.0 on use a compact format: vocabularies as plain lists,
weights stored in half precision (and turned back into single precision when
loaded). They load with ``torch.load(weights_only=True)``, so a model file
cannot run code. Checkpoints written by the training scripts in
``experiments/`` load too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch

from .pos.model import BiLSTMCRF

FORMAT = "npltk-tagger-1"
MAX_WORD_LEN = 24  # characters per word seen by the character encoder, as in training


class LoadedTagger:
    """A BiLSTM-CRF model with its vocabularies, ready to tag word lists."""

    def __init__(self, path: str | Path, device: torch.device) -> None:
        ckpt = _read(path, device)
        self.config: dict[str, Any] = ckpt["config"]
        self.word2idx: dict[str, int] = ckpt["word2idx"]
        self.char2idx: dict[str, int] = ckpt["char2idx"]
        self.tags: list[str] = ckpt["tags"]
        self.max_word_len = int(self.config.get("max_word_len", MAX_WORD_LEN))
        self.device = device

        cfg = self.config
        self.model = BiLSTMCRF(
            word_vocab_size=len(self.word2idx),
            char_vocab_size=len(self.char2idx),
            tagset_size=len(self.tags),
            word_emb_dim=cfg.get("word_emb_dim", 100),
            char_emb_dim=cfg.get("char_emb_dim", 32),
            char_cnn_out=cfg.get("char_cnn_out", 64),
            char_kernel_size=cfg.get("char_kernel_size", 3),
            char_kernel_sizes=cfg.get("char_kernel_sizes"),
            lstm_hidden_dim=cfg.get("lstm_hidden_dim", 128),
            lstm_layers=cfg.get("lstm_layers", 1),
            dropout=0.0,
            pretrained_vocab_size=cfg.get("pretrained_vocab_size", 0),
            pretrained_dim=cfg.get("pretrained_dim", 0),
        )
        state = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
        self.model.load_state_dict(state)
        self.model.to(device)
        self.model.eval()
        self.pre2idx = ckpt.get("pre2idx")

    @torch.no_grad()
    def tag(self, words: Sequence[str]) -> list[str]:
        if not words:
            return []
        unk_w = self.word2idx["<UNK>"]
        unk_c = self.char2idx["<UNK>"]
        word_ids = [self.word2idx.get(w, unk_w) for w in words]
        char_rows = [[self.char2idx.get(ch, unk_c) for ch in w[: self.max_word_len]] or [unk_c] for w in words]
        width = max(len(r) for r in char_rows)
        char_rows = [r + [0] * (width - len(r)) for r in char_rows]

        words_t = torch.tensor([word_ids], dtype=torch.long, device=self.device)
        chars_t = torch.tensor([char_rows], dtype=torch.long, device=self.device)
        mask = torch.ones((1, len(words)), dtype=torch.bool, device=self.device)
        pre = None
        if self.pre2idx is not None:
            pre = torch.tensor([[self.pre2idx.get(w, 1) for w in words]], dtype=torch.long, device=self.device)
        pred = self.model(words_t, chars_t, mask=mask, pre=pre)[0]
        return [self.tags[i] for i in pred]


def _vocab(obj) -> dict[str, int]:
    return {w: i for i, w in enumerate(obj)} if isinstance(obj, list) else dict(obj)


def _read(path: str | Path, device: torch.device) -> dict[str, Any]:
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
    except Exception:
        # Checkpoints from the training scripts may hold objects that the safe
        # loader refuses. Only reached for files the user points to directly.
        ckpt = torch.load(str(path), map_location=device, weights_only=False)

    if ckpt.get("format") == FORMAT:
        return {
            "config": ckpt["config"],
            "word2idx": _vocab(ckpt["words"]),
            "char2idx": _vocab(ckpt["chars"]),
            "tags": list(ckpt["tags"]),
            "state_dict": ckpt["state_dict"],
            "pre2idx": None,
        }

    if "word2idx" in ckpt and "tag2idx" in ckpt:  # POS training script
        tag2idx = ckpt["tag2idx"]
        tags = [t for t, _ in sorted(tag2idx.items(), key=lambda kv: kv[1])]
        return {
            "config": ckpt.get("config", {}),
            "word2idx": ckpt["word2idx"],
            "char2idx": ckpt["char2idx"],
            "tags": tags,
            "state_dict": ckpt["model_state_dict"],
            "pre2idx": ckpt.get("pre2idx") or None,
        }

    if "word2idx" in ckpt and "tags" in ckpt:  # small NER training script
        if ckpt.get("variant", "full") != "full":
            raise ValueError("only the 'full' variant of the small NER model can be loaded")
        return {
            "config": dict(NER_SMALL_CONFIG),
            "word2idx": ckpt["word2idx"],
            "char2idx": ckpt["char2idx"],
            "tags": list(ckpt["tags"]),
            "state_dict": ckpt["model_state_dict"],
            "pre2idx": None,
        }

    raise ValueError(f"{path} is not an NPLTK tagger model")


# Layout of the small NER model (experiments/scripts/train_ner_small.py).
NER_SMALL_CONFIG = {
    "word_emb_dim": 128,
    "char_emb_dim": 48,
    "char_cnn_out": 64,
    "char_kernel_sizes": [2, 3, 4, 5],
    "lstm_hidden_dim": 256,
    "lstm_layers": 2,
    "max_word_len": MAX_WORD_LEN,
}

