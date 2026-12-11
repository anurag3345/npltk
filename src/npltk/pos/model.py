import torch
import torch.nn as nn
from torch import Tensor
from torchcrf import CRF


class CharCNNEncoder(nn.Module):
    """Character CNN over each word.

    With ``kernel_sizes`` it reads character n-grams of several widths at once
    (2 to 5 by default in the v2 tagger), which captures Nepali endings of
    different lengths. Without it, it is the single-width encoder of the
    0.3.x models.
    """

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int = 32,
        out_channels: int = 64,
        kernel_size: int = 3,
        padding_idx: int = 0,
        kernel_sizes: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(
            num_embeddings=char_vocab_size,
            embedding_dim=char_emb_dim,
            padding_idx=padding_idx,
        )
        self.relu = nn.ReLU()
        if kernel_sizes:
            self.convs = nn.ModuleList(
                nn.Conv1d(char_emb_dim, out_channels, k, padding=k // 2) for k in kernel_sizes
            )
            self.out_dim = out_channels * len(kernel_sizes)
        else:
            self.conv = nn.Conv1d(
                in_channels=char_emb_dim,
                out_channels=out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            )
            self.out_dim = out_channels

    def forward(self, chars: Tensor) -> Tensor:
        # chars: [B, S, W]
        bsz, seq_len, word_len = chars.size()

        x = chars.view(bsz * seq_len, word_len)   # [B*S, W]
        x = self.char_emb(x)                      # [B*S, W, C]
        x = x.transpose(1, 2)                     # [B*S, C, W]
        if hasattr(self, "convs"):
            x = torch.cat([torch.max(self.relu(c(x)), dim=2)[0] for c in self.convs], dim=1)
        else:
            x = self.relu(self.conv(x))           # [B*S, O, W]
            x, _ = torch.max(x, dim=2)            # [B*S, O]
        x = x.view(bsz, seq_len, -1)              # [B, S, O]
        return x


class BiLSTMCRF(nn.Module):
    def __init__(
        self,
        word_vocab_size: int,
        char_vocab_size: int,
        tagset_size: int,
        word_emb_dim: int = 100,
        char_emb_dim: int = 32,
        char_cnn_out: int = 64,
        char_kernel_size: int = 3,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 1,
        dropout: float = 0.3,
        word_pad_idx: int = 0,
        char_pad_idx: int = 0,
        char_kernel_sizes: list[int] | None = None,
        pretrained_vocab_size: int = 0,
        pretrained_dim: int = 0,
    ) -> None:
        super().__init__()

        self.word_emb = nn.Embedding(
            num_embeddings=word_vocab_size,
            embedding_dim=word_emb_dim,
            padding_idx=word_pad_idx,
        )

        self.char_encoder = CharCNNEncoder(
            char_vocab_size=char_vocab_size,
            char_emb_dim=char_emb_dim,
            out_channels=char_cnn_out,
            kernel_size=char_kernel_size,
            padding_idx=char_pad_idx,
            kernel_sizes=char_kernel_sizes,
        )
        input_size = word_emb_dim + self.char_encoder.out_dim
        if pretrained_vocab_size:
            # Frozen word vectors trained on unlabelled Nepali text, with a
            # trainable projection: a word never seen in the tagged corpus
            # still arrives with a meaningful vector.
            self.pre_emb = nn.Embedding(pretrained_vocab_size, pretrained_dim, padding_idx=0)
            self.pre_emb.weight.requires_grad = False
            self.pre_proj = nn.Linear(pretrained_dim, pretrained_dim)
            input_size += pretrained_dim

        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(lstm_hidden_dim * 2, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)

    def forward(
        self,
        words: Tensor,
        chars: Tensor,
        tags: Tensor | None = None,
        mask: Tensor | None = None,
        pre: Tensor | None = None,
    ):
        feats = [self.word_emb(words), self.char_encoder(chars)]
        if hasattr(self, "pre_emb"):
            if pre is None:
                raise ValueError("this model needs pre-trained word ids (pre=...)")
            feats.append(torch.tanh(self.pre_proj(self.pre_emb(pre))))

        x = torch.cat(feats, dim=-1)
        x = self.dropout(x)

        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out)

        emissions = self.fc(lstm_out)

        # pytorch-crf takes a boolean mask (uint8 is deprecated in recent torch)
        crf_mask = torch.ones_like(words, dtype=torch.bool) if mask is None else mask.bool()

        if tags is not None:
            return -self.crf(emissions, tags, mask=crf_mask, reduction="mean")

        return self.crf.decode(emissions, mask=crf_mask)