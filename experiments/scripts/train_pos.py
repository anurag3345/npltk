"""Train and evaluate the NPLTK POS tagger (character-CNN + BiLSTM + CRF) on the Nepali National Corpus.

Protocol
  * Split: 90% train, 5% dev, 5% test inside each of the corpus's four parts, decided by a
    hash of the sentence, so identical sentences never sit on both sides.
  * Model selection: dev token accuracy after each epoch, early stopping.
  * The test set is scored once, with the selected weights.
  * Reported: token accuracy, macro and weighted F1, accuracy on words unseen in training,
    sentence accuracy, accuracy by corpus part, per-tag scores and the commonest confusions.

The saved checkpoint has the format the npltk POSTagger loads.

Usage:
  python train_pos.py --data DIR_WITH_GZ_FILES --out results_dir --seed 1
  python train_pos.py --data DIR --limit 3000 --epochs 1        (smoke test)
"""
import argparse
import ast
import collections
import csv
import gzip
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torchcrf import CRF

PARTS = ("cs", "newspaper-journal", "books", "webtext")
csv.field_size_limit(10 ** 9)


# ----------------------------------------------------------------------------- data
def split_of(words):
    h = int(hashlib.md5(" ".join(words).encode("utf-8")).hexdigest()[:8], 16) % 100
    return "test" if h < 5 else ("dev" if h < 10 else "train")


def load(data_dir, limit=0):
    out = {"train": [], "dev": [], "test": []}
    for part in PARTS:
        n = 0
        with gzip.open(os.path.join(data_dir, part + ".gz"), "rt", encoding="utf-8", newline="") as fh:
            rd = csv.reader(fh)
            next(rd)
            for row in rd:
                if len(row) != 2:
                    continue
                try:
                    w, t = ast.literal_eval(row[0]), ast.literal_eval(row[1])
                except (ValueError, SyntaxError):
                    continue
                if not w or len(w) != len(t) or not all(x.strip() for x in w) or len(w) > 150:
                    continue
                out[split_of(w)].append((w, t, part))
                n += 1
                if limit and n >= limit:
                    break
    return out


# ----------------------------------------------------------------------------- model
class CharCNNEncoder(nn.Module):
    """Character CNN over each word. With several kernel sizes it reads character
    2-, 3-, 4- and 5-grams at once, which is what captures Nepali endings of
    different lengths (-छ, -एको, -हरू, -इन्छ)."""

    def __init__(self, char_vocab_size, char_emb_dim=32, out_channels=64, kernel_size=3, padding_idx=0, kernel_sizes=None):
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=padding_idx)
        self.relu = nn.ReLU()
        if kernel_sizes:
            self.convs = nn.ModuleList(nn.Conv1d(char_emb_dim, out_channels, k, padding=k // 2) for k in kernel_sizes)
            self.out_dim = out_channels * len(kernel_sizes)
        else:
            self.conv = nn.Conv1d(char_emb_dim, out_channels, kernel_size, padding=kernel_size // 2)
            self.out_dim = out_channels

    def forward(self, chars):
        b, s, w = chars.size()
        x = self.char_emb(chars.view(b * s, w)).transpose(1, 2)
        if hasattr(self, "convs"):
            x = torch.cat([torch.max(self.relu(c(x)), dim=2)[0] for c in self.convs], dim=1)
        else:
            x, _ = torch.max(self.relu(self.conv(x)), dim=2)
        return x.view(b, s, -1)


class BiLSTMCRF(nn.Module):
    """Same layout and parameter names as npltk.pos.model.BiLSTMCRF."""

    def __init__(self, word_vocab_size, char_vocab_size, tagset_size, word_emb_dim=100, char_emb_dim=32,
                 char_cnn_out=64, char_kernel_size=3, lstm_hidden_dim=128, lstm_layers=1, dropout=0.3,
                 word_pad_idx=0, char_pad_idx=0, char_kernel_sizes=None, pretrained_vocab_size=0, pretrained_dim=0):
        super().__init__()
        self.word_emb = nn.Embedding(word_vocab_size, word_emb_dim, padding_idx=word_pad_idx)
        self.char_encoder = CharCNNEncoder(char_vocab_size, char_emb_dim, char_cnn_out, char_kernel_size, char_pad_idx,
                                           kernel_sizes=char_kernel_sizes)
        in_dim = word_emb_dim + self.char_encoder.out_dim
        if pretrained_vocab_size:
            # Frozen vectors trained on unlabelled text, with a trainable projection. Words never
            # seen in the tagged corpus still arrive with a meaningful vector.
            self.pre_emb = nn.Embedding(pretrained_vocab_size, pretrained_dim, padding_idx=0)
            self.pre_emb.weight.requires_grad = False
            self.pre_proj = nn.Linear(pretrained_dim, pretrained_dim)
            in_dim += pretrained_dim
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(in_dim, lstm_hidden_dim, num_layers=lstm_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if lstm_layers > 1 else 0.0)
        self.fc = nn.Linear(lstm_hidden_dim * 2, tagset_size)
        self.crf = CRF(tagset_size, batch_first=True)

    def emissions(self, words, chars, pre=None):
        feats = [self.word_emb(words), self.char_encoder(chars)]
        if hasattr(self, "pre_emb"):
            feats.append(torch.tanh(self.pre_proj(self.pre_emb(pre))))
        out, _ = self.lstm(self.dropout(torch.cat(feats, dim=-1)))
        return self.fc(self.dropout(out))

    def forward(self, words, chars, tags=None, mask=None, pre=None):
        em = self.emissions(words, chars, pre)
        m = (torch.ones_like(words) if mask is None else mask).to(torch.bool)
        if tags is not None:
            return -self.crf(em, tags, mask=m, reduction="mean")
        return self.crf.decode(em, mask=m)


SIZES = {
    "small": dict(word_emb_dim=100, char_emb_dim=32, char_cnn_out=64, lstm_hidden_dim=128, lstm_layers=1, dropout=0.3),
    "base": dict(word_emb_dim=160, char_emb_dim=48, char_cnn_out=128, lstm_hidden_dim=256, lstm_layers=2, dropout=0.35),
    # v2: multi-width character CNN, two BiLSTM layers, and (with --embeddings) frozen pre-trained vectors
    "v2": dict(word_emb_dim=64, char_emb_dim=48, char_cnn_out=64, char_kernel_sizes=[2, 3, 4, 5], lstm_hidden_dim=256,
               lstm_layers=2, dropout=0.4),
}


# ----------------------------------------------------------------------------- batching
def encode(sents, w2i, c2i, t2i, p2i=None, max_word_len=24):
    out = []
    for w, t, part in sents:
        out.append(([w2i.get(x, 1) for x in w], [[c2i.get(ch, 1) for ch in x[:max_word_len]] for x in w],
                    [t2i.get(x, 0) for x in t], part, [p2i.get(x, 1) for x in w] if p2i else None))
    return out


def batches(data, bs, shuffle, device, word_dropout=0.0, singletons=None, rng=None):
    order = list(range(len(data)))
    if shuffle:
        rng.shuffle(order)
        chunk = bs * 100
        order = [i for k in range(0, len(order), chunk) for i in sorted(order[k:k + chunk], key=lambda i: len(data[i][0]))]
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
        rng.shuffle(groups)
    else:
        order.sort(key=lambda i: len(data[i][0]))
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    for idx in groups:
        S = max(len(data[i][0]) for i in idx)
        W = max(len(c) for i in idx for c in data[i][1])
        words = torch.zeros((len(idx), S), dtype=torch.long)
        chars = torch.zeros((len(idx), S, W), dtype=torch.long)
        tags = torch.zeros((len(idx), S), dtype=torch.long)
        mask = torch.zeros((len(idx), S), dtype=torch.bool)
        has_pre = data[idx[0]][4] is not None
        pre = torch.zeros((len(idx), S), dtype=torch.long) if has_pre else None
        for r, i in enumerate(idx):
            ws, cs, ts, _, ps = data[i]
            if has_pre:
                pre[r, :len(ps)] = torch.tensor(ps)
            n = len(ws)
            if word_dropout and singletons is not None:
                ws = [1 if (x in singletons and rng.random() < word_dropout) else x for x in ws]
            words[r, :n] = torch.tensor(ws)
            tags[r, :n] = torch.tensor(ts)
            mask[r, :n] = True
            for j, c in enumerate(cs):
                chars[r, j, :len(c)] = torch.tensor(c)
        yield idx, words.to(device), chars.to(device), tags.to(device), mask.to(device), (pre.to(device) if has_pre else None)


@torch.no_grad()
def predict(model, data, device, bs=256):
    model.eval()
    out = [None] * len(data)
    for idx, words, chars, _, mask, pre in batches(data, bs, False, device):
        for i, p in zip(idx, model(words, chars, mask=mask, pre=pre)):
            out[i] = p
    return out


# ----------------------------------------------------------------------------- scoring
def evaluate(sents, enc, pred, i2t, train_vocab, detail=False):
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    gold, hyp, known, parts = [], [], [], []
    sent_ok = 0
    for (w, t, part), p in zip(sents, pred):
        ptags = [i2t[x] for x in p]
        gold += t
        hyp += ptags
        known += [x in train_vocab for x in w]
        parts += [part] * len(w)
        sent_ok += ptags == list(t)
    gold_a, hyp_a, known_a = np.array(gold), np.array(hyp), np.array(known)
    ok = gold_a == hyp_a
    res = {"sentences": len(sents), "tokens": len(gold), "token_accuracy": round(float(ok.mean()), 4),
           "macro_f1": round(float(f1_score(gold, hyp, average="macro", zero_division=0)), 4),
           "weighted_f1": round(float(f1_score(gold, hyp, average="weighted", zero_division=0)), 4),
           "sentence_accuracy": round(sent_ok / len(sents), 4),
           "known_word_accuracy": round(float(ok[known_a].mean()), 4),
           "unknown_word_accuracy": round(float(ok[~known_a].mean()), 4) if (~known_a).any() else None,
           "unknown_word_rate": round(float((~known_a).mean()), 4)}
    pa = np.array(parts)
    res["by_part"] = {p: round(float(ok[pa == p].mean()), 4) for p in PARTS if (pa == p).any()}
    if detail:
        labs = sorted(set(gold))
        pr, rc, f1, sup = precision_recall_fscore_support(gold, hyp, labels=labs, zero_division=0)
        res["per_tag"] = {l: {"precision": round(float(a), 4), "recall": round(float(b), 4), "f1": round(float(c), 4), "support": int(d)}
                          for l, a, b, c, d in zip(labs, pr, rc, f1, sup)}
        conf = collections.Counter((g, h) for g, h in zip(gold, hyp) if g != h)
        res["top_confusions"] = [[g, h, c] for (g, h), c in conf.most_common(30)]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="pos_results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--size", choices=list(SIZES), default="base")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_count", type=int, default=2)
    ap.add_argument("--train_limit", type=int, default=0, help="use at most this many training sentences")
    ap.add_argument("--dev_sample", type=int, default=10000, help="dev sentences scored after each epoch")
    ap.add_argument("--limit", type=int, default=0, help="read only this many sentences per corpus part (smoke test)")
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--embeddings", default="", help=".npz with 'words' and 'vectors' (pre-trained word vectors)")
    ap.add_argument("--emb_vocab", type=int, default=100000, help="how many pre-trained words to keep")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.time()
    sp = load(args.data, args.limit)
    train, dev, test = sp["train"], sp["dev"], sp["test"]
    random.Random(7).shuffle(train)
    if args.train_limit:
        train = train[:args.train_limit]
    dev_s = list(dev)
    random.Random(7).shuffle(dev_s)
    dev_s = dev_s[:args.dev_sample]

    counts = collections.Counter(w for ws, _, _ in train for w in ws)
    w2i = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counts.most_common():
        if c >= args.min_count:
            w2i[w] = len(w2i)
    c2i = {"<PAD>": 0, "<UNK>": 1}
    for ch, _ in collections.Counter(ch for w in counts for ch in w).most_common():
        c2i[ch] = len(c2i)
    t2i = {}
    for _, ts, _ in train:
        for t in ts:
            t2i.setdefault(t, len(t2i))
    i2t = {v: k for k, v in t2i.items()}
    train_vocab = set(counts)
    rare = {w2i[w] for w, c in counts.items() if w in w2i and c <= 3}

    cfg = dict(SIZES[args.size])
    p2i = None
    if args.embeddings:
        z = np.load(args.embeddings, allow_pickle=True)
        pw, pv = list(z["words"][:args.emb_vocab]), z["vectors"][:args.emb_vocab].astype(np.float32)
        p2i = {"<PAD>": 0, "<UNK>": 1}
        for w in pw:
            p2i[w] = len(p2i)
        matrix = np.vstack([np.zeros((1, pv.shape[1]), np.float32), pv.mean(0, keepdims=True), pv])
        cfg.update(pretrained_vocab_size=len(p2i), pretrained_dim=int(pv.shape[1]))
    model = BiLSTMCRF(len(w2i), len(c2i), len(t2i), **cfg)
    if p2i:
        model.pre_emb.weight.data.copy_(torch.from_numpy(matrix))
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=0)
    etr, edv, ete = encode(train, w2i, c2i, t2i, p2i), encode(dev_s, w2i, c2i, t2i, p2i), encode(test, w2i, c2i, t2i, p2i)
    name = f"pos_bilstmcrf_{args.size}{'_ft' if p2i else ''}_s{args.seed}" + (f"_n{args.train_limit}" if args.train_limit else "")
    print(f"[{name}] device={device} params={n_params/1e6:.2f}M train={len(train)} dev={len(dev_s)} test={len(test)} "
          f"words={len(w2i)} tags={len(t2i)} (loaded in {time.time()-t0:.0f}s)", flush=True)

    log = {"name": name, "seed": args.seed, "size": args.size, "config": cfg, "params": n_params, "device": device,
           "train_sentences": len(train), "train_tokens": sum(len(w) for w, _, _ in train), "dev_sentences": len(dev_s),
           "test_sentences": len(test), "vocab": len(w2i), "tags": len(t2i), "pretrained_words": len(p2i) if p2i else 0,
           "test_words_covered_by_pretrained": (round(float(np.mean([w in p2i for ws, _, _ in test for w in ws])), 4) if p2i else None),
           "hparams": {"lr": args.lr, "bs": args.bs, "epochs": args.epochs, "patience": args.patience, "min_count": args.min_count},
           "history": []}
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for _, words, chars, tags, mask, pre in batches(etr, args.bs, True, device, word_dropout=0.3, singletons=rare, rng=rng):
            loss = model(words, chars, tags, mask, pre=pre)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        d = evaluate(dev_s, edv, predict(model, edv, device), i2t, train_vocab)
        sched.step(d["token_accuracy"])
        log["history"].append({"epoch": ep, "train_loss": round(tot / nb, 4), "dev_token_accuracy": d["token_accuracy"],
                               "dev_macro_f1": d["macro_f1"], "dev_unknown_word_accuracy": d["unknown_word_accuracy"],
                               "elapsed_s": round(time.time() - t0)})
        print(f"[{name}] epoch {ep} loss {tot/nb:.4f} dev acc {d['token_accuracy']:.4f} macro-F1 {d['macro_f1']:.4f} "
              f"unknown {d['unknown_word_accuracy']} ({time.time()-t0:.0f}s)", flush=True)
        if d["token_accuracy"] > best:
            best, bad = d["token_accuracy"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            log["best_epoch"] = ep
        else:
            bad += 1
            if bad >= args.patience:
                break
    log["train_time_s"] = round(time.time() - t0)
    model.load_state_dict(best_state)
    model.to(device)
    t1 = time.time()
    pte = predict(model, ete, device)
    log["test_tokens_per_second"] = round(sum(len(w) for w, _, _ in test) / max(time.time() - t1, 1e-9))
    log["test"] = evaluate(test, ete, pte, i2t, train_vocab, detail=True)
    r = log["test"]
    print(f"[{name}] TEST acc {r['token_accuracy']:.4f} macro-F1 {r['macro_f1']:.4f} unknown {r['unknown_word_accuracy']} "
          f"sentence {r['sentence_accuracy']:.4f} by part {r['by_part']} (best epoch {log['best_epoch']})", flush=True)

    os.makedirs(args.out, exist_ok=True)
    if not args.limit:
        with open(os.path.join(args.out, name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=1, ensure_ascii=False)
    if args.save_model:
        state = dict(best_state)
        if "pre_emb.weight" in state:
            state["pre_emb.weight"] = state["pre_emb.weight"].half()      # frozen table: half precision halves the file
        torch.save({"model_state_dict": state, "word2idx": w2i, "char2idx": c2i, "tag2idx": t2i, "pre2idx": p2i,
                    "config": {**cfg, "char_kernel_size": 3}}, os.path.join(args.out, name + ".pth"))


if __name__ == "__main__":
    main()
