"""Small NER tagger (character CNN + BiLSTM + CRF) on EverestNER: seeds, ablations, error analysis.

Protocol: 10% of the official training set is the dev set (fixed split, common.py); the model is
chosen on dev micro-F1 with early stopping; the test set is scored once. Entity-level scores (seqeval).

Variants (--variant):
  full      character CNN + word embeddings + BiLSTM + CRF
  no_char   without the character encoder
  no_crf    without the CRF layer (independent softmax per token)

Usage: python train_ner_small.py --variant full --seed 1
       python train_ner_small.py --analyse          (error analysis of the saved predictions)
"""
import argparse
import collections
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torchcrf import CRF

import common as C
from train_pos import CharCNNEncoder

OUT = os.path.join(C.RESULTS, "ner_small")


class Tagger(nn.Module):
    def __init__(self, n_words, n_chars, n_tags, use_char=True, use_crf=True, word_dim=128, hidden=256, dropout=0.4):
        super().__init__()
        self.use_char, self.use_crf = use_char, use_crf
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=0)
        dim = word_dim
        if use_char:
            self.char_encoder = CharCNNEncoder(n_chars, 48, 64, kernel_sizes=[2, 3, 4, 5])
            dim += self.char_encoder.out_dim
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(dim, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Linear(hidden * 2, n_tags)
        if use_crf:
            self.crf = CRF(n_tags, batch_first=True)

    def forward(self, words, chars, mask, tags=None):
        x = [self.word_emb(words)] + ([self.char_encoder(chars)] if self.use_char else [])
        out, _ = self.lstm(self.dropout(torch.cat(x, dim=-1)))
        em = self.fc(self.dropout(out))
        if tags is not None:
            if self.use_crf:
                return -self.crf(em, tags, mask=mask, reduction="mean")
            return nn.functional.cross_entropy(em[mask], tags[mask])
        if self.use_crf:
            return self.crf.decode(em, mask=mask)
        pred = em.argmax(-1)
        return [pred[i, :int(mask[i].sum())].tolist() for i in range(pred.size(0))]


def batches(data, bs, shuffle, rng, device, rare=None):
    order = list(range(len(data)))
    if shuffle:
        rng.shuffle(order)
    else:
        order.sort(key=lambda i: len(data[i][0]))
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        S = max(len(data[i][0]) for i in idx)
        W = max(len(c) for i in idx for c in data[i][1])
        words = torch.zeros((len(idx), S), dtype=torch.long)
        chars = torch.zeros((len(idx), S, W), dtype=torch.long)
        tags = torch.zeros((len(idx), S), dtype=torch.long)
        mask = torch.zeros((len(idx), S), dtype=torch.bool)
        for r, i in enumerate(idx):
            ws, cs, ts = data[i]
            if rare is not None:
                ws = [1 if (w in rare and rng.random() < 0.3) else w for w in ws]
            words[r, :len(ws)] = torch.tensor(ws)
            tags[r, :len(ts)] = torch.tensor(ts)
            mask[r, :len(ws)] = True
            for j, c in enumerate(cs):
                chars[r, j, :len(c)] = torch.tensor(c)
        yield idx, words.to(device), chars.to(device), tags.to(device), mask.to(device)


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(args.threads)
    device = args.device
    tr, dv, te = C.load_token_splits()
    counts = collections.Counter(w for s in tr for w, _ in s)
    w2i = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counts.most_common():
        w2i[w] = len(w2i)
    c2i = {"<PAD>": 0, "<UNK>": 1}
    for ch in sorted({ch for w in counts for ch in w}):
        c2i[ch] = len(c2i)
    t2i = {t: i for i, t in enumerate(C.TAGS)}
    rare = {w2i[w] for w, c in counts.items() if c == 1}

    def enc(sents):
        return [([w2i.get(w, 1) for w, _ in s], [[c2i.get(ch, 1) for ch in w[:24]] for w, _ in s], [t2i[t] for _, t in s]) for s in sents]
    etr, edv, ete = enc(tr), enc(dv), enc(te)
    gold = lambda d: [[t for _, t in s] for s in d]
    model = Tagger(len(w2i), len(c2i), len(C.TAGS), use_char=args.variant != "no_char", use_crf=args.variant != "no_crf").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    name = f"ner_small_{args.variant}_s{args.seed}"
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] device={device} params={n_params/1e6:.2f}M train={len(tr)} dev={len(dv)} test={len(te)}", flush=True)

    @torch.no_grad()
    def predict(data):
        model.eval()
        out = [None] * len(data)
        for idx, words, chars, _, mask in batches(data, 128, False, rng, device):
            for i, p in zip(idx, model(words, chars, mask)):
                out[i] = [C.TAGS[x] for x in p]
        return out

    log = {"name": name, "variant": args.variant, "seed": args.seed, "params": n_params, "history": []}
    best, state, bad, t0 = -1, None, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = nb = 0
        for _, words, chars, tags, mask in batches(etr, 32, True, rng, device, rare):
            loss = model(words, chars, mask, tags)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        d = C.seqeval_scores(gold(dv), predict(edv))
        log["history"].append({"epoch": ep, "train_loss": round(tot / nb, 4), "dev_micro_f1": round(d["micro_f1"], 4), "elapsed_s": round(time.time() - t0)})
        print(f"[{name}] epoch {ep} loss {tot/nb:.3f} dev micro-F1 {d['micro_f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if d["micro_f1"] > best:
            best, bad, state = d["micro_f1"], 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
            log["best_epoch"] = ep
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(state)
    t1 = time.time()
    pte = predict(ete)
    log["test_tokens_per_second"] = round(sum(len(s) for s in te) / (time.time() - t1))
    log["train_time_s"] = round(time.time() - t0)
    log["dev_micro_f1"] = round(best, 4)
    log["test"] = C.seqeval_scores(gold(te), pte)
    print(f"[{name}] TEST micro-F1 {log['test']['micro_f1']:.4f} macro-F1 {log['test']['macro_f1']:.4f} (best epoch {log['best_epoch']})", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(log, open(os.path.join(OUT, name + ".json"), "w"), indent=1, default=float)
    json.dump(pte, open(os.path.join(OUT, name + ".pred.json"), "w"), ensure_ascii=False)
    if args.save_model:
        torch.save({"model_state_dict": state, "word2idx": w2i, "char2idx": c2i, "tags": C.TAGS, "variant": args.variant}, os.path.join(OUT, name + ".pth"))


# ----------------------------------------------------------------------------- error analysis
def spans(tags):
    out, cur = [], None
    for i, t in enumerate(tags + ["O"]):
        if cur and (t == "O" or t[:2] == "B-" or t[2:] != cur[2]):
            out.append((cur[0], i, cur[2]))
            cur = None
        if t != "O" and cur is None:
            cur = [i, None, t[2:]]
    return out


def analyse(pred, test, train):
    seen = {(" ".join(w for w, _ in s[a:b])) for s in train for a, b, _ in spans([t for _, t in s])}
    cats, conf = collections.Counter(), collections.Counter()
    by_seen, by_len = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0])
    examples = collections.defaultdict(list)
    spurious = collections.Counter()
    for s, p in zip(test, pred):
        words = [w for w, _ in s]
        g, h = spans([t for _, t in s]), spans(p)
        hset = set(h)
        used = set()
        for (a, b, ty) in g:
            text = " ".join(words[a:b])
            k_seen = "seen in training" if text in seen else "not seen in training"
            k_len = "1 token" if b - a == 1 else ("2 tokens" if b - a == 2 else "3 or more tokens")
            by_seen[k_seen][1] += 1
            by_len[k_len][1] += 1
            over = [x for x in h if x[0] < b and x[1] > a]
            if (a, b, ty) in hset:
                cat = "correct"
                by_seen[k_seen][0] += 1
                by_len[k_len][0] += 1
                used.add((a, b, ty))
            elif any(x[0] == a and x[1] == b for x in over):
                x = next(x for x in over if x[0] == a and x[1] == b)
                cat = "right span, wrong type"
                conf[(ty, x[2])] += 1
                used.add(x)
            elif over:
                cat = "wrong boundary"
                used.update(over)
            else:
                cat = "missed"
            cats[cat] += 1
            if cat != "correct" and len(examples[cat]) < 6:
                examples[cat].append(f"{text} [{ty}]" + (f" → {' | '.join(' '.join(words[x[0]:x[1]]) + ' [' + x[2] + ']' for x in over)}" if over else ""))
        for x in h:
            if x not in used:
                cats["spurious (no gold entity there)"] += 1
                spurious[x[2]] += 1
    n = sum(v for k, v in cats.items() if not k.startswith("spurious"))
    return {"gold_entities": n, "categories": dict(cats), "type_confusions": [[a, b, c] for (a, b), c in conf.most_common(12)],
            "recall_by_seen": {k: [v[0], v[1], round(v[0] / max(v[1], 1), 4)] for k, v in by_seen.items()},
            "recall_by_length": {k: [v[0], v[1], round(v[0] / max(v[1], 1), 4)] for k, v in by_len.items()},
            "spurious_by_type": dict(spurious), "examples": dict(examples)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full", "no_char", "no_crf"], default="full")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if not args.analyse:
        return run(args)
    tr, _, te = C.load_token_splits()
    import glob
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(OUT, "ner_small_*_s*.json"))):
        if not f.endswith(".pred.json"):
            r = json.load(open(f))
            runs[r["variant"]].append(r)
    summary = {}
    for v, rs in runs.items():
        mi, ma = [r["test"]["micro_f1"] for r in rs], [r["test"]["macro_f1"] for r in rs]
        summary[v] = {"seeds": len(rs), "micro_f1_mean": round(float(np.mean(mi)), 4), "micro_f1_std": round(float(np.std(mi)), 4),
                      "macro_f1_mean": round(float(np.mean(ma)), 4), "macro_f1_std": round(float(np.std(ma)), 4),
                      "per_type_f1": {t: round(float(np.mean([r["test"]["per_type"][t]["f1"] for r in rs])), 4) for t in C.TYPES},
                      "per_type_p": {t: round(float(np.mean([r["test"]["per_type"][t]["p"] for r in rs])), 4) for t in C.TYPES},
                      "per_type_r": {t: round(float(np.mean([r["test"]["per_type"][t]["r"] for r in rs])), 4) for t in C.TYPES},
                      "best_epochs": [r["best_epoch"] for r in rs], "params": rs[0]["params"],
                      "tokens_per_second": int(np.mean([r["test_tokens_per_second"] for r in rs]))}
        print(v, summary[v])
    out = {"summary": summary}
    if runs.get("full"):
        best = max(runs["full"], key=lambda r: r["dev_micro_f1"])
        pred = json.load(open(os.path.join(OUT, best["name"] + ".pred.json")))
        out["error_analysis_model"] = best["name"]
        out["error_analysis"] = analyse(pred, te, tr)
        print(json.dumps(out["error_analysis"], ensure_ascii=False, indent=1)[:3500])
    json.dump(out, open(os.path.join(C.RESULTS, "ner_small_summary.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
