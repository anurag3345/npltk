"""Fine-tune a pre-trained transformer for Nepali POS tagging on the Nepali National Corpus.

Same split, model selection and scoring as train_pos.py (imported from it), so the two
taggers are directly comparable. The first sub-word of each word carries the word's tag.

Usage:
  python finetune_pos.py --data DIR --model xlm-roberta-base --train_limit 100000 --seed 1
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

import train_pos as T


def encode(tok, sents, t2i, max_len):
    feats = []
    for w, t, _ in sents:
        enc = tok(list(w), is_split_into_words=True, truncation=True, max_length=max_len)
        wids, labels, prev = enc.word_ids(), [], None
        for wid in wids:
            labels.append(-100 if wid is None or wid == prev else t2i.get(t[wid], 0))
            prev = wid
        feats.append({"input_ids": enc["input_ids"], "labels": labels, "word_ids": wids, "n": len(w)})
    return feats


def batches(feats, bs, pad, shuffle, device, rng=None):
    order = list(range(len(feats)))
    if shuffle:
        rng.shuffle(order)
        chunk = bs * 100
        order = [i for k in range(0, len(order), chunk) for i in sorted(order[k:k + chunk], key=lambda i: len(feats[i]["input_ids"]))]
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
        rng.shuffle(groups)
    else:
        order.sort(key=lambda i: len(feats[i]["input_ids"]))
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    for idx in groups:
        m = max(len(feats[i]["input_ids"]) for i in idx)
        ids = torch.full((len(idx), m), pad, dtype=torch.long)
        att = torch.zeros((len(idx), m), dtype=torch.long)
        lab = torch.full((len(idx), m), -100, dtype=torch.long)
        for r, i in enumerate(idx):
            n = len(feats[i]["input_ids"])
            ids[r, :n] = torch.tensor(feats[i]["input_ids"])
            att[r, :n] = 1
            lab[r, :n] = torch.tensor(feats[i]["labels"])
        yield idx, ids.to(device), att.to(device), lab.to(device)


@torch.no_grad()
def predict(model, feats, pad, device, fallback, use_amp):
    model.eval()
    out = [None] * len(feats)
    for idx, ids, att, _ in batches(feats, 128, pad, False, device):
        with torch.autocast("cuda", enabled=use_amp):
            pred = model(input_ids=ids, attention_mask=att).logits.argmax(-1).cpu().tolist()
        for r, i in enumerate(idx):
            f = feats[i]
            tags, prev = [fallback] * f["n"], None      # words cut off by truncation get the commonest tag
            for wid, p in zip(f["word_ids"], pred[r]):
                if wid is not None and wid != prev:
                    tags[wid] = p
                prev = wid
            out[i] = tags
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="pos_results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--train_limit", type=int, default=100000)
    ap.add_argument("--dev_sample", type=int, default=10000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_model", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = device == "cuda"

    sp = T.load(args.data, args.limit)
    train, dev, test = sp["train"], sp["dev"], sp["test"]
    random.Random(7).shuffle(train)
    full_train_vocab = {w for ws, _, _ in train for w in ws}
    if args.train_limit:
        train = train[:args.train_limit]
    dev_s = list(dev)
    random.Random(7).shuffle(dev_s)
    dev_s = dev_s[:args.dev_sample]
    train_vocab = {w for ws, _, _ in train for w in ws}
    t2i = {}
    for _, ts, _ in train:
        for t in ts:
            t2i.setdefault(t, len(t2i))
    i2t = {v: k for k, v in t2i.items()}
    counts = np.bincount([t2i[t] for _, ts, _ in train for t in ts])
    fallback = int(counts.argmax())

    # Use a local copy of the model when one has been downloaded to models_local/.
    local = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models_local", args.model.replace("/", "__"))
    source = local if os.path.isdir(local) else args.model
    tok = AutoTokenizer.from_pretrained(source)
    ftr, fdv, fte = encode(tok, train, t2i, args.max_len), encode(tok, dev_s, t2i, args.max_len), encode(tok, test, t2i, args.max_len)
    model = AutoModelForTokenClassification.from_pretrained(source, num_labels=len(t2i), id2label=i2t, label2id=t2i).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = (len(ftr) + args.bs - 1) // args.bs * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    name = "pos_" + args.model.replace("/", "__") + f"_s{args.seed}_n{len(train)}"
    print(f"[{name}] device={device} params={n_params/1e6:.1f}M train={len(train)} dev={len(dev_s)} test={len(test)} tags={len(t2i)}", flush=True)

    log = {"name": name, "model": args.model, "seed": args.seed, "params": n_params, "device": device,
           "train_sentences": len(train), "dev_sentences": len(dev_s), "test_sentences": len(test), "tags": len(t2i),
           "hparams": {"lr": args.lr, "bs": args.bs, "epochs": args.epochs, "max_len": args.max_len}, "history": []}
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for _, ids, att, lab in batches(ftr, args.bs, pad, True, device, rng):
            with torch.autocast("cuda", enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            nb += 1
            if device == "mps" and nb % 25 == 0:
                torch.mps.empty_cache()
        d = T.evaluate(dev_s, None, predict(model, fdv, pad, device, fallback, use_amp), i2t, train_vocab)
        log["history"].append({"epoch": ep, "train_loss": round(tot / nb, 4), "dev_token_accuracy": d["token_accuracy"],
                               "dev_macro_f1": d["macro_f1"], "elapsed_s": round(time.time() - t0)})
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
    pte = predict(model, fte, pad, device, fallback, use_amp)
    log["test_tokens_per_second"] = round(sum(len(w) for w, _, _ in test) / max(time.time() - t1, 1e-9))
    # "unknown" = unseen in the training sentences this model saw; also reported against the full training set
    log["test"] = T.evaluate(test, None, pte, i2t, train_vocab, detail=True)
    log["test_unknown_vs_full_train"] = T.evaluate(test, None, pte, i2t, full_train_vocab)["unknown_word_accuracy"]
    r = log["test"]
    print(f"[{name}] TEST acc {r['token_accuracy']:.4f} macro-F1 {r['macro_f1']:.4f} unknown {r['unknown_word_accuracy']} "
          f"sentence {r['sentence_accuracy']:.4f} by part {r['by_part']} (best epoch {log['best_epoch']})", flush=True)
    os.makedirs(args.out, exist_ok=True)
    if not args.limit:
        with open(os.path.join(args.out, name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if args.save_model:
        model.save_pretrained(args.save_model)
        tok.save_pretrained(args.save_model)


if __name__ == "__main__":
    main()
