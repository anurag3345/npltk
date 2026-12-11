"""Fine-tune a pre-trained transformer for Nepali NER on EverestNER.

Two input modes:
  token : gold tokens from the -bio files (comparable with published results).
  char  : raw sentences from the -char files; sub-word labels come from character
          spans, so no word tokenizer is needed at inference time. Scored by
          exact character span.

Protocol: 10% of the official training set is held out as a dev set (fixed
split, see common.py). The model is selected on dev micro-F1 with early
stopping; the test set is scored once, with the selected weights.

Usage:
  python finetune_ner.py --model bert-base-multilingual-cased --mode token --seed 1
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

import common as C

TAG2ID = {t: i for i, t in enumerate(C.TAGS)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_token(tok, sents, max_len):
    """Label the first sub-word of each word; other sub-words are ignored (-100)."""
    feats = []
    for sent in sents:
        words = [w for w, _ in sent]
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_len)
        wids = enc.word_ids()
        labels, prev = [], None
        for wid in wids:
            if wid is None or wid == prev:
                labels.append(-100)
            else:
                labels.append(TAG2ID[sent[wid][1]])
            prev = wid
        feats.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                      "labels": labels, "word_ids": wids, "n_words": len(words)})
    return feats


def encode_char(tok, data, max_len):
    """Label every sub-word from the character spans (B on the first sub-word of an entity)."""
    feats = []
    for text, ents in data:
        enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_len)
        offs = enc["offset_mapping"]
        labels = []
        for (s, e) in offs:
            if s == e:
                labels.append(-100)
                continue
            # skip leading whitespace that some tokenizers include in the offset
            while s < e and text[s].isspace():
                s += 1
            lab = "O"
            for (es, ee, ty) in ents:
                if s >= es and s < ee:
                    lab = ("B-" if s == es else "I-") + ty
                    break
            labels.append(TAG2ID[lab])
        feats.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                      "labels": labels, "offsets": offs, "text": text})
    return feats


def batches(feats, bs, pad_id, shuffle, device):
    order = list(range(len(feats)))
    if shuffle:
        # length-bucketed shuffling: similar-length sentences share a batch (less padding, less memory)
        random.shuffle(order)
        chunk = bs * 50
        order = [i for k in range(0, len(order), chunk)
                 for i in sorted(order[k:k + chunk], key=lambda i: len(feats[i]["input_ids"]))]
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
        random.shuffle(groups)
    else:
        order.sort(key=lambda i: len(feats[i]["input_ids"]))
        groups = [order[k:k + bs] for k in range(0, len(order), bs)]
    for idx in groups:
        m = max(len(feats[i]["input_ids"]) for i in idx)
        ids = torch.full((len(idx), m), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx), m), dtype=torch.long)
        lab = torch.full((len(idx), m), -100, dtype=torch.long)
        for r, i in enumerate(idx):
            n = len(feats[i]["input_ids"])
            ids[r, :n] = torch.tensor(feats[i]["input_ids"])
            att[r, :n] = 1
            lab[r, :n] = torch.tensor(feats[i]["labels"])
        yield idx, ids.to(device), att.to(device), lab.to(device)


def char_spans_from_pred(feat, pred_ids):
    """Sub-word predictions -> character spans, trimmed of surrounding whitespace."""
    text = feat["text"]
    toks, offs = [], []
    for (s, e), p, l in zip(feat["offsets"], pred_ids, feat["labels"]):
        if l == -100:
            continue
        while s < e and text[s].isspace():
            s += 1
        toks.append(C.TAGS[p])
        offs.append((s, e))
    return C.tags_to_spans(toks, offs)


@torch.no_grad()
def predict(model, feats, bs, pad_id, device, mode):
    model.eval()
    out = [None] * len(feats)
    for idx, ids, att, _ in batches(feats, bs, pad_id, False, device):
        logits = model(input_ids=ids, attention_mask=att).logits
        pred = logits.argmax(-1).cpu().tolist()
        for r, i in enumerate(idx):
            f = feats[i]
            p = pred[r][:len(f["input_ids"])]
            if mode == "token":
                tags, prev = ["O"] * f["n_words"], None
                for wid, pi in zip(f["word_ids"], p):
                    if wid is not None and wid != prev:
                        tags[wid] = C.TAGS[pi]
                    prev = wid
                out[i] = tags
            else:
                out[i] = char_spans_from_pred(f, p)
    return out


def score(mode, gold, pred):
    return C.seqeval_scores(gold, pred) if mode == "token" else C.span_scores(gold, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["token", "char"], default="token")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training sentences (smoke test)")
    ap.add_argument("--save_model", default="", help="directory to save the selected model")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    # Use a local copy of the model when one has been downloaded to models_local/.
    local = os.path.join(C.ROOT, "models_local", args.model.replace("/", "__"))
    source = local if os.path.isdir(local) else args.model
    tok = AutoTokenizer.from_pretrained(source)
    if args.mode == "token":
        tr, dv, te = C.load_token_splits()
        enc = encode_token
        gold = lambda d: [[t for _, t in s] for s in d]
    else:
        tr, dv, te = C.load_char_splits()
        enc = encode_char
        gold = lambda d: [set(e) for _, e in d]
    if args.limit:
        tr, dv, te = tr[:args.limit], dv[:max(50, args.limit // 5)], te[:max(50, args.limit // 5)]
    ftr, fdv, fte = enc(tok, tr, args.max_len), enc(tok, dv, args.max_len), enc(tok, te, args.max_len)
    gdv, gte = gold(dv), gold(te)

    model = AutoModelForTokenClassification.from_pretrained(
        source, num_labels=len(C.TAGS), id2label=dict(enumerate(C.TAGS)), label2id=TAG2ID).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = (len(ftr) + args.bs - 1) // args.bs * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    name = args.model.replace("/", "__") + f"_{args.mode}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    log = {"model": args.model, "mode": args.mode, "seed": args.seed, "device": device, "params": n_params,
           "train_sents": len(ftr), "dev_sents": len(fdv), "test_sents": len(fte),
           "hparams": {"lr": args.lr, "bs": args.bs, "epochs": args.epochs, "patience": args.patience,
                       "max_len": args.max_len}, "history": []}
    print(f"[{name}] device={device} params={n_params/1e6:.1f}M train={len(ftr)} dev={len(fdv)} test={len(fte)}", flush=True)

    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for _, ids, att, lab in batches(ftr, args.bs, pad_id, True, device):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += loss.item()
            nb += 1
            if device == "mps" and nb % 25 == 0:
                torch.mps.empty_cache()
        d = score(args.mode, gdv, predict(model, fdv, 64, pad_id, device, args.mode))
        log["history"].append({"epoch": ep, "train_loss": tot / nb, "dev_micro_f1": d["micro_f1"],
                               "dev_macro_f1": d["macro_f1"], "elapsed_s": time.time() - t0})
        print(f"[{name}] epoch {ep} loss {tot/nb:.4f} dev micro-F1 {d['micro_f1']:.4f} macro-F1 {d['macro_f1']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if d["micro_f1"] > best:
            best, bad = d["micro_f1"], 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            log["best_epoch"] = ep
        else:
            bad += 1
            if bad >= args.patience:
                break
    log["train_time_s"] = time.time() - t0
    model.load_state_dict(best_state)
    model.to(device)
    pte = predict(model, fte, 64, pad_id, device, args.mode)
    log["dev"] = score(args.mode, gdv, predict(model, fdv, 64, pad_id, device, args.mode))
    log["test"] = score(args.mode, gte, pte)
    print(f"[{name}] TEST micro-F1 {log['test']['micro_f1']:.4f} macro-F1 {log['test']['macro_f1']:.4f} "
          f"(best epoch {log['best_epoch']})", flush=True)

    if not args.limit:
        os.makedirs(os.path.join(C.RESULTS, "ner_transformers"), exist_ok=True)
        with open(os.path.join(C.RESULTS, "ner_transformers", name + ".json"), "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        with open(os.path.join(C.RESULTS, "ner_transformers", name + ".pred.json"), "w", encoding="utf-8") as fh:
            json.dump(pte if args.mode == "token" else [sorted(s) for s in pte], fh, ensure_ascii=False)
    if args.save_model:
        model.save_pretrained(args.save_model)
        tok.save_pretrained(args.save_model)


if __name__ == "__main__":
    main()
