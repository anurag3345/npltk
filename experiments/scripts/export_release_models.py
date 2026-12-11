"""Write the POS and NER checkpoints in the compact release format.

Compact format ("npltk-tagger-1"): vocabularies as lists, weights in half
precision. It loads with torch.load(weights_only=True).

Usage:
    python export_release_models.py OUT_DIR
Writes OUT_DIR/npltk-pos-0.4.0.pt and OUT_DIR/npltk-ner-small-0.4.0.pt and
prints their SHA-256 hashes and sizes for npltk/src/npltk/models.py.
"""
import hashlib
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SOURCES = {
    "npltk-pos-0.4.0.pt": ("pos", os.path.join(ROOT, "experiments/results/pos/pos_bilstmcrf_small_s1_n200000.pth")),
    "npltk-ner-small-0.4.0.pt": ("ner", os.path.join(ROOT, "experiments/results/ner_small/ner_small_full_s1.pth")),
}
NER_CONFIG = {
    "word_emb_dim": 128, "char_emb_dim": 48, "char_cnn_out": 64, "char_kernel_sizes": [2, 3, 4, 5],
    "lstm_hidden_dim": 256, "lstm_layers": 2, "max_word_len": 24,
}


def as_list(mapping):
    out = [None] * len(mapping)
    for k, i in mapping.items():
        out[i] = k
    assert None not in out, "vocabulary ids are not 0..n-1"
    return out


def export(task, src, dest):
    c = torch.load(src, map_location="cpu", weights_only=False)
    if task == "pos":
        tags = as_list(c["tag2idx"])
        config = dict(c.get("config", {}))
        config.setdefault("max_word_len", 24)
        assert not c.get("pre2idx"), "models with pre-trained vectors are not supported here"
    else:
        assert c.get("variant") == "full"
        tags, config = list(c["tags"]), dict(NER_CONFIG)
    config.pop("dropout", None)
    state = {k: (v.half() if v.is_floating_point() else v).contiguous() for k, v in c["model_state_dict"].items()}
    torch.save({
        "format": "npltk-tagger-1",
        "task": task,
        "npltk_version": "0.4.0",
        "words": as_list(c["word2idx"]),
        "chars": as_list(c["char2idx"]),
        "tags": tags,
        "config": config,
        "state_dict": state,
    }, dest)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, (task, src) in SOURCES.items():
        dest = os.path.join(out, name)
        export(task, src, dest)
        digest = hashlib.sha256(open(dest, "rb").read()).hexdigest()
        print(f"{name}  {os.path.getsize(dest)} bytes  sha256 {digest}")


if __name__ == "__main__":
    main()
