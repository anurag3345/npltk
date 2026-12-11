"""Word embeddings for the taggers, trained on the project's own corpus.

1. Normalize and tokenize every second line of the 5.6M-line corpus with the toolkit's word
   mode (case markers split off), so the embeddings' vocabulary matches what the taggers see.
2. Train fastText (skip-gram with character n-grams) on it.
3. Save vectors for the commonest words as a compact file the training script can load.

Usage: PYTHONPATH=../npltk/src python build_embeddings.py
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(os.path.dirname(ROOT), "Dataset", "dataset_raw.txt")
TOK = os.path.join(ROOT, "data", "corpus_wordmode.txt")
OUT = os.path.join(ROOT, "data", "fasttext_wordmode_100d.npz")
_tk = _norm = None


def _init():
    global _tk, _norm
    from npltk.normalizer import build_normalizer
    from npltk.tokenizer import create_tokenizer
    _norm, _tk = build_normalizer(), create_tokenizer(mode="word")


def _work(lines):
    return [" ".join(t.text for t in _tk.tokenize(_norm.normalize(l).text)) for l in lines]


def chunks(path, every=2, size=4000):
    buf = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for i, l in enumerate(fh):
            if i % every == 0 and l.strip():
                buf.append(l.rstrip("\n"))
                if len(buf) == size:
                    yield buf
                    buf = []
    if buf:
        yield buf


def main():
    t0 = time.time()
    if not os.path.exists(TOK):
        n = 0
        with mp.Pool(7, initializer=_init) as pool, open(TOK + ".tmp", "w", encoding="utf-8") as out:
            for res in pool.imap(_work, chunks(CORPUS), chunksize=1):
                out.write("\n".join(res) + "\n")
                n += len(res)
        os.replace(TOK + ".tmp", TOK)
        print(f"tokenized {n} lines in {time.time()-t0:.0f}s", flush=True)
    from gensim.models import FastText
    from gensim.models.word2vec import LineSentence
    t1 = time.time()
    model = FastText(vector_size=100, window=5, min_count=5, sg=1, negative=5, min_n=2, max_n=5, bucket=400_000,
                     workers=8, epochs=3, sample=1e-4)
    model.build_vocab(corpus_file=TOK)
    print(f"vocabulary {len(model.wv)} words, {model.corpus_total_words} tokens", flush=True)
    model.train(corpus_file=TOK, total_words=model.corpus_total_words, epochs=model.epochs)
    print(f"fastText trained in {time.time()-t1:.0f}s", flush=True)
    words = model.wv.index_to_key[:200_000]
    vecs = np.stack([model.wv[w] for w in words]).astype(np.float16)
    np.savez_compressed(OUT, words=np.array(words, dtype=object), vectors=vecs)
    model.save(os.path.join(ROOT, "runs", "fasttext_wordmode.model"))
    print("saved", OUT, vecs.shape, f"{os.path.getsize(OUT)/1e6:.0f} MB")
    for w in ["नेपाल", "गरे", "काठमाडौं", "सरकार", "राम्रो"]:
        if w in model.wv:
            print(w, "→", [x for x, _ in model.wv.most_similar(w, topn=6)])


if __name__ == "__main__":
    main()
