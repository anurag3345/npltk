"""Add iNLTK's Nepali tokenizer to the tokenizer benchmarks (NNC segmentation + POS from raw text,
NER from raw text on EverestNER and DanfeNER). Results go to OUT, not to experiments/results.
iNLTK's tokenize() for Nepali is IndicTokenizer: SentencePiece EncodeAsPieces with its tokenizer.model."""
import json, os, sys, time
SCRIPTS, MODEL, OUT = sys.argv[1:4]
which = sys.argv[4:] or ["nnc", "everest", "danfe"]
sys.path.insert(0, SCRIPTS)
import sentencepiece as spm
import sklearn_crfsuite
import common as C
import tok_systems as Y
sp = spm.SentencePieceProcessor(); sp.Load(MODEL)
def inltk_strings(t):
    return [p.replace("▁", "") for p in sp.EncodeAsPieces(t) if p.replace("▁", "")]
inltk = lambda t: Y.offsets_from_strings(t, inltk_strings(t))
word = Y.npltk_objects(Y.repo_tokenizer_pkg())["word"]
npltk_word = lambda t: [(x.start, x.end) for x in word.tokenize(t)]
SYS = {"iNLTK (SentencePiece, ne)": inltk, "NPLTK new word (check)": npltk_word}
res = {"note": "iNLTK 0.9 Nepali tokenizer = SentencePiece EncodeAsPieces with iNLTK's tokenizer.model (15,000 pieces); word-boundary marker removed"}

if "nnc" in which:
    import nnc_common as N, bench_tokenizer_nnc as M
    test = {p: N.sample(p, M.PER_PART, seed=17) for p in N.PARTS}
    pooled = [N.written_form(w, t) for p in N.PARTS for w, t in test[p]]
    res["nnc_segmentation"] = {n: M.seg_scores(pooled, f) for n, f in SYS.items()}
    print("SEG", json.dumps(res["nnc_segmentation"], ensure_ascii=False), flush=True)
    held = {tuple(w) for s in test.values() for w, _ in s}
    train = [(w, t) for p in N.PARTS for w, t in N.sample(p, 9000, seed=99) if tuple(w) not in held][:24000]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.05, max_iterations=60, all_possible_transitions=False)
    crf.fit([[M.pos_feats(w, i) for i in range(len(w))] for w, _ in train], [t for _, t in train])
    pos_test = [(w, t) for s in test.values() for w, t in s[:1000]]
    res["nnc_pos"] = {}
    for name, tok in SYS.items():
        tp = ng = npred = 0
        for w, t in pos_test:
            text, gold = N.written_form(w, t)
            offs = tok(text); words = [text[s:e] for s, e in offs]
            tags = crf.predict_single([M.pos_feats(words, i) for i in range(len(words))]) if words else []
            g, p = set(zip(gold, t)), set(zip(offs, tags))
            tp += len(g & p); ng += len(g); npred += len(p)
        pr, rc = tp / max(npred, 1), tp / max(ng, 1)
        res["nnc_pos"][name] = {"precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / (pr + rc) if pr + rc else 0, 4)}
    print("POS", json.dumps(res["nnc_pos"], ensure_ascii=False), flush=True)
    json.dump(res, open(os.path.join(OUT, "inltk_benchmark.json"), "w"), indent=1, ensure_ascii=False)

import bench_tokenizer_ner as B
for ds in [d for d in ("everest", "danfe") if d in which]:
    train, test = B.load_danfe() if ds == "danfe" else (lambda a: (a[0], a[2]))(C.load_char_splits())
    G = [set(e) for _, e in test]; preds = {}; res[f"ner_{ds}"] = {}
    for name, tok in SYS.items():
        tr_offs = [tok(t) for t, _ in train]
        X = [[B.crf_feats([t[s:e] for s, e in offs], i) for i in range(len(offs))] for (t, _), offs in zip(train, tr_offs)]
        Yl = [B.label_tokens(offs, ents) for (_, ents), offs in zip(train, tr_offs)]
        crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.05, c2=0.05, max_iterations=150, all_possible_transitions=True)
        crf.fit(X, Yl)
        P = []
        for text, _ in test:
            offs = tok(text); words = [text[s:e] for s, e in offs]
            tags = list(crf.predict_single([B.crf_feats(words, i) for i in range(len(words))])) if words else []
            P.append(C.tags_to_spans(tags, offs))
        sc = C.span_scores(G, P); preds[name] = P
        res[f"ner_{ds}"][name] = {"precision": round(sc["micro_p"], 4), "recall": round(sc["micro_r"], 4), "micro_f1": round(sc["micro_f1"], 4),
                                  "macro_f1": round(sc["macro_f1"], 4), "entity_boundary_ceiling": round(B.boundary_ceiling(test, tok), 4),
                                  "tokens_per_sentence": round(sum(map(len, tr_offs)) / len(train), 2)}
        print(ds, name, res[f"ner_{ds}"][name], flush=True)
    a, b = "iNLTK (SentencePiece, ne)", "NPLTK new word (check)"
    lo, hi = B.paired_bootstrap_f1(G, preds[a], preds[b])
    res[f"ner_{ds}"]["npltk_word_minus_inltk_ci95"] = [lo, hi]
    print(ds, "CI", lo, hi, flush=True)
    json.dump(res, open(os.path.join(OUT, "inltk_benchmark.json"), "w"), indent=1, ensure_ascii=False)
