"""Draw the three figures of the revised NPLTK paper.

Usage: python make_figures.py RESULTS_DIR EVEREST_TEST_BIO PIPELINE_JSON OUT_DIR
RESULTS_DIR holds ner_small_*.json / *.pred.json and the mBERT history JSON.
Re-run after more seeds finish: the confusion matrix sums every full_s*.pred.json found.
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import textwrap
from matplotlib import font_manager

res, bio, pipe, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
DEV = "Noto Sans Devanagari"
plt.rcParams.update({"font.family": ["DejaVu Sans", DEV], "font.size": 9,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

# ---------- Figure 2: learning curves ----------
fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=200)
series = []
for f in sorted(glob.glob(os.path.join(res, "ner_small_*_s*.json"))):
    if f.endswith(".pred.json"): continue
    d = json.load(open(f)); series.append((d["name"].replace("ner_small_", ""), d))
for f in glob.glob(os.path.join(res, "bert-base-multilingual-cased*_s*.json")):
    d = json.load(open(f)); series.append(("mBERT_s%d" % d["seed"], d))
label = {"full": "Small model (full)", "no_char": "No character CNN", "no_crf": "No CRF", "mBERT": "mBERT (fine-tuned)"}
colour = {"full": C[0], "no_char": C[1], "no_crf": C[2], "mBERT": C[4]}
style = ["-", "--", ":"]
seen = set()
for name, d in series:
    var, seed = name.rsplit("_s", 1)
    xs = [h["epoch"] for h in d["history"]]; ys = [h["dev_micro_f1"] for h in d["history"]]
    lab = f"{label[var]}, seed {seed}"
    ax.plot(xs, ys, style[(int(seed) - 1) % 3], color=colour[var], lw=2, label=lab)
    be = d.get("best_epoch")
    if be: ax.plot([be], [ys[xs.index(be)]], "o", ms=6, color=colour[var], mec="white", mew=1.5)
ax.set_xlabel("Epoch"); ax.set_ylabel("Dev micro-F1 (entity level)")
ax.set_ylim(0.55, 0.92); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True)); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=1)
ax.set_title("EverestNER dev set, one curve per training run (dot = epoch kept by early stopping)", fontsize=8.5, color=TXT2, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_ner_learning_curves.png")); plt.close(fig)

# ---------- Figure 3: entity-level confusion ----------
def read_bio(path):
    sents, cur = [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            if cur: sents.append(cur); cur = []
            continue
        parts = line.split()
        cur.append(parts[-1])
    if cur: sents.append(cur)
    return sents
def short(t):
    if t == "O": return t
    p, ty = t.split("-", 1)
    m = {"Person": "PER", "Location": "LOC", "Organization": "ORG", "Date": "DATE", "Event": "EVENT"}
    return p + "-" + m.get(ty, ty)
def spans(tags):
    out, start, ty = [], None, None
    for i, t in enumerate(tags + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != ty):
            if start is not None: out.append((start, i, ty))
            start, ty = (i, t[2:]) if t != "O" else (None, None)
    return out
gold = [[short(t) for t in s] for s in read_bio(bio)]
TYPES = ["PER", "LOC", "ORG", "DATE", "EVENT"]
COLS = TYPES + ["Wrong\nboundary", "Missed"]
M = {g: {c: 0 for c in COLS} for g in TYPES}; spurious = {t: 0 for t in TYPES}
preds = sorted(glob.glob(os.path.join(res, "ner_small_full_s*.pred.json")))
for pf in preds:
    P = json.load(open(pf)); assert len(P) == len(gold), (len(P), len(gold))
    for g, p in zip(gold, P):
        gs, ps = spans(g), spans(p)
        pmap = {(a, b): t for a, b, t in ps}
        used = set()
        for a, b, t in gs:
            if (a, b) in pmap: M[t][pmap[(a, b)]] += 1; used.add((a, b))
            elif any(pa < b and a < pb for pa, pb, _ in ps): M[t]["Wrong\nboundary"] += 1
            else: M[t]["Missed"] += 1
        gset = {(a, b) for a, b, _ in gs}
        for a, b, t in ps:
            if (a, b) not in gset and not any(ga < b and a < gb for ga, gb, _ in gs): spurious[t] += 1
import numpy as np
A = np.array([[M[g][c] for c in COLS] for g in TYPES], float)
R = A / A.sum(1, keepdims=True)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=200)
ax.imshow(R, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(len(TYPES)):
    for j in range(len(COLS)):
        v = R[i, j]; n = int(A[i, j])
        if n == 0: continue
        ax.text(j, i, f"{v*100:.0f}%\n({n})", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else TXT)
ax.set_xticks(range(len(COLS)), [c for c in COLS], fontsize=7.5)
ax.set_yticks(range(len(TYPES)), [f"{t} (n={int(A[i].sum())})" for i, t in enumerate(TYPES)], fontsize=7.5)
ax.set_xlabel("Predicted"); ax.set_ylabel("Gold entity type")
ax.set_xticks(np.arange(-.5, len(COLS)), minor=True); ax.set_yticks(np.arange(-.5, len(TYPES)), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
for s in ax.spines.values(): s.set_visible(False)
seeds = ", ".join(os.path.basename(p).split("_s")[-1].split(".")[0] for p in preds)
ax.set_title(f"Small NER model, EverestNER test set, summed over seeds {seeds}. Row %, counts in brackets", fontsize=8, color=TXT2, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_ner_confusion.png")); plt.close(fig)
json.dump({"matrix": M, "spurious": spurious, "seeds": seeds}, open(os.path.join(out, "fig3_counts.json"), "w"), indent=1)

# ---------- Figure 1: pipeline example ----------
d = json.load(open(pipe))
w = d["words"]
stop = set(d["stop"]["removed_words"])
rows = [
    ("Input", d["raw"]),
    ("1  Normalizer", d["norm"] + "     (no change: text already clean NFC)" if d["norm"] == d["raw"] else d["norm"]),
    ("2  Tokenizer, word mode", " | ".join(w)),
    ("3  Stop-word remover", " | ".join(x for x in w if x not in stop) + f"     (removed: {', '.join(sorted(stop))})"),
    ("4  Lemmatizer", "   ".join(f"{a} → {b}" for a, b in zip(w, d["lemmas"]) if a != b) + "     (other words unchanged)"),
    ("5  POS tagger (Nelralec)", "  ".join(f"{a}/{t}" for a, t in zip(w, d["pos"]) if t != "YF")),
    ("6  NER tagger", "   ".join(f"[{e['text']}]{e['label']}" for e in d["ents"])),
]
LH = 0.24  # inches per text line
wrapped = [(k, textwrap.wrap(v, 92) or [""]) for k, v in rows]
heights = [0.32 + LH * len(l) for _, l in wrapped]; GAP = 0.22
H = sum(heights) + GAP * (len(rows) - 1) + 0.1
fig = plt.figure(figsize=(7.4, H), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 7.4); ax.set_ylim(0, H)
y = H - 0.05
for i, ((k, lines), h) in enumerate(zip(wrapped, heights)):
    ax.add_patch(plt.Rectangle((0.1, y - h), 7.2, h, fc="#f3f7fd" if i else "#ffffff", ec="#84b9f3", lw=1))
    ax.text(0.22, y - 0.08, k, fontsize=8, fontweight="bold", color=C[0] if i else TXT, va="top")
    for j, ln in enumerate(lines):
        ax.text(0.22, y - 0.32 - LH * j, ln, fontsize=8.5, color=TXT, va="top", fontfamily=[DEV, "DejaVu Sans"])
    y -= h
    if i < len(rows) - 1:
        ax.annotate("", xy=(3.7, y - GAP + 0.01), xytext=(3.7, y - 0.01), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1))
    y -= GAP
fig.savefig(os.path.join(out, "fig1_pipeline_example.png"), bbox_inches="tight"); plt.close(fig)
print("ok", M, spurious)
