# Reproducing the results

Every number in the NPLTK paper comes from a script in `experiments/scripts/` and a results file in `experiments/results/`. This page says which script produces which table, and how to set up the data to run them.

The results files are in the repository, so you can check a number without re-running anything. Re-running everything takes several hours on a laptop. The two training runs (POS, and NER with three seeds) are the slow part.

## Setup

Use Python 3.10 or later. From the repository root:

```bash
cd experiments
python -m venv .venv
.venv/bin/pip install -e "..[taggers]"
.venv/bin/pip install transformers seqeval sklearn-crfsuite scikit-learn pandas pyarrow \
    indic-nlp-library spacy nltk snowballstemmer matplotlib pytest
```

The scripts find the package in `../src` on their own. Some take `PYTHONPATH=../src`, as their usage line says.

### Data

The datasets are not in the repository because their licences do not allow redistribution. Put them under `experiments/data/`, which git ignores:

| Dataset | Folder | Where to get it |
|---|---|---|
| EverestNER | `data/everest-ner/` | `git clone https://github.com/nowalab/everest-ner` |
| DanfeNER | `data/ext/danfe_ner/` | github.com/nowalab/DanfeNER |
| Nepali National Corpus, tagged | `data/ext/pos_naamii/` | The four `.gz` files in `output_dir/` of github.com/naamiinepal/POS-Tagger |
| UD Nepali-BK | `data/ext/ud_nepali_bk/` | `ne_bk-ud-test.conllu` from github.com/UniversalDependencies/UD_Nepali-BK |
| Nepali Hunspell dictionary and affix file | `data/ext/nepali_lemmatizer_dpakpdl/` | github.com/dpakpdl/NepaliLemmatizer |
| nepali-stemmer (for comparison) | `data/ext/nepali_stemmer_oya163/` | github.com/oya163/nepali-stemmer |
| Nepali Wikipedia | `data/ext/wikipedia_ne/` | Hugging Face `wikimedia/wikipedia`, configuration `20231101.ne` |
| Nepali tweets | `data/ext/nepali_tweets/` | Hugging Face `raygx/NepaliTweets` |
| Social-media sentiment | `data/ext/nepali_sentiment/` | Hugging Face `Shushant/NepaliSentiment` |
| YouTube comments (NepSA) | `data/ext/nepsa_youtube/` | github.com/oya163/nepali-sentiment-analysis |
| News classification | `data/ext/news_classification/` | Hugging Face `mteb/NepaliNewsClassification` |

The 5.6-million-line news corpus used for the lexeme list and the normalizer audit was collected by the authors and is not public. The scripts that need it take its path as an argument.

How the data is read:

- **EverestNER and DanfeNER** come as tokens with labels and as raw sentences with character spans. Both are used: the tokens for training and scoring, the raw text for the tokenizer and normalizer experiments.
- **National Corpus:** each row is a list of words and a list of tags. Rows whose lists differ in length, or that contain an empty word, are skipped. The train/dev/test split (90/5/5 within each part of the corpus) is set by a hash of each sentence's words (`pos_common.py`), so it is the same on every machine and no sentence can be in both train and test.
- **Classification sets:** duplicate texts are removed, and classes with fewer than 100 texts are dropped.

## Tables and the scripts behind them

Run the commands from `experiments/`.

| Paper | Script | Results file |
|---|---|---|
| Table 1, datasets | (facts with sources) | `results/dataset_facts.md` |
| Table 2, hyperparameters | `train_pos.py`, `train_ner_small.py`, `finetune_ner.py` (their defaults) | |
| Table 3, normalizer under encoding noise | `eval_normalizer.py` | `results/normalizer_downstream.json` |
| Normalizer audit (letters lost, stability) | `audit_normalizer.py CORPUS N OUT`, `eval_normalizer_multi.py` | `results/normalizer_audit_*.json`, `results/normalizer_multi_dataset.json` |
| Table 4, tokenizers | `bench_tokenizer_nnc.py`, `bench_tokenizer_ner.py`, `bench_tokenizer_ner.py --dataset danfe`, `bench_inltk.py` | `results/tokenizer_nnc.json`, `results/tokenizer_ner_benchmark*.json`, `results/inltk_benchmark.json` |
| Tokenizer behaviour cases, sub-word boundaries, classification | `bench_tokenizer_suite.py`, `bench_tokenizer_multi.py`, `bench_tokenizer_cls.py` | `results/tokenizer_suite.json`, `results/tokenizer_multi_dataset.json`, `results/tokenizer_classification.json` |
| Table 5, lemmatizer | `bench_lemmatizer.py`, `eval_lemmatizer_extra.py` | `results/lemmatizer_benchmark.json`, `results/lemmatizer_extra.json` |
| Table 6, stop words | `eval_stopwords.py` | `results/stopwords_eval.json` |
| Table 7, POS | `train_pos.py`, then `evaluate_pos.py` | `results/pos/` |
| Table 8, NER | `train_ner_small.py` (3 seeds), `finetune_ner.py` then `evaluate_ner.py` | `results/ner_small/`, `results/ner_small_summary.json`, `results/ner_transformers/` |
| Table 9, NER ablation | `train_ner_small.py --variant no_char` and `--variant no_crf` (3 seeds each) | `results/ner_small/`, `results/ner_small_summary.json` |
| Table 10, NER per type | `train_ner_small.py --analyse` | `results/ner_small_summary.json` |
| Table 11, efficiency | `measure_efficiency.py`, `measure_efficiency_mbert.py` | `results/efficiency.json`, `results/efficiency_mbert.json` |
| Table 12 | Collects the tables above | |
| Figures 1–3 | `make_figures.py` | |

### Commands

Build the data files the package ships (only needed if you change how they are made):

```bash
python scripts/build_lemma_data.py
PYTHONPATH=../src python scripts/build_stopwords.py
```

Normalizer:

```bash
PYTHONPATH=../src python scripts/audit_normalizer.py /path/to/news_corpus.txt 200000 results/normalizer_audit_new.json
python scripts/eval_normalizer_multi.py
python scripts/eval_normalizer.py
```

Tokenizer:

```bash
python scripts/bench_tokenizer_suite.py
python scripts/bench_tokenizer_multi.py
python scripts/bench_tokenizer_nnc.py
python scripts/bench_tokenizer_ner.py
python scripts/bench_tokenizer_ner.py --dataset danfe
python scripts/bench_tokenizer_cls.py
```

`bench_inltk.py` needs iNLTK, which only installs on Python 3.8, so it runs in a separate environment.

Lemmatizer and stop words:

```bash
python scripts/bench_lemmatizer.py
PYTHONPATH=../src python scripts/eval_lemmatizer_extra.py
PYTHONPATH=../src:scripts python scripts/eval_stopwords.py
```

POS tagger (about 30 minutes per run on an Apple-silicon laptop GPU):

```bash
python scripts/train_pos.py --data data/ext/pos_naamii --out results/pos --size small --train_limit 200000 --seed 1
python scripts/evaluate_pos.py data/ext/pos_naamii results/pos
```

NER small model (about 50 minutes per run on a laptop CPU):

```bash
for v in full no_char no_crf; do
  for s in 1 2 3; do
    python scripts/train_ner_small.py --variant $v --seed $s --save_model
  done
done
python scripts/train_ner_small.py --analyse
```

Transformer NER reference (needs a GPU in practice):

```bash
python scripts/finetune_ner.py --model bert-base-multilingual-cased --mode token --seed 1
python scripts/evaluate_ner.py          # scores the runs in results/ner_transformers/
```

Efficiency:

```bash
python scripts/measure_efficiency.py
python scripts/measure_efficiency_mbert.py
```

`measure_efficiency.py` uses the release model files in `experiments/release_models/`. Put the two `.pt` files from the GitHub release there first.

## What to expect

The scripts fix their random seeds, so CPU runs repeat closely. Training on a GPU is not bit-for-bit repeatable; a full re-run on 7 December 2026 reproduced the paper's numbers to within ±0.004 F1. Speeds depend on the machine.

Some results need care when you read them:

- The tokenizer's behaviour cases and the sentence-splitter cases were written by the authors while fixing the tokenizer, so they are a specification, not an independent ranking.
- EverestNER's own tokens are inconsistent in places, so agreement with them is not the same as accuracy. The NNC is the better segmentation standard.
- The normalizer's noise test uses synthetic noise.
- The UD gold lemma set has 646 words and was consulted during development.
- Most of the NNC was tagged automatically, so POS scores on it largely measure agreement with that tagger.
- The mBERT NER result is a single run, and its fine-tuned weights were not kept.

## Human checks

Three spreadsheets for human checks were prepared but are not in the repository, because they quote corpus text: 300 normalizer changes, 300 tokenizer disagreements and 400 lemmatizer outputs. `eval_lemmatizer_extra.py` writes the lemmatizer sheet into `results/`; the other two were drawn by one-off steps that were not saved as scripts.
