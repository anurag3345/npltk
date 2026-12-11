# Third-party data and model terms

The NPLTK **source code** is released under the MIT licence (see `LICENSE`).
The following bundled files are **not** covered by the MIT licence and keep the
terms of the resources they come from.

## Lemmatizer data: LGPL 2.1

These files in `src/npltk/lemmatizer/data/` are derived from the Nepali
spell-checking dictionary (Hunspell `ne_NP`, release 1.1) compiled by
Madan Puraskar Pustakalaya, which is licensed under the GNU Lesser General
Public License, version 2.1:

- `verb_stems.tsv`
- `verb_rules.tsv`
- `adjectives.txt`
- `dictionary_words.txt`

They remain under LGPL 2.1. You may redistribute and modify them under that
licence; a copy of the LGPL 2.1 is available at
https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html. The code that reads
them is MIT-licensed. We thank Madan Puraskar Pustakalaya for the dictionary.

## Model weights: research and non-commercial use

The model files are not inside the package. They are downloaded from the
project's GitHub release on first use (see `src/npltk/models.py`), and these
terms apply to them wherever they are stored.

- The POS model (`npltk-pos-0.4.0.pt`), and the stop-word, lexeme and
  "not a verb" lists in the package, are derived from tags or statistics of the
  **Nepali National Corpus** (Yadava et al., 2008): the corpus is available for
  non-profit research purposes.
- The NER model (`npltk-ner-small-0.4.0.pt`) is trained on **EverestNER**
  (Niraula & Chapagain, 2022), which is licensed for non-commercial use only.

Models trained on these datasets inherit their restrictions. If you need a
commercial use, retrain the models on data whose licence allows it; the training
scripts are MIT-licensed.

## Other

- `src/npltk/tokenizer/models/nepali_tokenizer.model` (SentencePiece) was trained
  by the NPLTK authors on Nepali news text collected from public websites.
- NPLTK depends on PyTorch (BSD-3-Clause), sentencepiece (Apache-2.0) and
  pytorch-crf (MIT), all compatible with the MIT licence.
