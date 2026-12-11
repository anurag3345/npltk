# Models and data

This page lists every model and data file NPLTK uses, where each comes from, how it was built and the terms it carries.

## Model files

| Model | File | Size | Trained on | Test result |
|---|---|---|---|---|
| POS tagger | `npltk-pos-0.4.0.pt` | 16.6 MB | 200,000 sentences of the Nepali National Corpus (NNC) | 99.13% token accuracy on the NNC test split |
| NER tagger | `npltk-ner-small-0.4.0.pt` | 12.2 MB | EverestNER training split | 0.837 entity micro-F1 on the EverestNER test set |

The files are attached to the GitHub release `v0.4.0` of [anurag3345/npltk](https://github.com/anurag3345/npltk/releases/tag/v0.4.0). They are not inside the pip package, which keeps the package at about 1 MB.

The weights are stored in half precision. Against the full-precision training checkpoints this changes POS accuracy from 99.15% to 99.13% and NER micro-F1 from 0.838 to 0.837. The NER file is the seed-1 run of three; over the three seeds the model averages 0.845 ± 0.006.

The POS score needs care: only about 2% of the NNC was tagged by hand, and the rest was tagged automatically. On the partly hand-tagged core sample, the tagger scores 97.31%.

### How a model file is found

When you create a tagger without `model_path`:

1. NPLTK looks for the file in the cache folder: `~/.cache/npltk/0.4.0/`, or `$NPLTK_HOME/0.4.0/` if `NPLTK_HOME` is set.
2. If the file is missing, it is downloaded from the release address (or from `$NPLTK_MODEL_URL` if set) to a temporary file in that folder.
3. Its SHA-256 hash is checked against the value in `src/npltk/models.py`. If it does not match, the file is deleted and an error is raised.
4. The file is moved into place. Later runs use it without any network.

To fill the cache in advance: `python -m npltk.download`. To use an offline mirror, set `NPLTK_MODEL_URL=file:///path/to/folder/`.

### Using your own model

Any file in the release format, or a training checkpoint written by `experiments/scripts/train_pos.py` or `train_ner_small.py`, can be passed directly:

```python
POSTagger(model_path="my_pos_model.pt")
NERTagger(model_path="my_ner_model.pt")
```

To turn training checkpoints into release files, run `python experiments/scripts/export_release_models.py OUT_DIR`. It prints the hashes and sizes to copy into `models.py`.

## Data files in the package

| File | Size | Built from | How |
|---|---|---|---|
| `tokenizer/models/nepali_tokenizer.model` | 64,000 pieces | The authors' Nepali news corpus | SentencePiece Unigram, trained earlier by the authors; the training script is not in the repository |
| `tokenizer/data/lexemes.txt` | 31,526 words | Word frequencies in the 5.6-million-line news corpus | One-off step, described below |
| `stop_word/nepali_stopwords.txt` | 352 words | NNC tags, training split | `experiments/scripts/build_stopwords.py` |
| `lemmatizer/data/verb_stems.tsv` | 6,081 stems | Nepali Hunspell dictionary | `experiments/scripts/build_lemma_data.py` |
| `lemmatizer/data/verb_rules.tsv` | 1,460 rules | Nepali Hunspell dictionary | `build_lemma_data.py` |
| `lemmatizer/data/adjectives.txt` | 708 words | Nepali Hunspell dictionary, plus a few possessives | `build_lemma_data.py` |
| `lemmatizer/data/not_verbs.txt` | 3,231 words | NNC tag statistics | `build_lemma_data.py` |
| `lemmatizer/data/dictionary_words.txt` | 30,176 words | Nepali Hunspell dictionary | One-off step: every dictionary entry |
| `lemmatizer/data/adjective_exceptions.txt` | 238 words | NNC tag statistics | One-off step, described below |
| `lemmatizer/data/lemma_dict.json` | about 100 forms | Written by hand | |

The three one-off steps were not saved as scripts. Turning them into scripts is an open task; their procedures are below so they can be rebuilt.

### How the data files were built

**Lexeme list.**

1. Count every whitespace-separated word in the news corpus, with surrounding punctuation stripped. Keep words seen three or more times.
2. For each word seen five or more times, check which of seven case forms also occur at least three times: the word followed by को, का, की, ले, लाई, मा or बाट.
3. Keep the word if at least two of the seven occur. Two-character words need five, or three if they end in ए or े. One-character words are never kept.
4. If the word itself looks like a stem plus a marker, also require its own case forms to add up to at least 2% of its frequency. This removes inflected forms such as पार्टीका that pass step 3 only through rare typing errors.

**Verb data.** The source is the Nepali Hunspell dictionary, which lists stems with numbered rule classes and, for each class, the endings it takes.

1. A class is a verb class if one of its rules adds नु. There are five.
2. Every dictionary entry with a verb class becomes a stem. Its lemma is the form the नु rule produces.
3. Rules that lead on to another verb class create derived stems. A derivation in ि or इ is a passive and takes the base verb's lemma. One in ाइ is the passive of a causative and takes the causative's lemma. Others keep their own.
4. Passive stems that the dictionary lists as entries of their own are mapped to their base verb in the same way (631 of them).
5. Each stem is stored with the corpus frequency of its infinitive, which decides between rival analyses.

**"Not a verb" list.** For every word that occurs five or more times in the NNC: if fewer than half of its occurrences have a verb tag, and the verb analyser would give it a verb lemma, it goes on the list. This stops words such as भन्दा, लागि and दिन being lemmatized as verbs.

**Adjective exceptions.** Words ending in ा or ी whose ो form is a listed adjective, but which are tagged as nouns in most of their NNC occurrences.

**Stop-word list.** From the NNC training split, a word is kept if it occurs at least 300 times and either at least 70% of its occurrences have a function-word tag (postposition, particle, conjunction, pronoun, determiner, or a demonstrative, interrogative or relative adverb), or it is mostly a verb and its lemma is हुनु or रहनु, or गर्नु with at least 3,000 occurrences.

## Licences

The source code is MIT-licensed (`LICENSE`). Some files keep the terms of the data they come from; the full text is in `NOTICE.md`.

| What | Terms | Why |
|---|---|---|
| Code, tests, scripts | MIT | Written by the NPLTK authors |
| `verb_stems.tsv`, `verb_rules.tsv`, `adjectives.txt`, `dictionary_words.txt` | LGPL 2.1 | Derived from the Nepali Hunspell dictionary of Madan Puraskar Pustakalaya |
| POS model, stop-word list, lexeme list, "not a verb" list | Non-profit research | Derived from the Nepali National Corpus |
| NER model | Non-commercial use only | Trained on EverestNER |
| SentencePiece model | MIT | Trained by the authors on public news text |

For commercial use, retrain the taggers on data whose licence allows it. The training scripts are MIT-licensed.

## Datasets used for evaluation

None of these is distributed with NPLTK. [Reproducing the results](reproducing-results.md) says where to get each one.

| Dataset | Used for | Terms |
|---|---|---|
| EverestNER (Niraula & Chapagain, 2022) | NER training and testing; tokenizer and normalizer effect on NER | Non-commercial |
| DanfeNER (Niraula & Chapagain, 2023) | Tokenizer effect on NER in tweets | Non-commercial |
| Nepali National Corpus, tagged (Yadava et al., 2008) | POS training and testing; word segmentation standard; stop-word and lemmatizer data | Non-profit research |
| UD Nepali-BK | Gold lemmas for the lemmatizer | See the treebank |
| Nepali Wikipedia, tweets, sentiment, YouTube comments, news classification | Normalizer and tokenizer checks across text types; classification effect | See each source |

Details of each dataset, with sources, are in `experiments/results/dataset_facts.md`.
