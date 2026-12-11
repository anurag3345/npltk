# Roadmap

What is planned for NPLTK after 0.4.0, and the limits of the current version. This list matches the "Future Enhancements" section of the NPLTK paper. Contributions to any item are welcome; see `CONTRIBUTING.md`.

## Planned

### Evaluation

- **Human evaluation.** Annotation sheets are ready for the normalizer (300 changes), the tokenizer (300 disagreements with other tools) and the lemmatizer (400 words from news). Each will be annotated by two people, and the agreement between them reported.
- **More transformer baselines.** XLM-R, MuRIL and IndicBERT for NER and POS tagging. Also three seeds for the POS tagger and for mBERT, which are single runs so far.

### Models

- **A transformer NER model in the package**, as an optional, more accurate alternative to the small model. A fine-tuned multilingual BERT reached 0.873 entity micro-F1 on EverestNER in our experiments, against 0.845 for the small model, but it is 58 times larger and is not distributed yet.
- **A CRF option for NER.** The CRF baseline reached 0.810 micro-F1 and is much smaller and faster than the neural model, which suits low-resource machines.
- **End-to-end retraining** of both taggers on normalized, word-mode text. The NER model was trained on EverestNER's own tokens, which differ in places from what the word-mode tokenizer produces.
- **Informal text.** Evaluation and training data for social-media, code-mixed Nepali-English and romanized Nepali. The taggers have seen only formal written Nepali so far.

### Toolkit

- **Taggers without PyTorch.** A NumPy implementation of the two taggers' networks, so that every module runs with only NumPy and SentencePiece installed.
- **Contextual lemmatization**, using POS tags to choose between the readings of ambiguous words such as भने.
- **A single pipeline call** that runs all six modules on raw text and returns one result.
- **A hosted web demonstration.** [npltk-web](https://github.com/anurag3345/npltk-web) runs only on your own machine today.
- **Rebuild scripts** for the three data files made by one-off steps (`lexemes.txt`, `dictionary_words.txt`, `adjective_exceptions.txt`), so that every bundled file can be rebuilt with one command. Their procedures are in [Models and data](models-and-data.md#how-the-data-files-were-built).

## Current limits

- **Text domain.** The taggers were trained on formal written Nepali: news and the Nepali National Corpus.
- **POS labels.** About 98% of the Nepali National Corpus was tagged automatically, so the POS accuracy outside its hand-tagged core sample measures agreement with that tagger.
- **Context-free lemmatization.** A word with two readings always gets the same lemma.
- **Word splitting.** The marker splitter can wrongly split rare verb forms and misspellings that end in को, ले, मा or का. Its lexeme list comes from news, so words rare in news are unknown to it.
- **Licences.** The model weights are for research and non-commercial use only, because of the data they were trained on. See [Models and data](models-and-data.md#licences).
