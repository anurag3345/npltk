# NPLTK efficiency on CPU

first 1000 EverestNER test sentences, one at a time; macOS-27.2.1-arm64-arm-64bit-Mach-O, Python 3.13.13. Speed is the median of 3 timed passes after 1 warm-up pass. Peak memory is the whole process (Python and libraries included); RSS before is the process after `import npltk` and before the component was built. `import npltk` loads PyTorch for every component, because the package's `__init__` imports the POS and NER taggers.

| Component | Size on disk | Parameters | Load (s) | Sentences/s | Tokens/s | RSS before (MB) | Peak RSS (MB) |
|---|---|---|---|---|---|---|---|
| normalizer | 0.03 MB | – | 0.004 | 44,583.3 | 916,320 | 205.0 | 215.4 |
| tokenizer_word | 0.69 MB | – | 0.005 | 38,195.7 | 785,035 | 202.7 | 219.0 |
| lemmatizer | 1.73 MB | – | 0.018 | 55,894.2 | 1,148,794 | 202.5 | 230.7 |
| stopwords | 0.01 MB | – | 0.0 | 502,311.9 | 10,324,016 | 212.7 | 223.1 |
| pos_small | 31.31 MB | 7.24M | 0.204 | 811.1 | 16,670 | 206.2 | 311.6 |
| ner_small | 23.80 MB | 5.77M | 0.124 | 295.8 | 6,080 | 204.9 | 323.4 |
