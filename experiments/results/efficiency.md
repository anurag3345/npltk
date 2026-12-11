# NPLTK efficiency on CPU

first 1000 EverestNER test sentences, one at a time; macOS-27.2.1-arm64-arm-64bit-Mach-O, Python 3.13.13. Speed is the median of 3 timed passes after 1 warm-up pass. Peak memory is the whole process (Python and libraries included); RSS before is the process after `import npltk` and before the component was built. PyTorch is loaded only by the two taggers. The taggers use the released model files.

| Component | Size on disk | Parameters | Load (s) | Sentences/s | Tokens/s | RSS before (MB) | Peak RSS (MB) |
|---|---|---|---|---|---|---|---|
| normalizer | 0.03 MB | – | 0.003 | 45,875.5 | 942,879 | 23.5 | 25.0 |
| tokenizer_word | 0.69 MB | – | 0.004 | 39,404.6 | 809,883 | 23.3 | 29.9 |
| lemmatizer | 1.73 MB | – | 0.014 | 53,236.7 | 1,094,173 | 23.3 | 40.8 |
| stopwords | 0.01 MB | – | 0.0 | 409,160.5 | 8,409,475 | 30.8 | 32.3 |
| pos_small | 16.62 MB | 7.24M | 0.148 | 833.6 | 17,132 | 204.1 | 320.4 |
| ner_small | 12.20 MB | 5.77M | 0.064 | 300.6 | 6,178 | 206.3 | 304.1 |
