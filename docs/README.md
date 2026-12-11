# NPLTK documentation

NPLTK (Nepali Language Processing Toolkit) is a Python library for Nepali NLP with six modules: normalizer, tokenizer, stop-word remover, lemmatizer, part-of-speech tagger and named-entity tagger. These pages document version 0.4.0.

| Page | For |
|---|---|
| [Getting started](getting-started.md) | Installing, running a complete pipeline, choosing steps for a task, fixing common errors |
| [API reference](api-reference.md) | Every public class, function, option and environment variable |
| [How it works](how-it-works.md) | What each module does inside, rule by rule |
| [Models and data](models-and-data.md) | The model and data files: where they come from, how they were built, their licences |
| [Reproducing the results](reproducing-results.md) | The script and results file behind every table in the paper |
| [Roadmap](roadmap.md) | What is planned next, and the current limits |
| [Releasing](releasing.md) | Publishing a new version and helping people find it (maintainers) |

The [README](../README.md) has a short tour of each module and a summary of the results. Changes between versions are in [CHANGELOG.md](../CHANGELOG.md).

## In one minute

```bash
pip install "npltk[taggers]"
```

```python
from npltk import NERTagger, POSTagger

NERTagger().extract("नेपाल राष्ट्र बैंकले २०८१ असार १५ मा विज्ञप्ति जारी गर्‍यो ।")
# [{'text': 'नेपाल राष्ट्र बैंक', 'label': 'ORG', ...}, {'text': '२०८१ असार १५', 'label': 'DATE', ...}]

POSTagger().tag_text("नेपालको राजधानी काठमाडौं हो ।")
# [('नेपाल', 'NP'), ('को', 'IKM'), ('राजधानी', 'NN'), ('काठमाडौं', 'NP'), ('हो', 'VVYN1'), ('।', 'YF')]
```

The first call to each tagger downloads its model (12–17 MB) once.
