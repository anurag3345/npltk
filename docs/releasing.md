# Releasing

Steps for maintainers to publish a new version. The order matters: **the GitHub release with the model files must exist before the package goes to PyPI.** Otherwise `POSTagger()` and `NERTagger()` fail for everyone who installs it, because they download their models from that release.

## 1. Check

```bash
pip install -e ".[taggers]" pytest build twine
python -m npltk.download          # so the tagger tests run instead of being skipped
python -m pytest tests            # all must pass, none skipped
```

## 2. Set the version

The version appears in three places. Change all three:

- `setup.py`: `version="X.Y.Z"`
- `src/npltk/__init__.py`: `__version__ = "X.Y.Z"`
- `src/npltk/models.py`: `MODEL_VERSION = "X.Y.Z"`, which sets the download address and the cache folder

If the models changed, export them and update their entries in `models.py`:

```bash
python experiments/scripts/export_release_models.py release_models/
# copy the printed file names, SHA-256 hashes and sizes into MODELS in src/npltk/models.py
```

If the models did not change, still rename the files to the new version, since `MODEL_VERSION` is part of the download address. The hashes stay the same.

Add the changes to `CHANGELOG.md`.

## 3. Build

```bash
rm -rf dist build
python -m build                   # writes dist/npltk-X.Y.Z-py3-none-any.whl and .tar.gz
twine check dist/*
```

Check that the wheel holds the data files and no model weights:

```bash
python -m zipfile -l dist/npltk-X.Y.Z-py3-none-any.whl | grep -E "lexemes|stopwords|verb_stems|tokenizer.model|\.pt$"
```

## 4. Commit, tag and push

```bash
git add -A
git commit -m "Release X.Y.Z"
git tag vX.Y.Z
git push origin main
git push origin vX.Y.Z
```

## 5. Publish the GitHub release with the model files

The tag from step 4 must be on GitHub first; the release is attached to it.

With the GitHub CLI:

```bash
gh release create vX.Y.Z \
    path/to/npltk-pos-X.Y.Z.pt path/to/npltk-ner-small-X.Y.Z.pt \
    --title "NPLTK X.Y.Z" --notes-file CHANGELOG.md
```

Or on github.com: Releases → Draft a new release → choose tag `vX.Y.Z` → attach the two `.pt` files → Publish.

The file names must match `MODELS` in `models.py` exactly.

Check that the download works from a clean folder:

```bash
NPLTK_HOME=$(mktemp -d) python -m npltk.download
```

## 6. Upload to PyPI

Optionally try TestPyPI first:

```bash
twine upload --repository testpypi dist/*
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "npltk[taggers]==X.Y.Z"
```

Then the real upload:

```bash
twine upload dist/*
```

twine asks for a username and password: use `__token__` and an API token from your PyPI account settings.

A version number can be uploaded to PyPI only once. If something is wrong after the upload, fix it and release X.Y.Z+1.

## 7. Check the published package

In a fresh environment:

```bash
python -m venv /tmp/npltk-check && source /tmp/npltk-check/bin/activate
pip install "npltk[taggers]==X.Y.Z"
python -c "
from npltk import NERTagger
print(NERTagger(device='cpu').extract('नेपाल राष्ट्र बैंकले २०८१ असार १५ मा विज्ञप्ति जारी गर्‍यो ।'))"
```

This should print an ORG entity नेपाल राष्ट्र बैंक and a DATE entity २०८१ असार १५.

## 8. Help people find it

A new package name is hard to find at first. Search engines may also treat "npltk" as a misspelling of "nltk" until enough pages link to it. These steps help:

1. **On GitHub,** open the repository's About settings (the gear next to "About") and set:
   - Description: `NPLTK: Nepali NLP toolkit (normalizer, tokenizer, stop words, lemmatizer, POS tagger, NER)`
   - Website: `https://pypi.org/project/npltk/`
   - Topics: `nepali`, `nepali-nlp`, `nlp`, `natural-language-processing`, `devanagari`, `tokenizer`, `lemmatizer`, `pos-tagging`, `named-entity-recognition`, `python`
2. **Check the PyPI page** at https://pypi.org/project/npltk/. It should show the summary, the keywords, and links to the source, documentation, changelog and issues. These come from `setup.py`.
3. **Link to the PyPI page and the repository** from everywhere the project appears: the paper, the npltk-web demonstration, and your own profiles and posts. Links are how search engines learn that "npltk" is a real name.
4. **Optional: a documentation website** on GitHub Pages, built from `docs/`. Unlike pypi.org and github.com, a site you own can be added to Google Search Console, where you can ask Google to index it.

Expect search engines to take days to weeks to pick up a new release. Until then, searching for `"npltk"` (with quotes) or `npltk nepali` finds it more reliably.
