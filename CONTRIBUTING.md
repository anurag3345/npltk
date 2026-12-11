# Contributing to NPLTK

NPLTK is open source under the MIT licence, and contributions from anyone are
welcome: bug reports, Nepali test cases, data fixes, documentation, new modules
or better models.

## Ways to help

- **Report a problem.** Open an issue with the input text, what NPLTK returned
  and what you expected. Nepali examples that fail are the most useful thing you
  can send.
- **Add test cases.** Tokenizer behaviour cases live in `tests/tokenizer_cases.py`;
  lemmatizer cases in `tests/test_lemmatizer.py`. A new case that fails today is
  a good first pull request.
- **Improve a module.** Normalizer, tokenizer, stop words, lemmatizer, POS and NER
  each live in their own folder under `src/npltk/`.
- **Improve the documentation**, including Nepali-language documentation.

## Development setup

```bash
git clone <repository URL>
cd npltk
python -m venv .venv && source .venv/bin/activate   # Python 3.10 or later
pip install -e . pytest
pytest -q                                           # all tests must pass
```

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep each pull request to one change, with a short description of why.
3. Add or update tests for any change in behaviour, and run `pytest -q`.
4. If a change affects accuracy, run the matching script in `experiments/scripts/`
   and put the before and after numbers in the pull request. Please do not claim
   an improvement without a measurement on a public dataset.
5. By submitting a pull request you agree that your contribution is licensed
   under the MIT licence.

## Data and licences

Do not add data you do not have the right to redistribute. State the source and
licence of any new data file in `NOTICE.md`. Files derived from LGPL or
non-commercial resources must say so there (see the existing entries).

## Conduct

Be respectful and constructive. Reviews are about the code, not the person.
