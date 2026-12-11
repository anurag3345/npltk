"""
npltk - Nepali Language Processing Toolkit
------------------------------------------
Public API entry points:
- create_tokenizer
- Lemmatizer
- POSTagger   (needs the "taggers" extra: pip install "npltk[taggers]")
- NERTagger   (same)

The taggers are imported only when first used, so the rule-based modules
work without PyTorch installed and load in a fraction of the time.
"""
from .tokenizer.factory import create_tokenizer
from .lemmatizer import Lemmatizer

__all__ = ["create_tokenizer", "Lemmatizer", "POSTagger", "NERTagger"]

__version__ = "0.4.0"
__author__ = [
    "Anurag Sharma",
    "Anita Budha Magar",
    "Apeksha Parajuli",
    "Apeksha Katwal",
    "Pukar Karki",
]
__credits__ = [
    "Pukar Karki (Project Supervisor)"
]


def __getattr__(name: str):
    if name in ("POSTagger", "NERTagger"):
        try:
            if name == "POSTagger":
                from .pos import POSTagger as obj
            else:
                from .ner import NERTagger as obj
        except ImportError as exc:
            raise ImportError(
                f"{name} needs PyTorch and pytorch-crf. Install them with:\n"
                '    pip install "npltk[taggers]"'
            ) from exc
        globals()[name] = obj
        return obj
    raise AttributeError(f"module 'npltk' has no attribute {name!r}")
