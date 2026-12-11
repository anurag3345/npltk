"""Tokenizers under comparison, behind one interface: name -> fn(text) -> [token text].

NPLTK builds are loaded from source folders so several versions can be compared
in one process: the repo (npltk/src) and the 0.3.3 build installed in the venv.
"""
import importlib.util
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import common as C

REPO_SRC = os.path.join(C.REPO_SRC, "npltk")


def load_subpackage(name, folder, alias):
    path = os.path.join(folder, name)
    spec = importlib.util.spec_from_file_location(alias, os.path.join(path, "__init__.py"),
                                                  submodule_search_locations=[path])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def repo_tokenizer_pkg(alias="npltk_repo_tokenizer"):
    return sys.modules.get(alias) or load_subpackage("tokenizer", REPO_SRC, alias)


def offsets_from_strings(text, toks):
    """Locate token strings in text left to right -> [(start, end)] (tokens not found are skipped)."""
    out, pos = [], 0
    for t in toks:
        i = text.find(t, pos)
        if i < 0:
            continue
        out.append((i, i + len(t)))
        pos = i + len(t)
    return out


def baseline_systems():
    """Other tools. Each returns token strings."""
    systems = {"whitespace": lambda t: t.split()}
    try:
        from indicnlp.tokenize import indic_tokenize
        systems["Indic NLP Library"] = lambda t: indic_tokenize.trivial_tokenize(t, lang="ne")
    except Exception as exc:  # pragma: no cover
        print("Indic NLP Library unavailable:", exc)
    try:
        import spacy
        nlp = spacy.blank("ne")
        systems["spaCy (ne)"] = lambda t: [x.text for x in nlp.make_doc(t) if not x.is_space]
    except Exception as exc:  # pragma: no cover
        print("spaCy unavailable:", exc)
    try:
        from nltk.tokenize import TweetTokenizer, wordpunct_tokenize
        tw = TweetTokenizer()
        systems["NLTK wordpunct"] = wordpunct_tokenize
        systems["NLTK TweetTokenizer"] = tw.tokenize
    except Exception as exc:  # pragma: no cover
        print("NLTK unavailable:", exc)
    return systems


def baseline_sentence_splitters():
    out = {}
    try:
        from indicnlp.tokenize import sentence_tokenize
        out["Indic NLP Library"] = lambda t: [s.strip() for s in sentence_tokenize.sentence_split(t, lang="ne") if s.strip()]
    except Exception:
        pass
    import re
    out["split on । ? !"] = lambda t: [s.strip() for s in re.split(r"(?<=[।?!])\s*", t) if s.strip()]
    return out


def npltk_systems(pkg, label, modes=("rule", "hybrid", "word")):
    out = {}
    for m in modes:
        try:
            tk = pkg.create_tokenizer(mode=m)
        except Exception:
            continue
        out[f"{label} {m}"] = (lambda tk: lambda t: [x.text for x in tk.tokenize(t)])(tk)
    return out


def npltk_objects(pkg, modes=("rule", "hybrid", "word")):
    out = {}
    for m in modes:
        try:
            out[m] = pkg.create_tokenizer(mode=m)
        except Exception:
            pass
    return out
