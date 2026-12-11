"""Where the POS and NER model files live, and how they are fetched.

The model weights are not part of the pip package, which keeps it small.
The first time a tagger needs its model, the file is downloaded from the
project's GitHub release, checked against its SHA-256 hash, and kept in a
cache folder. Later runs use the cached copy and need no network.

The cache folder is ``~/.cache/npltk/<version>`` unless the environment
variable ``NPLTK_HOME`` names another folder. ``NPLTK_MODEL_URL`` replaces the
download address, for a mirror or a local copy of the release files.

To fetch the models ahead of time, for example before going offline:

    python -m npltk.download            # both models
    python -m npltk.download pos        # one of them

The model files are trained on data with non-commercial terms. See NOTICE.md.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

MODEL_VERSION = "0.4.0"

DEFAULT_URL = f"https://github.com/anurag3345/npltk/releases/download/v{MODEL_VERSION}/"

MODELS: dict[str, dict[str, object]] = {
    "pos": {
        "file": "npltk-pos-0.4.0.pt",
        "sha256": "ade6bcc9ff2f855a63ed38c7c46795fc5d026c9fdbf50f3f7cf5891f93f95633",
        "size": 16615528,
        "about": "POS tagger, BiLSTM-CRF trained on the Nepali National Corpus",
    },
    "ner": {
        "file": "npltk-ner-small-0.4.0.pt",
        "sha256": "f7f2f6c03bb0ef7e1d2a8563c09bb73f7c7ad700876c983497cc45dd139c2309",
        "size": 12202380,
        "about": "NER tagger, small BiLSTM-CRF trained on EverestNER",
    },
}


def cache_dir() -> Path:
    home = os.environ.get("NPLTK_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".cache" / "npltk"
    return base / MODEL_VERSION


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_path(name: str, download: bool = True) -> Path:
    """Path to the cached model file ``name`` ("pos" or "ner").

    Downloads it first if it is missing and ``download`` is true.
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    info = MODELS[name]
    path = cache_dir() / str(info["file"])
    if path.exists():
        return path
    if not download:
        raise FileNotFoundError(
            f"The {name} model is not downloaded. Run:  python -m npltk.download {name}"
        )
    _download(name, path)
    return path


def _download(name: str, dest: Path) -> None:
    info = MODELS[name]
    base = os.environ.get("NPLTK_MODEL_URL", DEFAULT_URL)
    if not base.endswith("/"):
        base += "/"
    url = base + str(info["file"])
    dest.parent.mkdir(parents=True, exist_ok=True)

    print(f"npltk: downloading the {name} model ({url}) to {dest.parent}", file=sys.stderr)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            if url.startswith(("http://", "https://")):
                with urllib.request.urlopen(url, timeout=60) as resp:
                    shutil.copyfileobj(resp, out)
            else:  # a local folder given in NPLTK_MODEL_URL
                with open(url.removeprefix("file://"), "rb") as src:
                    shutil.copyfileobj(src, out)
        digest = _sha256(tmp)
        if digest != info["sha256"]:
            raise OSError(
                f"The downloaded {name} model is damaged or not the expected file "
                f"(SHA-256 {digest}, expected {info['sha256']}). Try again."
            )
        os.replace(tmp, dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError) and "SHA-256" in str(exc):
            raise
        raise OSError(
            f"Could not download the {name} model from {url}: {exc}. "
            "Check your connection, or download the file by hand and pass "
            "model_path=..., or put it in " + str(dest.parent)
        ) from exc


def download(*names: str) -> list[Path]:
    """Download the named models (all of them if none are named)."""
    return [model_path(n) for n in (names or tuple(MODELS))]
