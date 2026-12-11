"""Download the POS and NER models ahead of time.

    python -m npltk.download            # both
    python -m npltk.download pos ner    # by name
"""

import sys

from .models import MODELS, cache_dir, download


def main(argv: list[str] | None = None) -> int:
    names = argv if argv is not None else sys.argv[1:]
    if names in (["all"], []):
        names = list(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        print(f"Unknown model(s): {', '.join(unknown)}. Choose from: {', '.join(MODELS)}")
        return 2
    for path in download(*names):
        print(f"ready: {path}")
    print(f"Models are kept in {cache_dir()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
