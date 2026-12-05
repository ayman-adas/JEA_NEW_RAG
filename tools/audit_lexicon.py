"""Check that every document term in the query lexicon really appears in the documents.

A term the documents never use would only add noise to a search, so this lists the
ones to fix or remove.

    python tools/audit_lexicon.py                 # reads data/texts/*.md
    python tools/audit_lexicon.py --dir some/dir
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalization import normalize_arabic  # noqa: E402
from src.pipeline.stage_01_understand.lexicon import GENERIC_TOPICS, TOPICS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=str(ROOT / "data" / "texts"))
    args = parser.parse_args()

    files = sorted(Path(args.dir).glob("*.md"))
    if not files:
        print(f"No .md files in {args.dir}")
        return 1
    # file names count too: several documents carry their title only in the name
    corpus = normalize_arabic(" ".join(f.stem.replace("_", " ") + "\n" + f.read_text(encoding="utf-8") for f in files))

    missing = []
    seen = set()
    for _triggers, terms in [*TOPICS, *GENERIC_TOPICS]:
        for term in terms:
            if term in seen:
                continue
            seen.add(term)
            hits = corpus.count(normalize_arabic(term))
            if hits == 0:
                missing.append(term)
    print(f"{len(seen)} document terms checked against {len(files)} files; {len(missing)} not found")
    for term in missing:
        print("  NOT FOUND:", term)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
