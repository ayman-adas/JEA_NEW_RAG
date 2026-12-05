"""List the scenarios still marked «يلزم تأكيد النقابة» so the guild can decide on each one.

    python tools/report_unconfirmed.py            # table in the terminal
    python tools/report_unconfirmed.py --json     # machine-readable

When the guild confirms a scenario, add it to ``data/flows/status_overrides.json``:
    {"HLT-12": "published"}
It takes effect on the next request (no code change, no re-index).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant.flows import NEEDS_CONFIRMATION, FlowLibrary  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    lib = FlowLibrary(use_dense=False)
    pending = [f for f in lib.book.flows if f.kind == "dialogue" and f.status == NEEDS_CONFIRMATION]
    rows = [{"code": f.code, "section": f.section, "title": f.title} for f in pending]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(f"{len(rows)} scenario(s) awaiting guild confirmation")
        for r in rows:
            print(f"  {r['code']:<8} {r['section']} — {r['title']}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
