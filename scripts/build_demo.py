"""Copy the packaged example cases into the demo page (docs/index.html).

The demo page works offline as a single file, so the examples are embedded in
it. Run this after changing anything in src/canitknow/cases/:

    python scripts/build_demo.py

tests/test_demo_page.py fails if the page and the case files drift apart.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "src" / "canitknow" / "cases"
PAGE = ROOT / "docs" / "index.html"
SLOT = re.compile(r'(<script id="cases" type="application/json">)(.*?)(</script>)', re.S)


def embedded() -> dict:
    return json.loads(SLOT.search(PAGE.read_text(encoding="utf-8")).group(2))


def packaged() -> dict:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(CASES.glob("*.json"))}


def main() -> None:
    data = json.dumps(packaged(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = PAGE.read_text(encoding="utf-8")
    PAGE.write_text(SLOT.sub(lambda m: m.group(1) + data + m.group(3), html, count=1), encoding="utf-8")
    print(f"embedded {len(packaged())} examples into {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
