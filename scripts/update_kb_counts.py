#!/usr/bin/env python3
"""Write (or with --check, verify) the knowledge base's model and provider counts
that every README states in one bold span, e.g. **244 model profiles from 23 providers**.

Only the two numbers in that span change: the wording and word order of each
translation stay as they are. The larger number is the model count, since every
provider has at least one model.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
READMES = [ROOT / "README.md", *sorted(ROOT.glob("docs/i18n/*/README.md"))]
COMMAND = "uv run python scripts/update_kb_counts.py"

SPAN = re.compile(r"\*\*([^*]+?)\*\*")
NUM = re.compile(r"(?<![\w.])\d+(?![\w.])")


def counts() -> tuple[int, int]:
    """(models, providers) in the bundled knowledge base."""
    from ekte.knowledge.loader import _load_packaged

    packaged = _load_packaged()
    return sum(len(profile.models) for profile, _ in packaged.values()), len(packaged)


def find(text: str, path: Path) -> re.Match[str]:
    """The one bold span that holds exactly two numbers."""
    spans = [m for m in SPAN.finditer(text) if len(NUM.findall(m.group(1))) == 2]
    if len(spans) != 1:
        raise ValueError(
            f"{path.relative_to(ROOT)}: expected one bold span with the model and provider counts, found {len(spans)}"
        )
    return spans[0]


def stated(text: str, path: Path) -> tuple[int, int]:
    """(models, providers) as the README states them."""
    a, b = (int(n) for n in NUM.findall(find(text, path).group(1)))
    return max(a, b), min(a, b)


def render(text: str, path: Path, models: int, providers: int) -> str:
    """``text`` with only the two numbers of the counts span replaced."""
    span = find(text, path)
    larger = max(int(n) for n in NUM.findall(span.group(1)))
    inner = NUM.sub(lambda n: str(models if int(n.group()) == larger else providers), span.group(1), count=2)
    return text[: span.start(1)] + inner + text[span.end(1) :]


def stale_message(path: Path, says: tuple[int, int], has: tuple[int, int]) -> str:
    return (
        f"{path.relative_to(ROOT)} says {says[0]} models / {says[1]} providers, "
        f"the knowledge base has {has[0]} / {has[1]}: run {COMMAND}"
    )


def main(argv: list[str]) -> int:
    models, providers = counts()
    status = 0
    for path in READMES:
        text = path.read_text("utf-8")
        try:
            says = stated(text, path)
        except ValueError as exc:
            print(exc)
            status = 1
            continue
        if says == (models, providers):
            continue
        if "--check" in argv:
            print(stale_message(path, says, (models, providers)))
            status = 1
        else:
            path.write_text(render(text, path, models, providers), encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
