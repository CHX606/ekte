"""The Monitors page's API key storage choice (issue 335): on a phone its two
options are stacked full-width rows, flush with the cards around them; on a
desktop they stay a compact segmented control, as wide as their labels.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.a11y.harness import DESKTOP, PAGES, assert_no_issues

PHONE = {"width": 390, "height": 800}

BOXES_JS = """() => {
  const fs = document.getElementById('keystore');
  const r = (e) => e.getBoundingClientRect();
  return { fs: [r(fs).left, r(fs).right],
           opts: [...fs.querySelectorAll('.seg.radio > span')].map((s) => [r(s).left, r(s).right, r(s).top]) };
}"""


@pytest.mark.parametrize("page_id", ["monitors"])
def test_key_storage_choice_spans_the_width_on_phones(open_page: Any, page_id: str) -> None:
    page = open_page(PAGES[page_id], "en", viewport=PHONE)
    box = page.evaluate(BOXES_JS)
    (left, right), opts = box["fs"], box["opts"]
    issues = []
    if len(opts) != 2:
        issues.append(f"expected two options, found {len(opts)}")
    for i, (a, z, _) in enumerate(opts):
        if abs(a - left) > 1 or abs(z - right) > 1:
            issues.append(f"option {i + 1} spans {a:.0f}-{z:.0f}, not the fieldset's {left:.0f}-{right:.0f}")
    if len(opts) == 2 and not opts[1][2] > opts[0][2]:
        issues.append("the options are not stacked")
    assert_no_issues(issues, f"{page_id} phone [en]", "keystore-width")


@pytest.mark.parametrize("page_id", ["monitors"])
def test_key_storage_choice_stays_compact_on_desktop(open_page: Any, page_id: str) -> None:
    page = open_page(PAGES[page_id], "en", viewport=DESKTOP)
    box = page.evaluate(BOXES_JS)
    left, opts = box["fs"][0], box["opts"]
    assert opts[0][0] - left > 1, "on a desktop the choice is right-aligned after its legend, not full width"
    assert len({round(t) for *_, t in opts}) == 1, "on a desktop the options sit in one row"
