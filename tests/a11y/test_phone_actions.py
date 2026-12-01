"""Action rows on phones (issue 337): below 600 px every button in an
.actions row is a full-width row of its own, stacked in DOM order (no CSS
reordering, so reading and focus order match: test_structure.py); a desktop
keeps them as wide as their labels.
Checked on the Monitors page, whose cards hold the setup's "Activate
monitor" row and the card's "Delete" / "Run now" row.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.a11y.harness import DESKTOP, PAGES, assert_no_issues

PHONE = {"width": 390, "height": 800}

ROWS_JS = """() => [...document.querySelectorAll('.actions')]
  .filter((row) => row.getClientRects().length)
  .map((row) => {
    const r = row.getBoundingClientRect();
    const btns = [...row.querySelectorAll(':scope > .btn')].filter((b) => b.getClientRects().length);
    return { row: [r.left, r.right], btns: btns.map((b) => {
      const q = b.getBoundingClientRect();
      return { text: b.textContent.trim(), left: q.left, right: q.right, top: q.top };
    }) };
  })
  .filter((x) => x.btns.length)"""


@pytest.mark.parametrize("page_id", ["monitors"])
def test_action_buttons_are_full_width_rows_on_phones(open_page: Any, page_id: str) -> None:
    page = open_page(PAGES[page_id], "en", viewport=PHONE)
    rows = page.evaluate(ROWS_JS)
    issues = [] if rows else ["no visible action row with buttons"]
    for x in rows:
        left, right = x["row"]
        for b in x["btns"]:
            if abs(b["left"] - left) > 1 or abs(b["right"] - right) > 1:
                issues.append(f"{b['text']!r} spans {b['left']:.0f}-{b['right']:.0f}, not the row's {left:.0f}-{right:.0f}")
        tops = [b["top"] for b in x["btns"]]
        if len({round(t) for t in tops}) != len(tops):
            issues.append(f"buttons share a line: {[b['text'] for b in x['btns']]}")
        if tops != sorted(tops):
            issues.append(f"not stacked in DOM order: {[b['text'] for b in x['btns']]}")
    assert_no_issues(issues, f"{page_id} phone [en]", "phone-actions")


@pytest.mark.parametrize("page_id", ["monitors"])
def test_action_buttons_keep_their_label_width_on_desktop(open_page: Any, page_id: str) -> None:
    page = open_page(PAGES[page_id], "en", viewport=DESKTOP)
    rows = page.evaluate(ROWS_JS)
    assert rows, "no visible action row with buttons"
    wide = [b["text"] for x in rows for b in x["btns"] if b["right"] - b["left"] > (x["row"][1] - x["row"][0]) / 2]
    assert not wide, f"buttons stretched on a desktop: {wide}"
