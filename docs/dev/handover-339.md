# Handover: reasoning audit (#339)

Temporary working document for the sequential agents implementing #339. **Delete it in the last step (#346).** Every agent reads it first and appends its section before opening its PR.

## Workflow (every agent)

- Integration branch: `claude/reasoning-audit` (from `main` after #338). Never push to `main`.
- Your branch: `claude/reasoning-<issue>-<slug>`, created from the **latest** `origin/claude/reasoning-audit`.
- Read your issue (`gh api repos/mn567250/ekte/issues/<n> --jq .body`), the umbrella #339 (conventions, settled decisions), and this file. The issue is the spec; its acceptance criteria are the definition of done.
- Commit and push after every finished piece (`git push -u origin <branch>`), so a usage-limit stop loses little work.
- Before the PR: `.venv/bin/python -m pytest -q -n auto -p no:cacheprovider`, `.venv/bin/ruff check ekte tests`, `.venv/bin/mypy ekte` all green. Also `python scripts/check_translations.py` when you touched user-visible text.
- Open a PR **into `claude/reasoning-audit`** (`gh api repos/mn567250/ekte/pulls -f base=claude/reasoning-audit -f head=<branch> ...`), body says `Closes #<n>` is NOT used (base is not main) — write `Part of #339, implements #<n>`. End the PR body with the attribution lines from the session. Do not merge it; the orchestrator merges.
- Append your section below: what you built (files, public names), decisions beyond the issue, pitfalls, anything the next agent must know. Keep it short.
- Be token efficient: read only what you need (grep, sed -n ranges), do not re-read large files.

## Environment

- Use `.venv/bin/python` (created with `uv venv && uv pip install -e '.[dev,web]'`). If `.venv` is missing in a fresh container, recreate it the same way.
- Baseline on `main` @ 93d8650: 3462 passed, 18 skipped (~60 s with `-n auto`).
- Accessibility: UI changes must keep WCAG 2.1 AA; run `python -m tests.a11y.affected --base origin/claude/reasoning-audit --head HEAD` and the a11y tests of the affected pages if Playwright is available.

## Log (append below, newest last)

