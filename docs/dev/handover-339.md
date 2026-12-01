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


### #340 Knowledge base: `reasoning_control` schema (branch `claude/reasoning-340-kb-schema`)

- **Public names, all in `ekte/knowledge/schema.py`:** `ReasoningControl` (fields `efforts`, `default`, `visible`, `params`, `extra`, `source`, `verified`; method `effort_param(protocol) -> dotted path`, falls back to the default), `ModelProfile.reasoning_control: ReasoningControl | None`, `KNOWN_EFFORTS` (tuple, lowest → highest), `DEFAULT_EFFORT_PARAMS` (`{"openai": "reasoning_effort", "responses": "reasoning.effort", "anthropic": "output_config.effort"}`), `EffortProtocol` (`Literal["openai", "responses", "anthropic"]`). Import them from `ekte.knowledge.schema` (not re-exported from `ekte.knowledge`).
- **Anthropic path:** `output_config.effort` (GA; values low/medium/high/xhigh/max). Taken from a cached Anthropic API reference, not a live fetch of the docs; the code comment says to confirm it against Anthropic's current API docs. Note there: some Anthropic models reject `thinking: {type: disabled}` / `budget_tokens`, so for those profiles `extra` should usually stay empty (adaptive thinking is the default).
- **Validation is field-level** (`field_validator` with `info.data`), so pydantic locations are precise: `models[3].reasoning_control.default`, `...efforts`, `...extra`; the `reasoning: false` case reports `models[3].reasoning_control`. `extra` is rejected when it contains the effort path of *any* protocol (defaults merged with `params`).
- **Snapshot:** `snapshot()` drops `reasoning_control` while it is `None` (`_OMIT_WHEN_NONE` in `ekte/knowledge/snapshot.py`; add later optional model fields there too). The gpt-4o-mini hash is pinned in `tests/test_reasoning_control.py` (re-pin if `openai.yaml`'s provider-level or gpt-4o-mini data changes in #347); another test compares every packaged snapshot with the legacy dump.
- **Research prompt:** new "Reasoning control fields" section from `_RC_HELP` in `research.py` (separate table because `verified`/`source` collide with fingerprint/performance names); `_fields()` takes `help_texts=`.
- **Importer:** effort names outside `KNOWN_EFFORTS` warn at `models[i].reasoning_control.efforts[j]`.
- **No change needed:** report/evidence JSON schemas (the profile is an untyped dict, `generate_schemas.py --check` clean); the Knowledge page (`kb.html`/`kbview.js` list no profile fields, only context/max output/aliases). No packaged profile got a block.
- **Docs:** `docs/dev/knowledge-base.md` ("Reasoning control"), `docs/guide/knowledge-base.md` + 7 translations (one paragraph), CHANGELOG under Unreleased/Added.
- **Tests:** `tests/test_reasoning_control.py` (35). Full: `.venv/bin/python -m pytest -q -n auto -p no:cacheprovider` → 3497 passed, 18 skipped; `ruff check ekte tests` and `mypy ekte` clean; `scripts/check_translations.py` consistent.
