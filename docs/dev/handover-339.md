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

### #341 Clients: `reasoning_effort` and reasoning output (branch `claude/reasoning-341-clients`)

- **Public names:** `RequestSpec.reasoning_effort: str | None = None` and `CompletionOutcome.reasoning_chars: int = 0` / `reasoning_kinds: list[str]` (both in `ekte/models.py`). New module `ekte/clients/reasoning.py`: `REASONING_KINDS` (the fixed channel names), the path helpers `set_path(body, dotted, value)` / `merge_missing(body, extra)` / `apply_effort(body, effort, path, extra)`, and `ReasoningTally` (`chat_message`, `anthropic_block`, `responses_output`, `add`, `mark`; fields `chars`, `kinds` in order of appearance).
- **Client side:** `BaseHTTPClient.effort_protocol` (ClassVar: `openai` / `anthropic` / `responses`), `effort_param` (dotted path, defaults to `DEFAULT_EFFORT_PARAMS[effort_protocol]`), `effort_extra` (dict). Each `_build_body` ends with `self._drop_unsupported(self._with_effort(body, spec), spec)`. `extra` is merged only into requests with an effort; a value the request's own `extra_body` already has wins over `extra`; the effort level is always written last. Objects from `extra_body` are copied, never mutated.
- **Runner seeding:** `_fit_client` in `ekte/runner.py` sets `effort_param = reasoning_control.effort_param(client.effort_protocol)` (or the protocol default without a profile/block) and `effort_extra = dict(reasoning_control.extra)`, next to `unsupported_params`. Baseline and judge clients are seeded the same way from their own profiles. A detector needs no KB lookup to send an effort; it only needs the profile to choose levels.
- **Adaptation:** `_adapt` discards the effort path's top-level key from the adaptable set, so a 4xx naming it is never repeated without it; other named parameters (e.g. `temperature`) are still learned and the repeat keeps the effort. `exact_params=True` adapts nothing, as before.
- **Counting rules:** Chat: a message/delta that fills both `reasoning_content` and `reasoning` lists both kinds but counts the characters once (relays duplicate one text). Anthropic: a `thinking` block counts as present even with empty text; `redacted_thinking` is present with 0 chars; stream counts `content_block_start` kinds plus `thinking_delta` text. Responses: only non-empty `summary[].text` / `content[].text` count (an item with only `encrypted_content` gives 0 and no kind — use usage `reasoning_tokens` for that); stream counts `response.reasoning*…delta` events (kind `reasoning_summary` when the event type contains "summary", else `reasoning_text`), and falls back to the final `response.completed` output items only when no reasoning event streamed. `.done` events are ignored (no double count).
- **Snapshot:** `tests/test_request_snapshot.py` pins the sorted request bodies of a standard audit against `MockServer` (`tests/fixtures/standard_audit_requests.jsonl`, recorded before this change; `secrets.token_hex` and the run nonce are fixed). If #346 or a later step intentionally changes standard-suite requests, regenerate with `EKTE_UPDATE_REQUEST_SNAPSHOT=1` and review the diff (for the default gpt-4o mock target the new detectors should send nothing, so it should stay unchanged).
- **Replay:** `tests/fixtures/replay_pre_reasoning/` holds a standard-audit evidence file + report recorded with the pre-#341 code; `tests/test_replay.py::test_an_evidence_file_recorded_before_the_reasoning_fields_replays` replays it.
- **Pitfalls:** the MockServer (`tests/_helpers.py`) knows only Chat Completions and ignores effort/reasoning — #342 adds the knobs. The Anthropic default path `output_config.effort` is still unverified against live docs (see #340 note). Tests: `tests/test_reasoning_clients.py` (55).
