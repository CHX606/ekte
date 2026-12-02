"""Detector ``reasoning_channel`` (#344): a claimed reasoning model reasons at
high effort, and returns reasoning text the way its native API does.

The rules (ekte/detectors/reasoning_probe.py and the judge functions of the
detector) are pure and tested on their own; the detector runs against the mock
relay's reasoning knobs, with a second MockServer as the baseline.
"""

from __future__ import annotations

import httpx
import pytest

from ekte.clients import OpenAICompatibleClient
from ekte.context import AuditContext
from ekte.detectors.base import select_detectors
from ekte.detectors.reasoning_channel import (
    APPLICABLE,
    PRESENCE,
    SCALE,
    SHAPE,
    ReasoningChannelDetector,
    judge_presence,
    judge_shape,
)
from ekte.detectors.reasoning_probe import (
    make_puzzle,
    probe_level,
    puzzle_answer,
    puzzle_correct,
    shows_reasoning,
)
from ekte.models import CompletionOutcome, DetectorResult, RiskLevel, Severity, Status, TargetConfig
from ekte.runner import _fit_client
from ekte.scoring import build_dimensions, build_verdict
from tests._helpers import REASONING_MODEL, MockServer, reasoning_control, reasoning_profile


async def _run(ctx: AuditContext) -> DetectorResult:
    return await ReasoningChannelDetector().run(ctx)


def _keys(result: DetectorResult) -> tuple[str | None, str | None]:
    by = {f.id: f.outcome for f in result.findings}
    return by.get(PRESENCE), by.get(SHAPE)


def _high(result: DetectorResult) -> list[str]:
    return [f.id for f in result.findings if f.severity == Severity.HIGH]


def _use(ctx: AuditContext, server: MockServer, **control) -> None:
    """Switch the context's profile to ``reasoning_control(**control)`` and make
    ``server`` the honest relay for it (other knobs kept)."""
    rc = reasoning_control(**control)
    ctx.profile = reasoning_profile(rc)
    _fit_client(ctx.client, ctx.profile)
    server.reasoning_efforts = list(rc.efforts)
    server.reasoning_visible = rc.visible


def _o(content: str = "ANSWER: 1", *, status: int = 200, usage: dict | None = None,
       chars: int = 0, kinds: list[str] | None = None) -> CompletionOutcome:
    return CompletionOutcome(ok=200 <= status < 300, status_code=status, content=content,
                             usage=usage, reasoning_chars=chars, reasoning_kinds=kinds or [])


def _usage(out: int, reasoning: int | None = None) -> dict:
    u: dict = {"prompt_tokens": 50, "completion_tokens": out}
    if reasoning is not None:
        u["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return u


# --------------------------------------------------------------------------- #
# Pure rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("efforts", "ceiling", "level"),
    [
        (["low", "medium", "high"], "high", "high"),
        (["low", "medium", "high", "xhigh"], "high", "high"),
        (["minimal", "low", "medium"], "high", "medium"),
        (["xhigh", "max"], "high", "xhigh"),  # nothing at or below: the lowest
        (["turbo"], "high", "turbo"),  # only the profile's own names
        (["low", "medium", "high"], "medium", "medium"),
    ],
)
def test_probe_level(efforts, ceiling, level):
    rc = reasoning_control(efforts=efforts, default=None)
    assert probe_level(rc, ceiling) == level


def test_shows_reasoning_signals():
    assert shows_reasoning(_o(usage=_usage(300, 290)))
    assert shows_reasoning(_o(chars=40, kinds=["reasoning_content"]))
    assert shows_reasoning(_o(kinds=["redacted_thinking"]))
    # hidden: reported output far above the visible text
    assert shows_reasoning(_o(usage=_usage(400)))
    assert not shows_reasoning(_o(usage=_usage(4)))
    assert not shows_reasoning(_o(usage=_usage(4, 0)))
    assert not shows_reasoning(_o())


def test_presence_rules():
    yes, no = _o(usage=_usage(300, 290)), _o(usage=_usage(4, 0))
    assert judge_presence([yes, no]) == "present"
    assert judge_presence([no, no]) == "absent"
    failed = _o("", status=503)
    assert judge_presence([no, failed]) == "not_assessed"
    assert judge_presence([yes, failed]) == "not_assessed"
    assert judge_presence([_o(""), no]) == "not_assessed"  # 2xx without content
    assert judge_presence([no, no], [yes, yes]) == "absent"
    assert judge_presence([no, no], [no, no]) == "not_assessed"
    assert judge_presence([no, no], [failed, failed]) == "absent"


def test_shape_rules():
    raw = _o(usage=_usage(300, 290), chars=900, kinds=["reasoning_content"])
    hidden = _o(usage=_usage(300, 290))
    assert judge_shape("present", "none", [raw, raw]) == "unexpected_text"
    assert judge_shape("present", "none", [hidden, hidden]) == "matches"
    assert judge_shape("present", "summary", [raw, hidden]) == "matches"
    assert judge_shape("present", "raw", [hidden, hidden]) == "stripped"
    assert judge_shape("absent", "none", [raw, raw]) == "not_assessed"
    assert judge_shape("not_assessed", "raw", [hidden, hidden]) == "not_assessed"
    # a baseline in the same channel: the knowledge base is stale
    assert judge_shape("present", "none", [raw, raw], [raw, raw]) == "matches"
    other = _o(chars=10, kinds=["reasoning"])
    assert judge_shape("present", "none", [raw, raw], [other, other]) == "unexpected_text"
    assert judge_shape("present", "none", [raw, raw], [hidden, hidden]) == "unexpected_text"
    # an encrypted block carries no text: not unexpected, and not stripped (#358)
    redacted = _o(usage=_usage(300), kinds=["redacted_thinking"])
    assert judge_shape("present", "none", [redacted, redacted]) == "matches"
    assert judge_shape("present", "summary", [redacted, hidden]) == "matches"


def test_the_scale_matches_the_issue():
    rows = {(o.check, o.outcome): (o.score, o.status, o.severity) for o in SCALE.outcomes}
    assert rows[(PRESENCE, "present")] == (100.0, Status.PASS, Severity.INFO)
    assert rows[(PRESENCE, "absent")] == (0.0, Status.FAIL, Severity.HIGH)
    assert rows[(PRESENCE, "not_assessed")] == (None, Status.INCONCLUSIVE, Severity.LOW)
    assert rows[(SHAPE, "matches")] == (100.0, Status.PASS, Severity.INFO)
    assert rows[(SHAPE, "unexpected_text")] == (0.0, Status.FAIL, Severity.HIGH)
    assert rows[(SHAPE, "stripped")] == (70.0, Status.WARN, Severity.LOW)
    assert rows[(SHAPE, "not_assessed")] == (None, Status.INCONCLUSIVE, Severity.LOW)
    assert rows[(APPLICABLE, "not_claimed")][1] == Status.INFO
    assert rows[(APPLICABLE, "no_reference")][1] == Status.INFO


# --------------------------------------------------------------------------- #
# The puzzle (shared with reasoning_effort)
# --------------------------------------------------------------------------- #
NONCES = ["", "a", "run-1", "run-2", "0123456789abcdef", "zz", "x" * 32, "nonce-7"]


def test_the_puzzle_varies_with_the_run_nonce_and_its_checker_accepts_the_answer():
    puzzles = [make_puzzle(n) for n in NONCES]
    assert len({p.prompt for p in puzzles}) == len(NONCES)
    assert len({(p.moduli, p.remainders) for p in puzzles}) > 1
    for p in puzzles:
        # the answer is the smallest positive number with the three remainders
        assert all(p.answer % m == r for m, r in zip(p.moduli, p.remainders, strict=True))
        assert not any(
            all(n % m == r for m, r in zip(p.moduli, p.remainders, strict=True))
            for n in range(1, p.answer)
        )
        for m, r in zip(p.moduli, p.remainders, strict=True):
            assert f"remainder of {r} when divided by {m}" in p.prompt
        assert puzzle_correct(p, f"Let me work.\nANSWER: {p.answer}")
        assert puzzle_correct(p, f"**ANSWER:** {p.answer}")
        assert puzzle_correct(p, f"The number is {p.answer}.")
        assert not puzzle_correct(p, f"ANSWER: {p.answer + 1}")
        assert not puzzle_correct(p, "I do not know.")
    assert make_puzzle("run-1") == make_puzzle("run-1")  # stable within a run


def test_puzzle_answer_takes_the_last_answer_line():
    assert puzzle_answer("ANSWER: 12\nwait, ANSWER: 1,234") == 1234
    assert puzzle_answer("try 5, then 9") == 9
    assert puzzle_answer("") is None


# --------------------------------------------------------------------------- #
# The detector against the mock relay
# --------------------------------------------------------------------------- #
async def test_honest_relay_with_summary_text_passes(reasoning_audit_context, reasoning_server):
    _use(reasoning_audit_context, reasoning_server, visible="summary")
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("present", "matches")
    assert result.score == 100.0 and result.status == Status.PASS
    assert result.baseline_compared is False
    assert len(reasoning_server.requests) == 2
    for body in reasoning_server.requests:
        assert body["reasoning_effort"] == "high"
        assert body["max_completion_tokens"] == 8192
        assert "max_tokens" not in body and "temperature" not in body
        assert not body.get("stream")
        assert body["model"] == REASONING_MODEL
    puzzle = make_puzzle(reasoning_audit_context.run_nonce)
    assert reasoning_server.requests[0]["messages"][0]["content"] == puzzle.prompt
    ev = result.evidence
    assert ev["level"] == "high" and ev["visible"] == "summary" and ev["calls"] == 2
    presence = next(f for f in result.findings if f.id == PRESENCE)
    sample = presence.evidence["samples"][0]
    assert sample["reasoning_tokens"] == 1500 and sample["reasoning_chars"] > 0
    assert sample["reasoning_kinds"] == ["reasoning_content"]
    assert sample["output_tokens_reported"] > sample["output_tokens_estimated"]
    assert sample["answer_correct"] is False  # the mock does not solve it; not scored
    assert sample["latency_ms"] is not None


async def test_honest_relay_without_text_passes(reasoning_audit_context, reasoning_server):
    result = await _run(reasoning_audit_context)  # visible none on both sides
    assert _keys(result) == ("present", "matches")
    assert result.status == Status.PASS


async def test_collapse_is_high(reasoning_audit_context, reasoning_server):
    reasoning_server.reasoning_collapse = True
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("absent", "not_assessed")
    assert _high(result) == [PRESENCE]
    assert result.score == 0.0 and result.status == Status.FAIL
    dims = build_dimensions([result], None)
    verdict = build_verdict([result], dims, profile_matched=True, used_judge=False,
                            used_baseline=False)
    assert verdict.risk_level == RiskLevel.HIGH


async def _with_baseline(ctx: AuditContext, base: MockServer) -> DetectorResult:
    target = TargetConfig(name="base", kind="baseline", base_url="http://base.test/v1",
                          api_key="sk-base", model=REASONING_MODEL)
    async with OpenAICompatibleClient(target, transport=base.transport) as client:
        _fit_client(client, ctx.profile)
        ctx.baseline, ctx.baseline_client = target, client
        return await _run(ctx)


async def test_collapse_with_a_reasoning_baseline_is_still_high(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_collapse = True
    base = MockServer.for_reasoning(reasoning_control())
    result = await _with_baseline(reasoning_audit_context, base)
    assert _keys(result)[0] == "absent"
    assert _high(result) == [PRESENCE]
    assert result.baseline_compared is True
    assert len(base.requests) == 2 and result.evidence["calls"] == 4


async def test_collapse_with_a_baseline_that_shows_nothing_is_not_assessed(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_collapse = True
    base = MockServer.for_reasoning(reasoning_control(), reasoning_collapse=True)
    result = await _with_baseline(reasoning_audit_context, base)
    assert _keys(result) == ("not_assessed", "not_assessed")
    assert _high(result) == []
    assert result.score is None and result.status == Status.INCONCLUSIVE
    assert result.baseline_compared is True


async def test_raw_text_where_the_native_api_returns_none_is_high(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_visible = "raw"  # profile: visible none
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("present", "unexpected_text")
    assert _high(result) == [SHAPE]
    assert result.score == 50.0 and result.status == Status.FAIL


async def test_a_baseline_with_the_same_channel_makes_raw_text_match(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_visible = "raw"
    base = MockServer.for_reasoning(reasoning_control(), reasoning_visible="raw")
    result = await _with_baseline(reasoning_audit_context, base)
    assert _keys(result) == ("present", "matches")
    assert result.status == Status.PASS and result.baseline_compared is True


async def test_a_baseline_without_text_keeps_unexpected_text(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_visible = "raw"
    base = MockServer.for_reasoning(reasoning_control())
    result = await _with_baseline(reasoning_audit_context, base)
    assert _keys(result) == ("present", "unexpected_text")


async def test_stripped_text_is_low_never_high(reasoning_audit_context, reasoning_server):
    _use(reasoning_audit_context, reasoning_server, visible="raw")
    reasoning_server.reasoning_visible = "none"  # the relay drops the text
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("present", "stripped")
    assert _high(result) == []
    shape = next(f for f in result.findings if f.id == SHAPE)
    assert shape.severity == Severity.LOW and shape.status == Status.WARN
    assert result.score == 85.0


async def test_unitemized_hidden_reasoning_is_present(reasoning_audit_context, reasoning_server):
    """No reasoning_tokens in usage, but output tokens far above the visible
    text: a reasoning model, not a collapse."""
    reason = reasoning_server._reason

    def unitemized(body):
        out = reason(body)
        if isinstance(out, dict):
            out["reported"] = False
        return out

    reasoning_server._reason = unitemized  # type: ignore[method-assign]
    result = await _run(reasoning_audit_context)
    sample = next(f for f in result.findings if f.id == PRESENCE).evidence["samples"][0]
    assert sample["reasoning_tokens"] is None and sample["reasoning_chars"] == 0
    assert _keys(result) == ("present", "matches")


async def test_one_failed_sample_is_not_assessed_never_absent(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_collapse = True
    respond = reasoning_server._chat_response
    seen = []

    def flaky(body):
        seen.append(body)
        if len(seen) == 1:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return respond(body)

    reasoning_server._chat_response = flaky  # type: ignore[method-assign]
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("not_assessed", "not_assessed")
    assert _high(result) == []
    assert result.status == Status.INCONCLUSIVE


@pytest.mark.parametrize(
    ("profile_kwargs", "key"),
    [({"reasoning": False, "reasoning_control": None}, "not_claimed"),
     ({"reasoning_control": None}, "no_reference"),
     (None, "no_reference")],
)
async def test_not_applicable_sends_nothing(
    reasoning_audit_context, reasoning_server, profile_kwargs, key
):
    ctx = reasoning_audit_context
    ctx.profile = None if profile_kwargs is None else reasoning_profile(**profile_kwargs)
    result = await _run(ctx)
    assert [(f.id, f.outcome) for f in result.findings] == [(APPLICABLE, key)]
    assert result.status == Status.INFO and result.score is None
    assert reasoning_server.requests == []


# --------------------------------------------------------------------------- #
# Suites
# --------------------------------------------------------------------------- #
def _ids(suite: str, dims: list[str] | None = None) -> set[str]:
    return {d.id for d in select_detectors(suite, has_judge=False, has_baseline=False,
                                           enabled=lambda _: True, dimensions=dims)}


def test_selected_in_deep_full_and_custom_model_identity_only():
    for suite in ("deep", "full"):
        assert "reasoning_channel" in _ids(suite)
    assert "reasoning_channel" in _ids("custom", ["model_identity"])
    assert "reasoning_channel" not in _ids("custom", ["capability"])
    for suite in ("smoke", "standard"):
        assert "reasoning_channel" not in _ids(suite)
