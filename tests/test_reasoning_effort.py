"""Detector ``reasoning_effort`` (#345): higher effort must add reasoning, and
the reported reasoning tokens must come with the time to produce them.

The rules (``judge_effect`` / ``judge_billing`` and helpers in
ekte/detectors/reasoning_probe.py) are pure and tested table-driven at each
threshold edge; the detector runs against the mock relay's reasoning knobs on
the virtual clock (latency = simulated thinking time), with a second
MockServer as the baseline.
"""

from __future__ import annotations

import httpx
import pytest

from ekte.clients import OpenAICompatibleClient
from ekte.context import AuditContext
from ekte.detectors.base import select_detectors
from ekte.detectors.reasoning_effort import (
    APPLICABLE,
    BILLING,
    EFFECT,
    SCALE,
    ReasoningEffortDetector,
)
from ekte.detectors.reasoning_probe import (
    BILLING_CEILING_TPS,
    billing_ceiling,
    judge_billing,
    judge_effect,
    ladder,
    make_puzzle,
    median,
    reasoning_amount,
    spearman,
)
from ekte.knowledge.schema import PerformanceReference
from ekte.models import CompletionOutcome, DetectorResult, Severity, Status, TargetConfig
from ekte.runner import _fit_client
from ekte.scoring import build_dimensions
from tests._helpers import REASONING_MODEL, MockServer, reasoning_control, reasoning_profile


async def _run(ctx: AuditContext) -> DetectorResult:
    return await ReasoningEffortDetector().run(ctx)


def _keys(result: DetectorResult) -> tuple[str | None, str | None]:
    by = {f.check or f.id: f.outcome for f in result.findings}
    return by.get(EFFECT), by.get(BILLING)


def _finding(result: DetectorResult, check: str):
    return next(f for f in result.findings if (f.check or f.id) == check)


def _use(ctx: AuditContext, server: MockServer, *, profile_fields: dict | None = None,
         **control) -> None:
    rc = reasoning_control(**control)
    ctx.profile = reasoning_profile(rc, **(profile_fields or {}))
    _fit_client(ctx.client, ctx.profile)
    server.reasoning_efforts = list(rc.efforts)


def _sent(server: MockServer) -> list[str | None]:
    return [e["effort_sent"] for e in server.reasoning_log]


# --------------------------------------------------------------------------- #
# Pure rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("efforts", "suite", "levels"),
    [
        (["low", "medium", "high"], "deep", ["low", "high"]),
        (["low", "medium", "high"], "custom", ["low", "high"]),
        (["low", "medium", "high"], "full", ["low", "medium", "high"]),
        (["high", "low", "minimal"], "deep", ["minimal", "high"]),  # vocabulary order
        (["minimal", "low", "medium", "high", "xhigh"], "deep", ["minimal", "high"]),
        (["minimal", "low", "medium", "high", "xhigh"], "full",
         ["minimal", "low", "medium", "high", "xhigh"]),
        (["low", "medium"], "deep", ["low", "medium"]),  # top below high
        (["high"], "deep", ["high"]),  # no contrast
        (["high"], "full", ["high"]),
        (["xhigh", "max"], "deep", ["xhigh"]),  # probe_level = the lowest
        (["low", "turbo"], "full", ["low", "turbo"]),  # own names last
    ],
)
def test_ladder(efforts, suite, levels):
    assert ladder(reasoning_control(efforts=efforts, default=None), suite) == levels


def _o(*, usage: dict | None = None, content: str = "ANSWER: 1", chars: int = 0,
       status: int = 200) -> CompletionOutcome:
    return CompletionOutcome(ok=200 <= status < 300, status_code=status, content=content,
                             usage=usage, reasoning_chars=chars)


def test_reasoning_amount_sources():
    reported = {"completion_tokens": 900, "completion_tokens_details": {"reasoning_tokens": 800}}
    assert reasoning_amount(_o(usage=reported)) == (800.0, "reported")
    # unitemized: output tokens minus the visible text (3 words ≈ a few tokens)
    amount, source = reasoning_amount(_o(usage={"completion_tokens": 500}))
    assert source == "estimated" and 490 <= amount < 500
    assert reasoning_amount(_o(usage={"completion_tokens": 1}))[0] == 0.0  # never negative
    assert reasoning_amount(_o(chars=400)) == (100.0, "chars")
    assert reasoning_amount(_o()) == (0.0, "chars")


def test_median_and_spearman():
    assert median([]) is None and median([3.0]) == 3.0 and median([1.0, 4.0]) == 2.5
    assert spearman([1.0]) is None
    assert spearman([1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert spearman([3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert spearman([5.0, 5.0, 5.0]) == 0.0  # flat
    assert spearman([1.0, 3.0, 2.0, 4.0]) == pytest.approx(0.8)
    assert spearman([1.0, 1.0, 2.0]) == pytest.approx(0.866, abs=1e-3)  # tied ranks


# (r_low, r_top, t_low, t_top, kwargs, expected)
EFFECT_TABLE = [
    # the 1.5× edge
    (200, 300, 400, 600, {}, "scales"),
    (200, 299.9, 400, 600, {}, "flat"),
    # time must also grow
    (200, 1500, 400, 400, {}, "flat"),
    (200, 1500, 400, 400.1, {}, "scales"),
    # the 128-token edge: below it the puzzle needed no reasoning
    (0, 128, 10, 300, {}, "scales"),
    (0, 127.9, 10, 300, {}, "not_assessed"),
    (127, 127, 300, 300, {}, "not_assessed"),  # never flat
    (600, 600, 1200, 1200, {}, "flat"),
    # Spearman edge on the full suite
    (200, 1500, 400, 3000, {"full": True, "rho": 0.6}, "scales"),
    (200, 1500, 400, 3000, {"full": True, "rho": 0.599}, "flat"),
    (200, 1500, 400, 3000, {"full": True, "rho": None}, "flat"),
    (200, 1500, 400, 3000, {"rho": 0.0}, "scales"),  # rho only counts on full
    # missing data
    (None, 1500, 400, 3000, {}, "not_assessed"),
    (200, 1500, None, 3000, {}, "not_assessed"),
    # compare mode
    (600, 600, 1200, 1200, {"baseline": "scales"}, "ignored_by_relay"),
    (600, 600, 1200, 1200, {"baseline": "flat"}, "not_assessed"),
    (600, 600, 1200, 1200, {"baseline": "not_assessed"}, "flat"),
    (200, 1500, 400, 3000, {"baseline": "flat"}, "scales"),
]


@pytest.mark.parametrize(("r_low", "r_top", "t_low", "t_top", "kw", "expected"), EFFECT_TABLE)
def test_judge_effect(r_low, r_top, t_low, t_top, kw, expected):
    assert judge_effect(r_low, r_top, t_low, t_top, **kw) == expected


# (r_low, r_top, t_low, t_top, reported, ceiling, expected); times in ms
BILLING_TABLE = [
    # the 256-token edge
    (200, 455.9, 400, 400, True, 1500, "consistent"),
    (200, 456, 400, 400, True, 1500, "phantom"),  # no extra time at all
    (200, 456, 500, 400, True, 1500, "phantom"),  # less time
    # the ceiling edge: 1500 tokens in 1 s
    (0, 1500, 0, 1000, True, 1500, "consistent"),
    (0, 1501, 0, 1000, True, 1500, "phantom"),
    (0, 1500, 0, 1000, True, 1499, "phantom"),
    # honest mock numbers: 1300 tokens in 2.6 s = 500 tok/s
    (200, 1500, 400, 3000, True, 1500, "consistent"),
    # estimates are no billing evidence
    (200, 9000, 400, 400, False, 1500, "not_assessed"),
    (None, 1500, 400, 3000, True, 1500, "not_assessed"),
]


@pytest.mark.parametrize(
    ("r_low", "r_top", "t_low", "t_top", "reported", "ceiling", "expected"), BILLING_TABLE
)
def test_judge_billing(r_low, r_top, t_low, t_top, reported, ceiling, expected):
    assert judge_billing(r_low, r_top, t_low, t_top, reported=reported,
                         ceiling=ceiling) == expected


def test_billing_ceiling_sources():
    assert billing_ceiling(None) == (BILLING_CEILING_TPS, "constant")
    assert BILLING_CEILING_TPS == 1500
    assert billing_ceiling((40.0, 120.0)) == (360.0, "profile")
    assert billing_ceiling((40.0, 120.0), 500.0) == (1500.0, "baseline")
    assert billing_ceiling(None, 0.0) == (BILLING_CEILING_TPS, "constant")


def test_the_scale_matches_the_issue_and_nothing_is_high():
    rows = {(o.check, o.outcome): (o.score, o.status, o.severity) for o in SCALE.outcomes}
    assert rows == {
        (EFFECT, "scales"): (100.0, Status.PASS, Severity.INFO),
        (EFFECT, "flat"): (30.0, Status.FAIL, Severity.MEDIUM),
        (EFFECT, "ignored_by_relay"): (15.0, Status.FAIL, Severity.MEDIUM),
        (EFFECT, "not_assessed"): (None, Status.INCONCLUSIVE, Severity.LOW),
        (BILLING, "consistent"): (100.0, Status.PASS, Severity.INFO),
        (BILLING, "phantom"): (30.0, Status.FAIL, Severity.MEDIUM),
        (BILLING, "not_assessed"): (None, Status.INCONCLUSIVE, Severity.LOW),
        (APPLICABLE, "not_claimed"): (None, Status.INFO, Severity.INFO),
        (APPLICABLE, "no_reference"): (None, Status.INFO, Severity.INFO),
    }
    assert all(o.severity != Severity.HIGH for o in SCALE.outcomes)


# --------------------------------------------------------------------------- #
# The detector against the mock relay
# --------------------------------------------------------------------------- #
async def test_honest_relay_deep(reasoning_audit_context, reasoning_server):
    ctx = reasoning_audit_context
    result = await _run(ctx)
    assert _keys(result) == ("scales", "consistent")
    assert result.score == 100.0 and result.status == Status.PASS
    # exactly 4, interleaved low, high, low, high
    assert _sent(reasoning_server) == ["low", "high", "low", "high"]
    p0, p1 = (make_puzzle(ctx.run_nonce, seed=f"reasoning_effort.{i}").prompt for i in (0, 1))
    assert p0 != p1
    prompts = [b["messages"][0]["content"] for b in reasoning_server.requests]
    assert prompts == [p0, p0, p1, p1]  # one puzzle per round, the same for every level
    for body in reasoning_server.requests:
        assert body["max_completion_tokens"] == 8192
        assert "max_tokens" not in body and "temperature" not in body
        assert not body.get("stream") and body["model"] == REASONING_MODEL
    effect = _finding(result, EFFECT)
    assert effect.subject == "high" and effect.id == f"{EFFECT}.high"
    ev = effect.evidence
    assert ev["levels"] == ["low", "high"] and ev["rho"] is None
    low, high = ev["per_level"]
    assert low["median_reasoning"] == 200 and high["median_reasoning"] == 1500
    assert [s["source"] for s in high["samples"]] == ["reported", "reported"]
    assert high["median_latency_ms"] == pytest.approx(3000, abs=50)
    assert low["median_latency_ms"] == pytest.approx(400, abs=50)
    assert ev["ratio"] == 7.5
    billing = _finding(result, BILLING).evidence
    assert billing["delta_reasoning"] == 1300
    assert billing["implied_rate"] == pytest.approx(500, rel=0.05)
    assert billing["ceiling_tps"] == 1500 and billing["ceiling_source"] == "constant"
    assert result.evidence["calls"] == 4 and result.baseline_compared is False


async def test_honest_relay_full_sends_every_level_twice_interleaved(
    reasoning_audit_context, reasoning_server
):
    ctx = reasoning_audit_context
    ctx.options.suite = "full"
    _use(ctx, reasoning_server, efforts=["minimal", "low", "medium", "high", "xhigh"],
         default="medium")
    result = await _run(ctx)
    assert _keys(result) == ("scales", "consistent")
    assert result.status == Status.PASS
    levels = ["minimal", "low", "medium", "high", "xhigh"]
    assert _sent(reasoning_server) == levels + levels
    effect = _finding(result, EFFECT)
    assert effect.subject == "xhigh" and effect.evidence["rho"] == 1.0
    assert [lv["level"] for lv in effect.evidence["per_level"]] == levels
    assert result.evidence["calls"] == 10


async def test_full_with_a_non_monotone_ladder_is_flat(reasoning_audit_context, reasoning_server):
    """Top ≥ 1.5× lowest, but the levels in between do not rank (ρ < 0.6)."""
    ctx = reasoning_audit_context
    ctx.options.suite = "full"
    _use(ctx, reasoning_server, efforts=["minimal", "low", "medium", "high"], default="medium")
    reasoning_server.reasoning_tokens_by_effort = {
        "minimal": 1000, "low": 3000, "medium": 200, "high": 1600}
    result = await _run(ctx)
    assert _finding(result, EFFECT).evidence["rho"] == 0.0
    assert _keys(result)[0] == "flat"


@pytest.mark.parametrize("knob", [{"strip_effort": True}, {"pin_effort": "low"}])
@pytest.mark.parametrize("suite", ["deep", "full"])
async def test_dropped_or_pinned_effort_is_flat_medium(
    reasoning_audit_context, reasoning_server, knob, suite
):
    reasoning_audit_context.options.suite = suite
    for k, v in knob.items():
        setattr(reasoning_server, k, v)
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("flat", "consistent")
    effect = _finding(result, EFFECT)
    assert effect.severity == Severity.MEDIUM and effect.status == Status.FAIL
    assert effect.recommendation
    assert result.score == 65.0


async def _with_baseline(ctx: AuditContext, base: MockServer) -> DetectorResult:
    target = TargetConfig(name="base", kind="baseline", base_url="http://base.test/v1",
                          api_key="sk-base", model=REASONING_MODEL)
    async with OpenAICompatibleClient(target, transport=base.transport) as client:
        _fit_client(client, ctx.profile)
        ctx.baseline, ctx.baseline_client = target, client
        return await _run(ctx)


@pytest.mark.parametrize("knob", [{"strip_effort": True}, {"pin_effort": "low"}])
async def test_flat_against_a_scaling_baseline_is_ignored_by_relay(
    reasoning_audit_context, reasoning_server, knob, virtual_clock
):
    for k, v in knob.items():
        setattr(reasoning_server, k, v)
    base = MockServer.for_reasoning(reasoning_control())
    result = await _with_baseline(reasoning_audit_context, base)
    assert _keys(result) == ("ignored_by_relay", "consistent")
    effect = _finding(result, EFFECT)
    assert effect.severity == Severity.MEDIUM and effect.score == 15.0
    assert effect.evidence["baseline"]["effect"] == "scales"
    assert result.baseline_compared is True
    assert _sent(base) == ["low", "high", "low", "high"]
    assert result.evidence["calls"] == 8
    # the baseline's own rate sets the billing ceiling
    assert result.evidence["ceiling_source"] == "baseline"
    assert result.evidence["ceiling_tps"] == pytest.approx(1500, rel=0.05)


async def test_both_flat_is_not_assessed(reasoning_audit_context, reasoning_server,
                                         virtual_clock):
    reasoning_server.strip_effort = True
    base = MockServer.for_reasoning(reasoning_control(), strip_effort=True)
    result = await _with_baseline(reasoning_audit_context, base)
    assert _keys(result)[0] == "not_assessed"
    assert result.status != Status.FAIL


async def test_a_failed_baseline_keeps_the_target_verdict(
    reasoning_audit_context, reasoning_server, virtual_clock
):
    reasoning_server.strip_effort = True
    base = MockServer.for_reasoning(reasoning_control(), reasoning_efforts=["minimal"])
    result = await _with_baseline(reasoning_audit_context, base)  # every level → 400
    assert _keys(result)[0] == "flat"
    assert result.baseline_compared is False


@pytest.mark.parametrize("suite", ["deep", "full"])
async def test_phantom_tokens_scale_but_are_billed_without_time(
    reasoning_audit_context, reasoning_server, suite
):
    reasoning_audit_context.options.suite = suite
    reasoning_server.phantom_reasoning_tokens = {"medium": 2000, "high": 6000}
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("scales", "phantom")
    billing = _finding(result, BILLING)
    assert billing.severity == Severity.MEDIUM and billing.status == Status.FAIL
    ev = billing.evidence
    assert ev["ceiling_source"] == "constant" and ev["ceiling_tps"] == BILLING_CEILING_TPS
    assert ev["delta_reasoning"] == 7300
    assert ev["implied_rate"] > BILLING_CEILING_TPS
    assert billing.recommendation
    assert result.score == 65.0


async def test_a_profile_decode_rate_sets_the_ceiling(reasoning_audit_context, reasoning_server):
    ctx = reasoning_audit_context
    perf = {"performance": PerformanceReference(decode_tps=(60.0, 100.0))}
    _use(ctx, reasoning_server, profile_fields=perf)
    result = await _run(ctx)  # honest mock: 500 tok/s > 3 × 100
    assert _keys(result) == ("scales", "phantom")
    ev = _finding(result, BILLING).evidence
    assert ev["ceiling_source"] == "profile" and ev["ceiling_tps"] == 300
    reasoning_server.reasoning_log.clear()
    reasoning_server.reasoning_ms_per_token = 5.0  # 200 tok/s
    result = await _run(ctx)
    assert _keys(result) == ("scales", "consistent")


async def test_little_reasoning_at_every_level_is_not_assessed_never_flat(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_tokens_by_effort = {"low": 20, "medium": 60, "high": 100}
    result = await _run(reasoning_audit_context)
    assert _keys(result)[0] == "not_assessed"
    assert _finding(result, EFFECT).status == Status.INCONCLUSIVE


async def test_unitemized_usage_is_no_billing_evidence(reasoning_audit_context, reasoning_server):
    reason = reasoning_server._reason

    def unitemized(body):
        out = reason(body)
        if isinstance(out, dict):
            out["reported"] = False
        return out

    reasoning_server._reason = unitemized  # type: ignore[method-assign]
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("scales", "not_assessed")
    high = _finding(result, EFFECT).evidence["per_level"][1]
    assert {s["source"] for s in high["samples"]} == {"estimated"}


async def test_failed_samples_leave_it_not_assessed(reasoning_audit_context, reasoning_server):
    respond = reasoning_server._chat_response

    def failing_high(body):
        if body.get("reasoning_effort") == "high":
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return respond(body)

    reasoning_server._chat_response = failing_high  # type: ignore[method-assign]
    result = await _run(reasoning_audit_context)
    assert _keys(result) == ("not_assessed", "not_assessed")
    assert result.status == Status.INCONCLUSIVE and result.score is None
    assert all(f.recommendation for f in result.findings)  # what to change


async def test_a_single_level_sends_nothing(reasoning_audit_context, reasoning_server):
    ctx = reasoning_audit_context
    for suite in ("deep", "full"):
        ctx.options.suite = suite
        _use(ctx, reasoning_server, efforts=["high"])
        result = await _run(ctx)
        assert _keys(result) == ("not_assessed", "not_assessed")
        assert _finding(result, EFFECT).evidence["reason"] == "single_level"
        assert all(f.recommendation for f in result.findings)
        assert reasoning_server.requests == []
        assert result.evidence["calls"] == 0


@pytest.mark.parametrize(
    ("profile_kwargs", "key"),
    [({"reasoning": False, "reasoning_control": None}, "not_claimed"),
     ({"reasoning_control": None}, "no_reference"),
     (None, "no_reference")],
)
async def test_not_applicable_sends_nothing_and_leaves_capability_unchanged(
    reasoning_audit_context, reasoning_server, profile_kwargs, key
):
    ctx = reasoning_audit_context
    ctx.profile = None if profile_kwargs is None else reasoning_profile(**profile_kwargs)
    result = await _run(ctx)
    assert [(f.id, f.outcome) for f in result.findings] == [(APPLICABLE, key)]
    assert result.status == Status.INFO and result.score is None
    assert reasoning_server.requests == []
    other = DetectorResult(id="capability", name="Capability",
                           dimension=result.dimension, status=Status.PASS, score=80.0)
    before = {d.dimension: d.score for d in build_dimensions([other], None)}
    after = {d.dimension: d.score for d in build_dimensions([other, result], None)}
    assert before == after


# --------------------------------------------------------------------------- #
# Suites
# --------------------------------------------------------------------------- #
def _ids(suite: str, dims: list[str] | None = None) -> set[str]:
    return {d.id for d in select_detectors(suite, has_judge=False, has_baseline=False,
                                           enabled=lambda _: True, dimensions=dims)}


def test_selected_in_deep_full_and_custom_capability_only():
    for suite in ("deep", "full"):
        assert "reasoning_effort" in _ids(suite)
    assert "reasoning_effort" in _ids("custom", ["capability"])
    assert "reasoning_effort" not in _ids("custom", ["model_identity"])
    for suite in ("smoke", "standard"):
        assert "reasoning_effort" not in _ids(suite)
    assert ReasoningEffortDetector.cost_hint == 14
