"""The reasoning detectors end to end on Anthropic Messages and Responses (#358).

``reasoning_support``, ``reasoning_channel`` and ``reasoning_effort`` against
the mock relay served on each protocol: the honest path and the HIGH / MEDIUM
path of each, plus the encrypted reasoning forms (Anthropic
``redacted_thinking``, a Responses reasoning item with only
``encrypted_content``) that must not read as a collapse. The Chat Completions
cases live in ``tests/test_reasoning_{support,channel,effort}.py``.
"""

from __future__ import annotations

import pytest

from ekte.clients import make_client
from ekte.context import AuditContext
from ekte.detectors.reasoning_channel import PRESENCE, SHAPE, ReasoningChannelDetector
from ekte.detectors.reasoning_effort import BILLING, EFFECT, ReasoningEffortDetector
from ekte.detectors.reasoning_probe import CONTROL_VALUE
from ekte.detectors.reasoning_support import CONTROL, LEVEL, ReasoningSupportDetector
from ekte.knowledge.schema import DEFAULT_EFFORT_PARAMS, KNOWN_EFFORTS
from ekte.models import DetectorResult, Severity, Status, TargetConfig
from ekte.runner import _fit_client
from tests._helpers import (
    REASONING_MODEL,
    MockServer,
    _get_path,
    reasoning_control,
    reasoning_profile,
)

pytestmark = pytest.mark.parametrize("reasoning_protocol", ["anthropic", "responses"])

ALL = list(KNOWN_EFFORTS)
SUPPORTED = {"low", "medium", "high"}


def _by(result: DetectorResult) -> dict[str, str | None]:
    return {(f.check or f.id): f.outcome for f in result.findings}


def _high(result: DetectorResult) -> list[str]:
    return [f.id for f in result.findings if f.severity == Severity.HIGH]


def _severity(result: DetectorResult, check: str) -> Severity | None:
    return next(f.severity for f in result.findings if (f.check or f.id) == check)


def _sent(server: MockServer) -> list:
    return [_get_path(b, server.effort_path) for b in server.requests]


def _use(ctx: AuditContext, server: MockServer, **control) -> None:
    """Profile ``reasoning_control(**control)`` and the honest relay for it."""
    rc = reasoning_control(**control)
    ctx.profile = reasoning_profile(rc)
    _fit_client(ctx.client, ctx.profile)
    server.reasoning_efforts = list(rc.efforts)
    server.reasoning_visible = rc.visible


async def _with_baseline(ctx: AuditContext, base: MockServer, detector) -> DetectorResult:
    target = TargetConfig(name="base", kind="baseline", base_url="http://base.test/v1",
                          api_key="sk-base", model=REASONING_MODEL, api=base.protocol)
    async with make_client(target, transport=base.transport) as client:
        _fit_client(client, ctx.profile)
        ctx.baseline, ctx.baseline_client = target, client
        return await detector.run(ctx)


# --------------------------------------------------------------------------- #
# reasoning_support
# --------------------------------------------------------------------------- #
def _levels(result: DetectorResult) -> dict[str, str]:
    return {f.subject: f.outcome for f in result.findings if f.check == LEVEL}  # type: ignore[misc]


async def test_support_honest_relay_passes(reasoning_audit_context, reasoning_server):
    result = await ReasoningSupportDetector().run(reasoning_audit_context)
    assert _by(result)[CONTROL] == "validated"
    assert _levels(result) == {lv: "accepted" if lv in SUPPORTED else "refused" for lv in ALL}
    assert result.score == 100.0 and result.status == Status.PASS
    protocol = reasoning_server.protocol
    assert result.evidence["protocol"] == protocol
    assert result.evidence["param_path"] == DEFAULT_EFFORT_PARAMS[protocol]
    assert _sent(reasoning_server)[0] == CONTROL_VALUE
    assert sorted(_sent(reasoning_server)) == sorted([CONTROL_VALUE, *ALL])


async def test_support_an_accepted_unsupported_level_is_high(
    reasoning_audit_context, reasoning_server, reasoning_protocol
):
    # HIGH needs the vendor's native protocol (#364): a Claude profile on
    # Anthropic Messages, an OpenAI profile on the Responses API.
    if reasoning_protocol == "anthropic":
        reasoning_audit_context.profile = reasoning_profile(
            provider="anthropic", tool_format="anthropic_tool_use"
        )
    reasoning_server.reasoning_efforts = ["low", "medium", "high", "max"]
    result = await ReasoningSupportDetector().run(reasoning_audit_context)
    assert result.evidence["native_protocol"] is True
    assert _levels(result)["max"] == "accepted_unsupported"
    assert _high(result) == ["reasoning_support.level.max"]
    assert _sent(reasoning_server).count("max") == 2  # reproduced
    assert result.status == Status.FAIL


async def test_support_a_supported_level_rejected_is_medium(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_efforts = ["low", "medium"]
    result = await ReasoningSupportDetector().run(reasoning_audit_context)
    assert _levels(result)["high"] == "rejected"
    finding = next(f for f in result.findings if f.subject == "high")
    assert finding.severity == Severity.MEDIUM and finding.status == Status.WARN
    assert reasoning_server.effort_path in (finding.evidence["error"] or "")


async def test_support_a_baseline_tells_a_dropping_relay(reasoning_audit_context, reasoning_server):
    reasoning_server.reasoning_efforts = ["low", "medium"]
    base = MockServer.for_reasoning(reasoning_control(), protocol=reasoning_server.protocol)
    result = await _with_baseline(reasoning_audit_context, base, ReasoningSupportDetector())
    assert _levels(result)["high"] == "dropped_by_relay"
    assert _sent(base) == ["high"]


async def test_support_a_stripping_relay_is_unverifiable_never_high(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.strip_effort = True
    result = await ReasoningSupportDetector().run(reasoning_audit_context)
    assert _by(result)[CONTROL] == "not_validated"
    assert {_levels(result)[lv] for lv in ALL if lv not in SUPPORTED} == {"unverifiable"}
    assert _high(result) == []


# --------------------------------------------------------------------------- #
# reasoning_channel
# --------------------------------------------------------------------------- #
async def _channel(ctx: AuditContext) -> DetectorResult:
    return await ReasoningChannelDetector().run(ctx)


@pytest.mark.parametrize("visible", ["none", "summary", "raw"])
async def test_channel_honest_relay_passes(reasoning_audit_context, reasoning_server, visible):
    _use(reasoning_audit_context, reasoning_server, visible=visible)
    result = await _channel(reasoning_audit_context)
    assert (_by(result)[PRESENCE], _by(result)[SHAPE]) == ("present", "matches")
    assert result.status == Status.PASS
    assert [_get_path(b, reasoning_server.effort_path) for b in reasoning_server.requests] == [
        "high", "high"]


async def test_channel_collapse_is_high(reasoning_audit_context, reasoning_server):
    reasoning_server.reasoning_collapse = True
    result = await _channel(reasoning_audit_context)
    assert _by(result)[PRESENCE] == "absent"
    assert _high(result) == [PRESENCE]
    assert result.status == Status.FAIL


async def test_channel_collapse_against_a_reasoning_baseline_is_still_high(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_collapse = True
    base = MockServer.for_reasoning(reasoning_control(), protocol=reasoning_server.protocol)
    result = await _with_baseline(reasoning_audit_context, base, ReasoningChannelDetector())
    assert _by(result)[PRESENCE] == "absent" and _high(result) == [PRESENCE]


@pytest.mark.parametrize("visible", ["none", "summary", "raw"])
async def test_channel_encrypted_only_reasoning_is_present_not_a_collapse(
    reasoning_audit_context, reasoning_server, visible
):
    """Anthropic ``redacted_thinking`` only / a Responses reasoning item with
    only ``encrypted_content`` (and itemized reasoning tokens): reasoning is
    present, and an encrypted form is no unexpected reasoning text (before
    #358 a ``redacted_thinking`` block against ``visible: none`` was a HIGH
    ``unexpected_text``)."""
    _use(reasoning_audit_context, reasoning_server, visible=visible)
    reasoning_server.reasoning_visible = "redacted"
    result = await _channel(reasoning_audit_context)
    assert _by(result)[PRESENCE] == "present"
    assert _high(result) == []
    sample = next(f for f in result.findings if f.id == PRESENCE).evidence["samples"][0]
    assert sample["reasoning_chars"] == 0 and sample["shows_reasoning"] is True
    if reasoning_server.protocol == "anthropic":
        assert sample["reasoning_kinds"] == ["redacted_thinking"]
    else:
        assert sample["reasoning_kinds"] == [] and sample["reasoning_tokens"] == 1500
    # Anthropic returns the reasoning in its native encrypted block: never
    # stripped. The Responses client sees no reasoning channel in an
    # encrypted-only item, so expected text that is missing stays "stripped"
    # (LOW, never HIGH).
    if visible != "none" and reasoning_server.protocol == "responses":
        assert _by(result)[SHAPE] == "stripped"
        assert _severity(result, SHAPE) == Severity.LOW
    else:
        assert _by(result)[SHAPE] == "matches"


async def test_channel_encrypted_only_with_little_reasoning_is_still_present(
    reasoning_audit_context, reasoning_server
):
    """Even when the hidden output is too small for the output-token rule, the
    encrypted block (Anthropic) or the itemized tokens (Responses) keep it
    from reading as a collapse."""
    reasoning_server.reasoning_visible = "redacted"
    reasoning_server.reasoning_tokens_by_effort = {"low": 5, "medium": 5, "high": 5}
    result = await _channel(reasoning_audit_context)
    assert _by(result)[PRESENCE] == "present" and _high(result) == []


async def test_channel_raw_text_where_the_native_api_returns_none_is_high(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_visible = "raw"  # profile: visible none
    result = await _channel(reasoning_audit_context)
    assert (_by(result)[PRESENCE], _by(result)[SHAPE]) == ("present", "unexpected_text")
    assert _high(result) == [SHAPE]


async def test_channel_stripped_text_is_low(reasoning_audit_context, reasoning_server):
    _use(reasoning_audit_context, reasoning_server, visible="summary")
    reasoning_server.reasoning_visible = "none"
    result = await _channel(reasoning_audit_context)
    assert (_by(result)[PRESENCE], _by(result)[SHAPE]) == ("present", "stripped")
    assert _severity(result, SHAPE) == Severity.LOW and _high(result) == []


# --------------------------------------------------------------------------- #
# reasoning_effort
# --------------------------------------------------------------------------- #
async def _effort(ctx: AuditContext) -> DetectorResult:
    return await ReasoningEffortDetector().run(ctx)


async def test_effort_honest_relay_scales(reasoning_audit_context, reasoning_server):
    result = await _effort(reasoning_audit_context)
    keys = _by(result)
    assert keys[EFFECT] == "scales"
    # Anthropic itemizes no reasoning tokens: no billing evidence
    billing = "not_assessed" if reasoning_server.protocol == "anthropic" else "consistent"
    assert keys[BILLING] == billing
    assert [e["effort_sent"] for e in reasoning_server.reasoning_log] == [
        "low", "high", "low", "high"]
    high = next(f for f in result.findings if (f.check or f.id) == EFFECT).evidence[
        "per_level"][1]
    source = "estimated" if reasoning_server.protocol == "anthropic" else "reported"
    assert {s["source"] for s in high["samples"]} == {source}
    assert high["median_latency_ms"] == pytest.approx(3000, abs=50)


@pytest.mark.parametrize("knob", [{"strip_effort": True}, {"pin_effort": "medium"}])
async def test_effort_dropped_or_pinned_is_flat_medium(
    reasoning_audit_context, reasoning_server, knob
):
    for name, value in knob.items():
        setattr(reasoning_server, name, value)
    result = await _effort(reasoning_audit_context)
    assert _by(result)[EFFECT] == "flat"
    assert _severity(result, EFFECT) == Severity.MEDIUM
    assert result.status == Status.FAIL


async def test_effort_ignored_against_a_scaling_baseline(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.pin_effort = "low"
    base = MockServer.for_reasoning(reasoning_control(), protocol=reasoning_server.protocol)
    result = await _with_baseline(reasoning_audit_context, base, ReasoningEffortDetector())
    assert _by(result)[EFFECT] == "ignored_by_relay"
    assert _severity(result, EFFECT) == Severity.MEDIUM


async def test_effort_phantom_tokens(reasoning_audit_context, reasoning_server):
    reasoning_server.phantom_reasoning_tokens = {"high": 40000}
    result = await _effort(reasoning_audit_context)
    if reasoning_server.protocol == "responses":
        assert _by(result)[BILLING] == "phantom"
        assert _severity(result, BILLING) == Severity.MEDIUM
    else:
        # padded output_tokens without itemized reasoning: no billing verdict
        assert _by(result)[BILLING] == "not_assessed"


async def test_effort_with_encrypted_reasoning_still_scales(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_visible = "redacted"
    result = await _effort(reasoning_audit_context)
    assert _by(result)[EFFECT] == "scales"
