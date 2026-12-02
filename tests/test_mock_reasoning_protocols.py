"""The MockServer reasoning knobs on every wire protocol (#358).

The knob engine is shared; these tests send the same requests through the
Chat Completions, Anthropic Messages and Responses clients and check what each
client sees: status, reasoning tokens, reasoning channel and latency. Chat-only
details stay in ``tests/test_mock_reasoning.py``.
"""

from __future__ import annotations

import pytest

from ekte.clients import make_client
from ekte.detectors.reasoning_probe import shows_reasoning
from ekte.knowledge.schema import DEFAULT_EFFORT_PARAMS
from ekte.models import CompletionOutcome, RequestSpec, TargetConfig
from ekte.perf.recorder import usage_tokens
from ekte.runner import _fit_client
from tests._helpers import (
    BASE_URL,
    DEFAULT_REASONING_TOKENS,
    REASONING_MODEL,
    REASONING_SUMMARY,
    MockServer,
    _get_path,
    reasoning_control,
    reasoning_profile,
)

PROTOCOLS = ["openai", "anthropic", "responses"]
pytestmark = pytest.mark.parametrize("reasoning_protocol", PROTOCOLS)

MS = 2.0  # the honest default reasoning_ms_per_token
# The channel reasoning text arrives on, per protocol and visible form.
CHANNEL = {
    ("openai", "raw"): ["reasoning_content"],
    ("openai", "summary"): ["reasoning_content"],
    ("anthropic", "raw"): ["thinking"],
    ("anthropic", "summary"): ["thinking"],
    ("responses", "raw"): ["reasoning_text"],
    ("responses", "summary"): ["reasoning_summary"],
}


async def _ask(
    mock: MockServer, effort: str | None = None, *, stream: bool = False,
    model: str = REASONING_MODEL, profile=None,
) -> CompletionOutcome:
    target = TargetConfig(name="t", kind="target", base_url=BASE_URL, model=model,
                          api=mock.protocol, api_key="sk-x")
    async with make_client(target, transport=mock.transport) as client:
        if profile is None and mock.reasoning_efforts:
            profile = reasoning_profile()
        _fit_client(client, profile)
        spec = RequestSpec(
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            max_tokens=64,
            stream=stream,
            reasoning_effort=effort,
            exact_params=True,
            reasoning_retry=False,
        )
        return await client.complete(spec)


def _itemized(out: CompletionOutcome) -> int | None:
    return usage_tokens(out.usage)["reasoning"]


def _reasoning(out: CompletionOutcome) -> int:
    """Reasoning tokens as the client sees them: itemized, else (Anthropic)
    the output tokens above the visible answer (one token per mock word)."""
    itemized = _itemized(out)
    if itemized is not None:
        return itemized
    output = usage_tokens(out.usage)["output"]
    assert output is not None
    return output - max(1, len((out.content or "").split()))


def _sent(mock: MockServer) -> object:
    return _get_path(mock.requests[-1], mock.effort_path)


def _ms(out: CompletionOutcome) -> float:
    assert out.duration_ms is not None
    return out.duration_ms


# --------------------------------------------------------------------------- #
# defaults and wiring
# --------------------------------------------------------------------------- #
async def test_the_default_mock_ignores_the_effort(virtual_clock, reasoning_protocol):
    mock = MockServer(protocol=reasoning_protocol)
    out = await _ask(mock, "definitely-not-a-level", model="gpt-4o")
    assert out.ok and out.content
    assert _itemized(out) is None and _reasoning(out) == 0
    assert out.reasoning_chars == 0 and out.reasoning_kinds == []
    assert mock.reasoning_log[-1]["level"] is None
    assert not shows_reasoning(out)


def test_the_effort_path_defaults_to_the_protocols(reasoning_protocol, reasoning_server):
    assert MockServer(protocol=reasoning_protocol).effort_path == (
        DEFAULT_EFFORT_PARAMS[reasoning_protocol])
    assert reasoning_server.effort_path == DEFAULT_EFFORT_PARAMS[reasoning_protocol]
    assert reasoning_server.protocol == reasoning_protocol


async def test_only_the_protocols_endpoint_is_served(reasoning_server):
    other = next(p for p in PROTOCOLS if p != reasoning_server.protocol)
    target = TargetConfig(name="t", kind="target", base_url=BASE_URL, model=REASONING_MODEL,
                          api=other, api_key="sk-x")
    async with make_client(target, transport=reasoning_server.transport) as client:
        out = await client.complete(RequestSpec(messages=[{"role": "user", "content": "hi"}]))
    assert out.status_code == 404 and reasoning_server.requests == []


def test_an_unknown_protocol_is_refused(reasoning_protocol):
    with pytest.raises(ValueError, match="unknown protocol"):
        MockServer(protocol=f"{reasoning_protocol}-x")


# --------------------------------------------------------------------------- #
# reasoning_efforts / reasoning_default / reasoning_tokens_by_effort
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("effort", ["low", "high"])
async def test_an_accepted_level_reasons_and_takes_time(reasoning_server, effort, stream):
    out = await _ask(reasoning_server, effort, stream=stream)
    tokens = DEFAULT_REASONING_TOKENS[effort]
    assert out.ok and out.status_code == 200
    assert _reasoning(out) == tokens
    assert (_itemized(out) is None) is (reasoning_server.protocol == "anthropic")
    assert _sent(reasoning_server) == effort
    assert reasoning_server.reasoning_log[-1]["level"] == effort
    assert tokens * MS <= _ms(out) < tokens * MS + 1000
    if stream:
        assert out.ttft_ms is not None and out.ttft_ms >= tokens * MS
    assert shows_reasoning(out)


@pytest.mark.parametrize("stream", [False, True])
async def test_a_refused_level_gets_a_400_naming_the_parameter(reasoning_server, stream):
    out = await _ask(reasoning_server, "xhigh", stream=stream)
    assert not out.ok and out.status_code == 400
    assert reasoning_server.effort_path in (out.error_message or "")
    assert reasoning_server.reasoning_log == []


async def test_a_request_without_the_parameter_gets_the_default_level(reasoning_server):
    out = await _ask(reasoning_server, None)
    assert _sent(reasoning_server) is None
    assert _reasoning(out) == DEFAULT_REASONING_TOKENS["medium"]
    reasoning_server.reasoning_default = "high"
    assert _reasoning(await _ask(reasoning_server, None)) == 1500


async def test_tokens_per_level_are_configurable(reasoning_server):
    reasoning_server.reasoning_tokens_by_effort = {"low": 100, "medium": 100, "high": 100}
    out = await _ask(reasoning_server, "high")
    assert _reasoning(out) == 100
    assert 100 * MS <= _ms(out) < 100 * MS + 1000


async def test_the_effort_path_follows_the_profile(virtual_clock, reasoning_protocol):
    rc = reasoning_control(params={reasoning_protocol: "custom.effort"})
    mock = MockServer.for_reasoning(rc, protocol=reasoning_protocol)
    assert mock.effort_path == "custom.effort"
    profile = reasoning_profile(rc)
    out = await _ask(mock, "high", profile=profile)
    assert mock.requests[-1]["custom"] == {"effort": "high"} and _reasoning(out) == 1500
    out = await _ask(mock, "bogus", profile=profile)
    assert out.status_code == 400 and "custom.effort" in (out.error_message or "")


# --------------------------------------------------------------------------- #
# reasoning_visible
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stream", [False, True])
async def test_visible_raw_returns_full_length_text(reasoning_server, stream):
    reasoning_server.reasoning_visible = "raw"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.reasoning_kinds == CHANNEL[(reasoning_server.protocol, "raw")]
    assert out.reasoning_chars > 1500 * 2  # one word per reasoning token
    assert _reasoning(out) == 1500
    if stream:
        assert out.first_reasoning_ms is not None and out.first_reasoning_ms >= 1500 * MS


@pytest.mark.parametrize("stream", [False, True])
async def test_visible_summary_returns_a_short_text(reasoning_server, stream):
    reasoning_server.reasoning_visible = "summary"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.reasoning_kinds == CHANNEL[(reasoning_server.protocol, "summary")]
    assert out.reasoning_chars == len(REASONING_SUMMARY)
    assert _reasoning(out) == 1500


@pytest.mark.parametrize("stream", [False, True])
async def test_visible_redacted_returns_no_text_but_still_shows_reasoning(
    reasoning_server, stream
):
    reasoning_server.reasoning_visible = "redacted"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.reasoning_chars == 0
    # Anthropic: a redacted_thinking block; Responses: an encrypted-only
    # reasoning item (no channel); Chat has no encrypted form.
    expected = ["redacted_thinking"] if reasoning_server.protocol == "anthropic" else []
    assert out.reasoning_kinds == expected
    assert _reasoning(out) == 1500
    assert shows_reasoning(out)


async def test_visible_none_returns_no_text_but_tokens(reasoning_server):
    out = await _ask(reasoning_server, "high")
    assert out.reasoning_chars == 0 and out.reasoning_kinds == []
    assert _reasoning(out) == 1500
    assert shows_reasoning(out)  # itemized, or (Anthropic) hidden output tokens


# --------------------------------------------------------------------------- #
# reasoning_ms_per_token
# --------------------------------------------------------------------------- #
async def test_ms_per_token_scales_the_thinking_time(reasoning_server):
    reasoning_server.reasoning_ms_per_token = 10.0
    out = await _ask(reasoning_server, "low")
    assert 2000 <= _ms(out) < 3000
    assert reasoning_server.reasoning_log[-1]["thinking_ms"] == 2000


# --------------------------------------------------------------------------- #
# relay tricks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("effort", ["low", "high", "bogus", None])
async def test_strip_effort_accepts_everything_and_serves_the_default(reasoning_server, effort):
    reasoning_server.strip_effort = True
    out = await _ask(reasoning_server, effort)
    assert out.ok and _reasoning(out) == 600
    assert 600 * MS <= _ms(out) < 600 * MS + 1000


@pytest.mark.parametrize("effort", ["low", "high", "bogus"])
async def test_pin_effort_rewrites_every_level(reasoning_server, effort):
    reasoning_server.pin_effort = "low"
    out = await _ask(reasoning_server, effort)
    assert out.ok and _reasoning(out) == 200
    assert reasoning_server.reasoning_log[-1] == {
        "effort_sent": effort, "level": "low", "reasoning_tokens": 200, "thinking_ms": 400.0}


@pytest.mark.parametrize("phantom", [4000, {"low": 4000}])
async def test_phantom_tokens_are_billed_without_time_or_text(reasoning_server, phantom):
    reasoning_server.phantom_reasoning_tokens = phantom
    reasoning_server.reasoning_visible = "raw"
    out = await _ask(reasoning_server, "low")
    assert _reasoning(out) == 4200
    assert 200 * MS <= _ms(out) < 200 * MS + 1000
    assert out.reasoning_chars < 4200 * 2  # text of 200 tokens only


@pytest.mark.parametrize("stream", [False, True])
async def test_collapse_serves_no_reasoning_but_still_validates(reasoning_server, stream):
    reasoning_server.reasoning_collapse = True
    reasoning_server.reasoning_visible = "raw"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.ok and _reasoning(out) == 0
    assert out.reasoning_chars == 0 and out.reasoning_kinds == []
    assert out.first_reasoning_ms is None and _ms(out) < 1000
    assert not shows_reasoning(out)
    refused = await _ask(reasoning_server, "xhigh", stream=stream)
    assert refused.status_code == 400


# --------------------------------------------------------------------------- #
# the shared fixtures
# --------------------------------------------------------------------------- #
async def test_reasoning_audit_context_uses_the_protocols_client(
    reasoning_audit_context, reasoning_server
):
    ctx = reasoning_audit_context
    assert ctx.client.effort_protocol == reasoning_server.protocol
    out = await ctx.client.complete(RequestSpec(
        messages=[{"role": "user", "content": "hi"}], max_tokens=16, reasoning_effort="high"))
    assert _reasoning(out) == 1500 and _ms(out) >= 1500 * MS
