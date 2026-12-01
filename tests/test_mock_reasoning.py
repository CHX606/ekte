"""The MockServer reasoning knobs (#342), tested on the mock itself.

Each knob: a request in, the expected status, usage, reasoning text and
latency out. The latency is simulated on the virtual clock
(``virtual_clock`` / ``reasoning_server`` fixtures), so nothing sleeps.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from ekte.clients import OpenAICompatibleClient
from ekte.models import CompletionOutcome, RequestSpec, TargetConfig
from ekte.runner import _fit_client
from tests._helpers import (
    BASE_URL,
    DEFAULT_REASONING_TOKENS,
    REASONING_MODEL,
    REASONING_SUMMARY,
    MockServer,
    reasoning_control,
    reasoning_profile,
)

MS = 2.0  # the honest default reasoning_ms_per_token


async def _ask(
    mock: MockServer, effort: str | None = None, *, stream: bool = False, model: str = REASONING_MODEL
) -> CompletionOutcome:
    target = TargetConfig(name="t", kind="target", base_url=BASE_URL, model=model)
    async with OpenAICompatibleClient(target, transport=mock.transport) as client:
        _fit_client(client, reasoning_profile() if mock.reasoning_efforts else None)
        spec = RequestSpec(
            messages=[{"role": "user", "content": "What is 2 + 2?"}],
            max_tokens=64,
            stream=stream,
            reasoning_effort=effort,
            exact_params=True,
            reasoning_retry=False,
        )
        return await client.complete(spec)


def _reasoning_tokens(out: CompletionOutcome) -> int | None:
    details = (out.usage or {}).get("completion_tokens_details")
    return None if details is None else details["reasoning_tokens"]


def _thinking_ms(out: CompletionOutcome) -> float:
    assert out.duration_ms is not None
    return out.duration_ms


# --------------------------------------------------------------------------- #
# defaults: an honest relay with a non-reasoning model
# --------------------------------------------------------------------------- #
async def test_the_default_mock_ignores_the_effort_and_reports_no_reasoning(virtual_clock):
    mock = MockServer()
    out = await _ask(mock, "definitely-not-a-level", model="gpt-4o")
    assert out.ok and out.status_code == 200
    assert "completion_tokens_details" not in (out.usage or {})
    assert out.reasoning_chars == 0 and out.reasoning_kinds == []
    assert mock.reasoning_log == [
        {"effort_sent": "definitely-not-a-level", "level": None, "reasoning_tokens": 0,
         "thinking_ms": 0.0}
    ]
    assert out.duration_ms is not None and out.duration_ms < 1000


def test_the_reasoning_knobs_default_to_an_honest_non_reasoning_model():
    mock = MockServer()
    assert mock.reasoning_efforts is None
    assert mock.reasoning_tokens_by_effort == DEFAULT_REASONING_TOKENS
    assert mock.reasoning_ms_per_token > 0
    assert (mock.strip_effort, mock.pin_effort, mock.phantom_reasoning_tokens,
            mock.reasoning_collapse) == (False, None, 0, False)


# --------------------------------------------------------------------------- #
# reasoning_efforts / reasoning_default / reasoning_tokens_by_effort
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
async def test_an_accepted_level_reasons_and_takes_time(reasoning_server, effort, stream):
    out = await _ask(reasoning_server, effort, stream=stream)
    tokens = DEFAULT_REASONING_TOKENS[effort]
    assert out.ok and out.status_code == 200
    assert _reasoning_tokens(out) == tokens
    assert out.usage is not None and out.usage["completion_tokens"] > tokens
    assert reasoning_server.requests[-1]["reasoning_effort"] == effort
    assert reasoning_server.reasoning_log[-1]["level"] == effort
    assert tokens * MS <= _thinking_ms(out) < tokens * MS + 1000
    if stream:
        assert out.ttft_ms is not None and out.ttft_ms >= tokens * MS


async def test_latency_rises_with_the_level(reasoning_server):
    times = [_thinking_ms(await _ask(reasoning_server, e)) for e in ("low", "medium", "high")]
    assert times == sorted(times)
    assert times[2] - times[0] == pytest.approx((1500 - 200) * MS, abs=200)


async def test_a_refused_level_gets_a_400_naming_the_parameter(reasoning_server):
    out = await _ask(reasoning_server, "xhigh")
    assert not out.ok and out.status_code == 400
    assert "reasoning_effort" in (out.error_message or "")
    assert reasoning_server.reasoning_log == []  # refused before any thinking


async def test_a_request_without_the_parameter_gets_the_default_level(reasoning_server):
    out = await _ask(reasoning_server, None)
    assert "reasoning_effort" not in reasoning_server.requests[-1]
    assert _reasoning_tokens(out) == DEFAULT_REASONING_TOKENS["medium"]
    reasoning_server.reasoning_default = "high"
    assert _reasoning_tokens(await _ask(reasoning_server, None)) == 1500


def test_the_default_level_falls_back_to_the_middle_level():
    mock = MockServer.for_reasoning(reasoning_control(efforts=["low", "high", "xhigh"]))
    assert mock.reasoning_default is None and mock._default_level() == "high"


async def test_tokens_per_level_are_configurable(reasoning_server):
    reasoning_server.reasoning_tokens_by_effort = {"low": 100, "medium": 100, "high": 100}
    out = await _ask(reasoning_server, "high")
    assert _reasoning_tokens(out) == 100
    assert 100 * MS <= _thinking_ms(out) < 100 * MS + 1000


async def test_the_effort_path_follows_the_profile(virtual_clock):
    mock = MockServer.for_reasoning(reasoning_control(params={"openai": "reasoning.effort"}))
    assert mock.reasoning_effort_param == "reasoning.effort"
    target = TargetConfig(name="t", kind="target", base_url=BASE_URL, model=REASONING_MODEL)
    async with OpenAICompatibleClient(target, transport=mock.transport) as client:
        client.effort_param = "reasoning.effort"
        out = await client.complete(RequestSpec(
            messages=[{"role": "user", "content": "hi"}], max_tokens=16,
            reasoning_effort="bogus", exact_params=True, reasoning_retry=False))
    assert out.status_code == 400 and "reasoning.effort" in (out.error_message or "")


# --------------------------------------------------------------------------- #
# reasoning_visible
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("stream", [False, True])
async def test_visible_raw_returns_full_length_text(reasoning_server, stream):
    reasoning_server.reasoning_visible = "raw"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.reasoning_kinds == ["reasoning_content"]
    assert out.reasoning_chars > 1500 * 2  # one word per reasoning token
    if stream:
        assert out.first_reasoning_ms is not None and out.first_reasoning_ms >= 1500 * MS


@pytest.mark.parametrize("stream", [False, True])
async def test_visible_summary_returns_a_short_text(reasoning_server, stream):
    reasoning_server.reasoning_visible = "summary"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.reasoning_kinds == ["reasoning_content"]
    assert out.reasoning_chars == len(REASONING_SUMMARY)


async def test_visible_none_returns_no_text_but_tokens(reasoning_server):
    out = await _ask(reasoning_server, "high")
    assert out.reasoning_chars == 0 and out.reasoning_kinds == []
    assert _reasoning_tokens(out) == 1500


# --------------------------------------------------------------------------- #
# reasoning_ms_per_token / the clock
# --------------------------------------------------------------------------- #
async def test_ms_per_token_scales_the_thinking_time(reasoning_server):
    reasoning_server.reasoning_ms_per_token = 10.0
    out = await _ask(reasoning_server, "low")
    assert 2000 <= _thinking_ms(out) < 3000
    assert reasoning_server.reasoning_log[-1]["thinking_ms"] == 2000


async def test_the_virtual_clock_does_not_sleep(reasoning_server):
    reasoning_server.reasoning_tokens_by_effort["high"] = 1_000_000  # 2000 s simulated
    started = time.perf_counter()
    out = await _ask(reasoning_server, "high")
    assert time.perf_counter() - started < 5
    assert _thinking_ms(out) >= 2_000_000


async def test_without_the_virtual_clock_the_time_is_slept_scaled_down():
    mock = MockServer.for_reasoning(reasoning_control())
    out = await _ask(mock, "high")  # 3000 ms simulated -> 3 ms slept
    assert 3 <= _thinking_ms(out) < 1000
    assert mock.reasoning_log[-1]["thinking_ms"] == 3000
    mock.real_time_scale = 0
    mock.reasoning_tokens_by_effort["high"] = 1_000_000  # would be 2 s slept
    assert _thinking_ms(await _ask(mock, "high")) < 1000


async def test_concurrent_requests_do_not_add_up_their_thinking(reasoning_server):
    import asyncio

    outs = await asyncio.gather(*(_ask(reasoning_server, "high") for _ in range(3)))
    for out in outs:
        assert _thinking_ms(out) < 1500 * MS + 1000


# --------------------------------------------------------------------------- #
# relay tricks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("effort", ["low", "high", "bogus", None])
async def test_strip_effort_accepts_everything_and_serves_the_default(reasoning_server, effort):
    reasoning_server.strip_effort = True
    out = await _ask(reasoning_server, effort)
    assert out.ok
    assert _reasoning_tokens(out) == 600
    assert 600 * MS <= _thinking_ms(out) < 600 * MS + 1000


@pytest.mark.parametrize("effort", ["low", "high", "bogus"])
async def test_pin_effort_rewrites_every_level(reasoning_server, effort):
    reasoning_server.pin_effort = "low"
    out = await _ask(reasoning_server, effort)
    assert out.ok
    assert _reasoning_tokens(out) == 200
    assert reasoning_server.reasoning_log[-1] == {
        "effort_sent": effort, "level": "low", "reasoning_tokens": 200, "thinking_ms": 400.0}


async def test_pin_effort_leaves_a_request_without_the_parameter_alone(reasoning_server):
    reasoning_server.pin_effort = "low"
    assert _reasoning_tokens(await _ask(reasoning_server, None)) == 600


async def test_phantom_tokens_are_billed_without_time_or_text(reasoning_server):
    reasoning_server.phantom_reasoning_tokens = 4000
    reasoning_server.reasoning_visible = "raw"
    out = await _ask(reasoning_server, "low")
    assert _reasoning_tokens(out) == 4200
    assert out.usage is not None and out.usage["completion_tokens"] > 4200
    assert 200 * MS <= _thinking_ms(out) < 200 * MS + 1000
    assert out.reasoning_chars < 4200 * 2  # text of 200 tokens only


async def test_phantom_tokens_on_a_non_reasoning_model_are_reported(virtual_clock):
    mock = MockServer(phantom_reasoning_tokens=500)
    out = await _ask(mock, None, model="gpt-4o")
    assert _reasoning_tokens(out) == 500
    assert _thinking_ms(out) < 1000


@pytest.mark.parametrize("stream", [False, True])
async def test_collapse_serves_no_reasoning_but_still_validates(reasoning_server, stream):
    reasoning_server.reasoning_collapse = True
    reasoning_server.reasoning_visible = "raw"
    out = await _ask(reasoning_server, "high", stream=stream)
    assert out.ok
    assert _reasoning_tokens(out) == 0
    assert out.reasoning_chars == 0 and out.first_reasoning_ms is None
    assert _thinking_ms(out) < 1000
    refused = await _ask(reasoning_server, "xhigh", stream=stream)
    assert refused.status_code == 400


# --------------------------------------------------------------------------- #
# helpers and fixtures
# --------------------------------------------------------------------------- #
def test_reasoning_profile_builds_a_resolved_reasoning_profile():
    profile = reasoning_profile(reasoning_control(efforts=["low", "high"], visible="raw"))
    assert profile.model.id == REASONING_MODEL and profile.model.reasoning
    rc = profile.model.reasoning_control
    assert rc is not None and rc.efforts == ["low", "high"] and rc.default is None
    bare = reasoning_profile(reasoning_control=None)
    assert bare.model.reasoning and bare.model.reasoning_control is None


def test_for_reasoning_follows_the_control():
    rc = reasoning_control(efforts=["minimal", "low"], default="low", visible="summary")
    mock = MockServer.for_reasoning(rc, pin_effort="minimal")
    assert (mock.reasoning_efforts, mock.reasoning_default, mock.reasoning_visible,
            mock.pin_effort, mock.served_model) == (
        ["minimal", "low"], "low", "summary", "minimal", REASONING_MODEL)


async def test_reasoning_audit_context_is_wired_to_the_server(
    reasoning_audit_context, reasoning_server
):
    ctx: Any = reasoning_audit_context
    assert ctx.profile.model.reasoning_control is not None
    out = await ctx.client.complete(RequestSpec(
        messages=[{"role": "user", "content": "hi"}], max_tokens=16, reasoning_effort="high"))
    assert _reasoning_tokens(out) == 1500
    assert _thinking_ms(out) >= 1500 * MS
    assert ctx.client.reasoning_room is True
