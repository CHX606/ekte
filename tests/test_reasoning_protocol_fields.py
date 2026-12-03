"""Protocol-specific request fields of the reasoning probes (#369).

``reasoning_control.extra`` belongs to the vendor's own protocol: an
Anthropic profile probed over Chat Completions (a translation layer) must not
send Anthropic's ``thinking``. The output limit goes out as
``max_completion_tokens`` only where the model is known to refuse
``max_tokens`` (OpenAI's reasoning models); any other chat vendor gets
``max_tokens``. A strict relay that rejects unknown fields then still passes
an honest audit.
"""

from __future__ import annotations

from typing import Any

import pytest

from ekte.clients import make_client
from ekte.config import AuditOptions
from ekte.context import AuditContext
from ekte.detectors.reasoning_channel import ReasoningChannelDetector
from ekte.detectors.reasoning_effort import ReasoningEffortDetector
from ekte.detectors.reasoning_probe import output_limit
from ekte.detectors.reasoning_support import ReasoningSupportDetector
from ekte.knowledge.schema import ResolvedProfile
from ekte.models import Status, TargetConfig
from ekte.runner import _fit_client
from tests._helpers import (
    BASE_URL,
    REASONING_MODEL,
    MockServer,
    reasoning_control,
    reasoning_profile,
)

DETECTORS = [ReasoningSupportDetector, ReasoningEffortDetector, ReasoningChannelDetector]

# The top-level fields a strict Chat Completions schema knows (no
# max_completion_tokens: an older or non-OpenAI vendor).
STRICT_CHAT = {"model", "messages", "stream", "max_tokens", "temperature", "reasoning_effort"}


def _anthropic_profile() -> ResolvedProfile:
    """A Claude-like profile: native protocol Anthropic Messages, adaptive
    thinking sent with every effort request."""
    rc = reasoning_control(extra={"thinking": {"type": "adaptive"}})
    return reasoning_profile(rc, provider="anthropic", tool_format="anthropic_tool_use")


def _deepseek_profile(extra: dict[str, Any] | None = None) -> ResolvedProfile:
    """A non-OpenAI vendor whose own API is Chat Completions."""
    rc = reasoning_control(extra=extra or {})
    return reasoning_profile(rc, provider="deepseek", tool_format="openai_function")


async def _audit(server: MockServer, profile: ResolvedProfile, knowledge_base) -> list[Any]:
    target = TargetConfig(name="target", kind="target", base_url=BASE_URL, api_key="sk-x",
                          model=REASONING_MODEL,
                          api="auto" if server.protocol == "openai" else server.protocol)
    results = []
    async with make_client(target, transport=server.transport) as client:
        _fit_client(client, profile)
        for det in DETECTORS:
            ctx = AuditContext(target=target, client=client, kb=knowledge_base,
                               options=AuditOptions(suite="deep"), profile=profile)
            results.append(await det().run(ctx))
    return results


def _server(protocol: str = "openai", **knobs: Any) -> MockServer:
    return MockServer.for_reasoning(reasoning_control(), protocol=protocol, **knobs)


@pytest.fixture(autouse=True)
def _clock(virtual_clock):
    """Thinking time on the virtual clock (reasoning_effort reads latency)."""


def test_output_limit_field():
    assert output_limit(True, {"max_tokens"}, 64) == (None, {"max_completion_tokens": 64})
    assert output_limit(True, set(), 64) == (64, {})
    # both names refused: the standard one, the 4xx then says what is wrong
    assert output_limit(True, {"max_tokens", "max_completion_tokens"}, 64) == (64, {})
    # other protocols name their own field from max_tokens
    assert output_limit(False, {"max_tokens"}, 64) == (64, {})


def test_extra_goes_only_to_the_native_protocol():
    assert _anthropic_profile().native_protocols() == frozenset({"anthropic"})
    assert _deepseek_profile().native_protocols() == frozenset({"openai"})


async def test_anthropic_profile_over_chat_sends_no_anthropic_fields(knowledge_base):
    server = _server(known_fields=STRICT_CHAT)
    results = await _audit(server, _anthropic_profile(), knowledge_base)
    assert server.requests
    for body in server.requests:
        assert "thinking" not in body and "output_config" not in body
        assert "max_completion_tokens" not in body and body["max_tokens"] > 0
    for r in results:
        assert r.status == Status.PASS, (r.name, r.status, [(f.title, f.status) for f in r.findings])


async def test_anthropic_profile_on_its_own_protocol_keeps_thinking(knowledge_base):
    server = _server("anthropic")
    await _audit(server, _anthropic_profile(), knowledge_base)
    assert server.requests
    for body in server.requests:
        assert body["thinking"] == {"type": "adaptive"}
        assert "max_completion_tokens" not in body and body["max_tokens"] > 0


async def test_non_openai_chat_vendor_gets_max_tokens(knowledge_base):
    server = _server(known_fields=STRICT_CHAT | {"thinking"})
    results = await _audit(server, _deepseek_profile({"thinking": {"type": "enabled"}}),
                           knowledge_base)
    assert server.requests
    for body in server.requests:
        assert body["max_tokens"] > 0 and "max_completion_tokens" not in body
        assert body["thinking"] == {"type": "enabled"}  # its own protocol: extra stays
    for r in results:
        assert r.status == Status.PASS, (r.name, r.status, [(f.title, f.status) for f in r.findings])


async def test_openai_reasoning_model_keeps_max_completion_tokens(knowledge_base):
    server = _server(known_fields=(STRICT_CHAT - {"max_tokens"}) | {"max_completion_tokens"})
    results = await _audit(server, reasoning_profile(), knowledge_base)
    for body in server.requests:
        assert body["max_completion_tokens"] > 0 and "max_tokens" not in body
    for r in results:
        assert r.status == Status.PASS, (r.name, r.status, [(f.title, f.status) for f in r.findings])


@pytest.mark.parametrize("profile", ["anthropic", "deepseek"])
async def test_strict_relay_reject_is_not_hidden(profile, knowledge_base):
    """The strict mock really rejects: a field outside its schema gets a 422,
    so the passing audits above prove no unknown field was sent."""
    server = _server(known_fields={"model", "messages"})
    prof = _anthropic_profile() if profile == "anthropic" else _deepseek_profile()
    results = await _audit(server, prof, knowledge_base)
    assert all(r.status != Status.PASS for r in results)
