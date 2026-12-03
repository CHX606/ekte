"""Reasoning effort on the wire and reasoning output on the outcome (#341).

``RequestSpec.reasoning_effort`` is written to each protocol's body path (the
profile's ``reasoning_control`` path, else ``DEFAULT_EFFORT_PARAMS``) with the
profile's ``extra`` merged in; parameter adaptation never drops it. Every client
reports ``reasoning_chars`` / ``reasoning_kinds`` for stream and non-stream
responses.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ekte.clients import AnthropicClient, OpenAICompatibleClient, ResponsesClient
from ekte.clients.base import BaseHTTPClient
from ekte.clients.reasoning import REASONING_KINDS, apply_effort, merge_missing, set_path
from ekte.knowledge.schema import ModelProfile, ReasoningControl
from ekte.models import RequestSpec, TargetConfig
from ekte.runner import _fit_client
from tests._helpers import BASE_URL

MESSAGES = [{"role": "user", "content": "hi"}]


def _client(cls: type[BaseHTTPClient], handler=None) -> BaseHTTPClient:
    transport = httpx.MockTransport(handler) if handler else None
    return cls(TargetConfig(name="t", kind="target", base_url=BASE_URL, model="m"),
               transport=transport)


def _spec(**kw: Any) -> RequestSpec:
    return RequestSpec(messages=MESSAGES, max_tokens=16, **kw)


def _fit(client: BaseHTTPClient, *, native: bool = True, **control: Any) -> None:
    """Fit ``client`` to a profile with ``control``; ``native``: the client's
    protocol is the vendor's own (``extra`` is sent only there, #369)."""
    rc = ReasoningControl(**{"efforts": ["low", "high"], "visible": "summary", **control})
    model = ModelProfile(id="m", reasoning=True, reasoning_control=rc)
    protocols = frozenset({client.effort_protocol}) if native else frozenset()
    profile = SimpleNamespace(model=model, native_protocols=lambda: protocols)
    _fit_client(client, profile)  # type: ignore[arg-type]


# Bodies without any effort, per protocol (as sent before #341).
PLAIN = {
    OpenAICompatibleClient: {"model": "m", "messages": MESSAGES, "stream": False,
                             "temperature": 0.0, "max_tokens": 16},
    AnthropicClient: {"model": "m", "messages": MESSAGES, "max_tokens": 16, "stream": False,
                      "temperature": 0.0},
    ResponsesClient: {"model": "m", "input": MESSAGES, "max_output_tokens": 16,
                      "stream": False, "temperature": 0.0},
}
DEFAULT_EFFORT = {
    OpenAICompatibleClient: {"reasoning_effort": "high"},
    AnthropicClient: {"output_config": {"effort": "high"}},
    ResponsesClient: {"reasoning": {"effort": "high"}},
}
PROTOCOL = {OpenAICompatibleClient: "openai", AnthropicClient: "anthropic",
            ResponsesClient: "responses"}
CLIENTS = list(PLAIN)


# --------------------------------------------------------------------------- #
# Request bodies
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", CLIENTS)
def test_no_effort_sends_nothing(cls):
    client = _client(cls)
    _fit(client, extra={"thinking": {"type": "adaptive"}})
    assert client._build_body(_spec()) == PLAIN[cls]


@pytest.mark.parametrize("cls", CLIENTS)
def test_default_path(cls):
    body = _client(cls)._build_body(_spec(reasoning_effort="high"))
    assert body == {**PLAIN[cls], **DEFAULT_EFFORT[cls]}


@pytest.mark.parametrize("cls", CLIENTS)
def test_profile_path_overrides_the_default(cls):
    client = _client(cls)
    _fit(client, params={PROTOCOL[cls]: "effort_level"})
    body = client._build_body(_spec(reasoning_effort="high"))
    assert body == {**PLAIN[cls], "effort_level": "high"}


@pytest.mark.parametrize("cls", CLIENTS)
def test_a_profile_without_override_keeps_the_default_path(cls):
    client = _client(cls)
    _fit(client, params={p: "other" for p in PROTOCOL.values() if p != PROTOCOL[cls]})
    body = client._build_body(_spec(reasoning_effort="high"))
    assert body == {**PLAIN[cls], **DEFAULT_EFFORT[cls]}


@pytest.mark.parametrize("cls", CLIENTS)
def test_nested_path_merges_with_an_existing_object(cls):
    client = _client(cls)
    _fit(client, params={PROTOCOL[cls]: "reasoning.effort"})
    shared = {"summary": "auto"}
    spec = _spec(reasoning_effort="high", extra_body={"reasoning": shared})
    body = client._build_body(spec)
    assert body == {**PLAIN[cls], "reasoning": {"summary": "auto", "effort": "high"}}
    assert shared == {"summary": "auto"}  # the spec's own object is not mutated


@pytest.mark.parametrize("cls", CLIENTS)
def test_extra_is_merged_into_effort_requests_only(cls):
    client = _client(cls)
    _fit(client, extra={"thinking": {"type": "enabled", "budget_tokens": 1024}})
    body = client._build_body(_spec(reasoning_effort="high"))
    assert body == {**PLAIN[cls], **DEFAULT_EFFORT[cls],
                    "thinking": {"type": "enabled", "budget_tokens": 1024}}
    assert client._build_body(_spec()) == PLAIN[cls]


@pytest.mark.parametrize("cls", CLIENTS)
def test_extra_stays_off_a_foreign_protocol(cls):
    """``extra`` belongs to the vendor's own protocol: over another one (a
    translation layer) the effort goes out alone (#369)."""
    client = _client(cls)
    _fit(client, native=False, extra={"thinking": {"type": "adaptive"}})
    assert client.effort_extra == {}
    body = client._build_body(_spec(reasoning_effort="high"))
    assert body == {**PLAIN[cls], **DEFAULT_EFFORT[cls]}


def test_the_requests_own_extra_body_wins_over_extra():
    client = _client(AnthropicClient)
    _fit(client, extra={"thinking": {"type": "enabled", "budget_tokens": 1024}})
    spec = _spec(reasoning_effort="low", extra_body={"thinking": {"type": "adaptive"}})
    body = client._build_body(spec)
    assert body["thinking"] == {"type": "adaptive", "budget_tokens": 1024}
    assert body["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("cls", CLIENTS)
async def test_the_effort_goes_out_on_the_wire(cls):
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "nope"}})

    async with _client(cls, handler) as client:
        await client.complete(_spec(reasoning_effort="high"))
    assert sent == [{**PLAIN[cls], **DEFAULT_EFFORT[cls]}]


def test_runner_seeds_protocol_default_without_a_profile():
    client = _client(ResponsesClient)
    client.effort_param, client.effort_extra = "x", {"y": 1}
    _fit_client(client, None)
    assert (client.effort_param, client.effort_extra) == ("reasoning.effort", {})


def test_path_helpers():
    body: dict[str, Any] = {"a": 1}
    set_path(body, "a.b.c", "v")  # a non-object in the way is replaced
    assert body == {"a": {"b": {"c": "v"}}}
    body = {"t": {"x": 1}}
    merge_missing(body, {"t": {"x": 2, "y": 3}, "u": [1]})
    assert body == {"t": {"x": 1, "y": 3}, "u": [1]}
    assert apply_effort({"k": 1}, None, "e", {"z": 1}) == {"k": 1}


# --------------------------------------------------------------------------- #
# The effort parameter is never adapted away
# --------------------------------------------------------------------------- #
def _rejecting(names: list[str], param: str | None, sent: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        named = [n for n in names if n in body]
        if named:
            msg = "; ".join(f"Unsupported parameter: '{n}' is not supported with this model."
                            for n in named)
            return httpx.Response(400, json={"error": {"message": msg, "param": param}})
        return httpx.Response(200, json={
            "model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        })
    return handler


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("param", ["reasoning_effort", None])
async def test_a_4xx_naming_the_effort_parameter_is_not_repeated_without_it(exact, param):
    sent: list[dict] = []
    async with _client(OpenAICompatibleClient,
                       _rejecting(["reasoning_effort"], param, sent)) as client:
        out = await client.complete(_spec(reasoning_effort="high", exact_params=exact))
    assert out.status_code == 400
    assert len(sent) == 1 and sent[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in client.unsupported_params


async def test_a_profile_path_on_a_sampling_name_is_still_never_dropped():
    # Even a top-level key the client could otherwise adapt (here ``top_p``)
    # stays when it carries the effort level.
    sent: list[dict] = []
    client = _client(OpenAICompatibleClient, _rejecting(["top_p"], None, sent))
    _fit(client, params={"openai": "top_p"})
    async with client:
        out = await client.complete(_spec(reasoning_effort="high"))
    assert out.status_code == 400 and len(sent) == 1


async def test_other_parameters_are_still_adapted_but_the_effort_stays():
    sent: list[dict] = []
    handler = _rejecting(["reasoning_effort", "temperature"], None, sent)
    async with _client(OpenAICompatibleClient, handler) as client:
        await client.complete(_spec(reasoning_effort="high"))
    # temperature is learned and dropped once; the effort goes out both times
    assert [b.get("temperature") for b in sent] == [0.0, None]
    assert all(b["reasoning_effort"] == "high" for b in sent)


async def test_exact_params_adapts_nothing_with_an_effort():
    sent: list[dict] = []
    handler = _rejecting(["reasoning_effort", "temperature"], None, sent)
    async with _client(OpenAICompatibleClient, handler) as client:
        await client.complete(_spec(reasoning_effort="high", exact_params=True))
    assert len(sent) == 1 and not client.unsupported_params


# --------------------------------------------------------------------------- #
# Reasoning output: recorded sample bodies
# --------------------------------------------------------------------------- #
def _sse(events: list[Any], done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def _serve(payload: Any, *, stream: bool):
    def handler(request: httpx.Request) -> httpx.Response:
        if stream:
            return httpx.Response(200, content=payload,
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=payload)
    return handler


async def _outcome(cls, payload: Any, *, stream: bool):
    async with _client(cls, _serve(payload, stream=stream)) as client:
        out = await client.complete(_spec(stream=stream))
    assert out.ok, out.error_message
    return out


CHAT_PLAIN = {"model": "m", "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": "4"}}]}
CHAT_RC = {"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {
    "role": "assistant", "content": "4", "reasoning_content": "2+2 is four."}}]}
CHAT_BOTH = {"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {
    "role": "assistant", "content": "4", "reasoning_content": "2+2 is four.",
    "reasoning": "2+2 is four."}}]}
CHAT_R = {"model": "m", "choices": [{"index": 0, "finish_reason": "stop", "message": {
    "role": "assistant", "content": "4", "reasoning": "Add them."}}]}


@pytest.mark.parametrize(("payload", "chars", "kinds"), [
    (CHAT_PLAIN, 0, []),
    (CHAT_RC, 12, ["reasoning_content"]),
    (CHAT_R, 9, ["reasoning"]),
    (CHAT_BOTH, 12, ["reasoning_content", "reasoning"]),  # one text, counted once
])
async def test_chat_nonstream(payload, chars, kinds):
    out = await _outcome(OpenAICompatibleClient, payload, stream=False)
    assert (out.reasoning_chars, out.reasoning_kinds) == (chars, kinds)


def _chat_chunk(delta: dict, finish: str | None = None) -> dict:
    return {"model": "m", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@pytest.mark.parametrize(("deltas", "chars", "kinds"), [
    ([{"content": "4"}], 0, []),
    ([{"reasoning_content": "2+2 "}, {"reasoning_content": "is four."}, {"content": "4"}],
     12, ["reasoning_content"]),
    ([{"reasoning": "Add"}, {"reasoning": " them."}, {"reasoning": ""}, {"content": "4"}],
     9, ["reasoning"]),
])
async def test_chat_stream(deltas, chars, kinds):
    events = [_chat_chunk(d) for d in deltas] + [_chat_chunk({}, "stop")]
    out = await _outcome(OpenAICompatibleClient, _sse(events), stream=True)
    assert (out.reasoning_chars, out.reasoning_kinds) == (chars, kinds)
    assert (out.first_reasoning_ms is not None) == bool(chars)


def _anthropic(blocks: list[dict]) -> dict:
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": blocks, "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 9}}


TEXT = {"type": "text", "text": "4"}
THINKING = {"type": "thinking", "thinking": "2+2 is four.", "signature": "sig"}
REDACTED = {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix"}


@pytest.mark.parametrize(("blocks", "chars", "kinds"), [
    ([TEXT], 0, []),
    ([THINKING, TEXT], 12, ["thinking"]),
    ([REDACTED, TEXT], 0, ["redacted_thinking"]),
    ([THINKING, REDACTED, TEXT], 12, ["thinking", "redacted_thinking"]),
    ([{"type": "thinking", "thinking": "", "signature": "s"}, TEXT], 0, ["thinking"]),
])
async def test_anthropic_nonstream(blocks, chars, kinds):
    out = await _outcome(AnthropicClient, _anthropic(blocks), stream=False)
    assert (out.reasoning_chars, out.reasoning_kinds) == (chars, kinds)
    assert out.content == "4"


def _anthropic_stream(blocks: list[tuple[dict, list[dict]]]) -> bytes:
    events: list[dict] = [{"type": "message_start", "message": {
        "id": "msg_1", "model": "m", "usage": {"input_tokens": 5, "output_tokens": 1}}}]
    for i, (start, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    events += [{"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 9}}, {"type": "message_stop"}]
    return _sse(events, done=False)


TEXT_STREAM = ({"type": "text", "text": ""}, [{"type": "text_delta", "text": "4"}])
THINKING_STREAM = ({"type": "thinking", "thinking": ""}, [
    {"type": "thinking_delta", "thinking": "2+2 "},
    {"type": "thinking_delta", "thinking": "is four."},
    {"type": "signature_delta", "signature": "sig"}])
REDACTED_STREAM = (REDACTED, [])


@pytest.mark.parametrize(("blocks", "chars", "kinds"), [
    ([TEXT_STREAM], 0, []),
    ([THINKING_STREAM, TEXT_STREAM], 12, ["thinking"]),
    ([REDACTED_STREAM, TEXT_STREAM], 0, ["redacted_thinking"]),
])
async def test_anthropic_stream(blocks, chars, kinds):
    out = await _outcome(AnthropicClient, _anthropic_stream(blocks), stream=True)
    assert (out.reasoning_chars, out.reasoning_kinds) == (chars, kinds)
    assert out.content == "4"


MESSAGE_ITEM = {"type": "message", "id": "msg_1", "role": "assistant",
                "content": [{"type": "output_text", "text": "4"}]}
REASONING_ITEM = {"type": "reasoning", "id": "rs_1",
                  "summary": [{"type": "summary_text", "text": "Adding."}],
                  "content": [{"type": "reasoning_text", "text": "2+2 is four."}]}
SUMMARY_ONLY = {"type": "reasoning", "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "Adding."}]}
ENCRYPTED_ONLY = {"type": "reasoning", "id": "rs_1", "summary": [],
                  "encrypted_content": "gAAAA"}


def _response(output: list[dict]) -> dict:
    return {"id": "resp_1", "object": "response", "status": "completed", "model": "m",
            "output": output, "usage": {"input_tokens": 5, "output_tokens": 9}}


@pytest.mark.parametrize(("output", "chars", "kinds"), [
    ([MESSAGE_ITEM], 0, []),
    ([ENCRYPTED_ONLY, MESSAGE_ITEM], 0, []),
    ([SUMMARY_ONLY, MESSAGE_ITEM], 7, ["reasoning_summary"]),
    ([REASONING_ITEM, MESSAGE_ITEM], 19, ["reasoning_summary", "reasoning_text"]),
])
async def test_responses_nonstream(output, chars, kinds):
    out = await _outcome(ResponsesClient, _response(output), stream=False)
    assert (out.reasoning_chars, out.reasoning_kinds) == (chars, kinds)
    assert out.content == "4"


def _responses_stream(events: list[dict], final: list[dict]) -> bytes:
    tail = [{"type": "response.output_text.delta", "delta": "4"},
            {"type": "response.completed", "response": _response(final)}]
    return _sse(events + tail, done=False)


@pytest.mark.parametrize(("events", "final", "chars", "kinds"), [
    ([], [MESSAGE_ITEM], 0, []),
    ([{"type": "response.reasoning_summary_text.delta", "delta": "Add"},
      {"type": "response.reasoning_summary_text.delta", "delta": "ing."},
      {"type": "response.reasoning_summary_text.done", "text": "Adding."}],
     [SUMMARY_ONLY, MESSAGE_ITEM], 7, ["reasoning_summary"]),
    ([{"type": "response.reasoning_text.delta", "delta": "2+2 is four."},
      {"type": "response.reasoning_text.done", "text": "2+2 is four."}],
     [REASONING_ITEM, MESSAGE_ITEM], 12, ["reasoning_text"]),
    # nothing streamed as events: the final payload's reasoning items count
    ([], [REASONING_ITEM, MESSAGE_ITEM], 19, ["reasoning_summary", "reasoning_text"]),
])
async def test_responses_stream(events, final, chars, kinds):
    out = await _outcome(ResponsesClient, _responses_stream(events, final), stream=True)
    assert (out.reasoning_chars, out.reasoning_kinds) == (chars, kinds)
    assert out.content == "4"


def test_kinds_are_a_fixed_vocabulary():
    assert set(REASONING_KINDS) == {"reasoning_content", "reasoning", "thinking",
                                    "redacted_thinking", "reasoning_text", "reasoning_summary"}
