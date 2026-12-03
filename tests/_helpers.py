"""Shared test constants and the in-process mock OpenAI-compatible server.

Lives outside ``conftest.py`` so test modules can import it as
``tests._helpers``: a bare ``import conftest`` is ambiguous once the whole tree
is collected (tests/a11y/conftest.py shadows tests/conftest.py).
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ekte.knowledge.schema import (
    DEFAULT_EFFORT_PARAMS,
    ModelProfile,
    ProviderProfile,
    ReasoningControl,
    ResolvedProfile,
)

BASE_URL = "http://relay.test/v1"
DEFAULT_MODEL = "gpt-4o"
# Model id of the reasoning test profile (reasoning_profile, reasoning_server).
REASONING_MODEL = "test-reasoner"

# Seconds a child process of a test (node, git, python -m ekte, sh) may run.
# Below the per-test timeout in pyproject.toml ([tool.pytest.ini_options]), so a
# stalled child fails its test with subprocess.TimeoutExpired, naming the
# command, before pytest-timeout has to step in.
SUBPROCESS_TIMEOUT = 60.0


def run_subprocess(
    args: Sequence[str | Path], **kwargs: Any
) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run`` with a default timeout: tests never wait forever on a child."""
    kwargs.setdefault("timeout", SUBPROCESS_TIMEOUT)
    return subprocess.run(args, **kwargs)


def unwrapped(text: str) -> str:
    """``text`` with every run of whitespace, line breaks included, as one space.

    For phrases in CLI output: Rich wraps a long line at the console width (80
    columns under CliRunner), so where a phrase is split depends on what comes
    before it, such as a temporary path whose length differs per xdist worker.
    """
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# Simulated thinking time (#342)
# --------------------------------------------------------------------------- #
# Seconds of simulated thinking the current asyncio task has "spent". Each task
# has its own value (a ContextVar), so concurrent probes do not see each
# other's thinking time; sequential requests in one task add up.
_SIMULATED_S: ContextVar[float] = ContextVar("mock_simulated_s", default=0.0)
# True while install_virtual_clock is in effect (reset by monkeypatch).
_CLOCK_INSTALLED = False

# Modules whose ``time.perf_counter`` the virtual clock replaces: every place
# that measures a request's latency, TTFT or a detector's duration.
VIRTUAL_CLOCK_MODULES = (
    "ekte.clients.base",
    "ekte.clients.openai_compatible",
    "ekte.clients.anthropic",
    "ekte.clients.responses",
    "ekte.perf.recorder",
    "ekte.detectors.base",
)


class _ClockedTime:
    """The ``time`` module with simulated thinking time added to its clocks."""

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    @staticmethod
    def perf_counter() -> float:
        return time.perf_counter() + _SIMULATED_S.get()

    @staticmethod
    def monotonic() -> float:
        return time.monotonic() + _SIMULATED_S.get()


def install_virtual_clock(monkeypatch: Any) -> None:
    """Let the clients measure MockServer thinking time without real sleeps.

    Replaces ``time`` in :data:`VIRTUAL_CLOCK_MODULES` with a stand-in whose
    ``perf_counter``/``monotonic`` add the simulated thinking time of the
    current task. Undone by ``monkeypatch`` at the end of the test. The
    ``virtual_clock`` and ``reasoning_server`` fixtures call it.
    """
    shim = _ClockedTime()
    for name in VIRTUAL_CLOCK_MODULES:
        monkeypatch.setattr(importlib.import_module(name), "time", shim)
    monkeypatch.setattr(sys.modules[__name__], "_CLOCK_INSTALLED", True)


def reasoning_control(**overrides: Any) -> ReasoningControl:
    """A ``reasoning_control`` block for tests: efforts low/medium/high, default
    medium, visible "none"; any field can be overridden, e.g.
    ``reasoning_control(efforts=["low", "high", "xhigh"], visible="summary")``."""
    data: dict[str, Any] = {
        "efforts": ["low", "medium", "high"],
        "default": "medium",
        "visible": "none",
        **overrides,
    }
    if data["default"] is not None and data["default"] not in data["efforts"]:
        data["default"] = None
    return ReasoningControl(**data)


def reasoning_profile(
    control: ReasoningControl | None = None,
    *,
    model_id: str = REASONING_MODEL,
    provider: str = "openai",
    **model_fields: Any,
) -> ResolvedProfile:
    """A resolved knowledge-base profile of a reasoning model (``reasoning:
    true``) carrying ``control`` (default: :func:`reasoning_control`), for
    ``AuditContext(profile=...)``. ``control=None`` with
    ``reasoning_control=None`` in ``model_fields`` gives a reasoning model
    without the block (the "no reference" case)."""
    fields: dict[str, Any] = {"id": model_id, "reasoning": True, **model_fields}
    if provider == "openai":
        # As OpenAI's reasoning models in the knowledge base: Chat Completions
        # takes their output limit only as max_completion_tokens.
        fields.setdefault("unsupported_params", ["max_tokens"])
    fields.setdefault("reasoning_control", control or reasoning_control())
    model = ModelProfile(**fields)
    return ResolvedProfile(
        provider=ProviderProfile(provider=provider, models=[model]), model=model
    )


# Reasoning tokens per effort level when the test sets none: a rising ladder.
DEFAULT_REASONING_TOKENS: dict[str, int] = {
    "none": 0,
    "minimal": 50,
    "low": 200,
    "medium": 600,
    "high": 1500,
    "xhigh": 3000,
    "max": 5000,
}
# Words of the short reasoning text served with reasoning_visible="summary".
REASONING_SUMMARY = "**Planning the answer** I worked out what is asked and checked the result."
_REASONING_WORDS = (
    "First", "consider", "the", "question", "then", "check", "each", "step",
    "carefully", "and", "verify", "the", "result", "before", "answering.",
)
_REASONING_CHUNK_WORDS = 50  # words per streamed reasoning delta


def _get_path(body: dict, path: str) -> Any:
    node: Any = body
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


# Opaque stand-in for encrypted reasoning (Anthropic ``redacted_thinking.data``,
# Responses ``encrypted_content``), served with reasoning_visible="redacted".
ENCRYPTED_REASONING = "RW5jcnlwdGVkIHJlYXNvbmluZyBzdGFuZC1pbg=="
# The completion endpoint each protocol is served on.
_ROUTES = {
    "openai": "/chat/completions",
    "anthropic": "/messages",
    "responses": "/responses",
}
_ANTHROPIC_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


def _pieces(text: str, step: int) -> list[str]:
    """``text`` in chunks of ``step`` words, each but the last with its
    trailing space (an empty text is one empty chunk)."""
    words = text.split() or [text]
    step = max(1, step)
    out: list[str] = []
    for i in range(0, len(words), step):
        piece = " ".join(words[i : i + step])
        if i + step < len(words):
            piece += " "
        out.append(piece)
    return out


@dataclass
class MockServer:
    """A configurable relay endpoint backed by ``httpx.MockTransport``.

    Toggle the knobs before issuing a request to simulate a scenario. Every knob
    has an honest default, so an untouched server behaves like a faithful relay.

    ``protocol`` picks the wire protocol served (#358): "openai" (Chat
    Completions, ``POST /chat/completions``, the default), "anthropic"
    (Messages, ``POST /messages``) or "responses" (``POST /responses``). One
    knob engine (:meth:`_reason`) serves all three; only the request parsing
    and the response shapes differ. ``tool_call`` is served on Chat only.

    Reasoning knobs (#342, #358). With the defaults the served model is not a
    reasoning model and the effort parameter is ignored. Build a reasoning model
    with ``MockServer.for_reasoning(reasoning_control(), protocol=...)`` or the
    ``reasoning_server`` fixture (parametrize ``reasoning_protocol`` for the
    other protocols); then, per knob:

    - ``reasoning_efforts`` levels the model accepts; another value gets a 400
      naming the parameter (Chat/Responses: ``param`` and message; Anthropic:
      an ``invalid_request_error`` message): ``mock.reasoning_efforts = ["low", "high"]``
    - ``reasoning_default`` level served when the request names none (None:
      "medium" if accepted, else the middle level): ``mock.reasoning_default = "high"``
    - ``reasoning_effort_param`` dotted body path the level is read from (None:
      ``DEFAULT_EFFORT_PARAMS[protocol]``): ``mock.reasoning_effort_param = "reasoning.effort"``
    - ``reasoning_tokens_by_effort`` reasoning tokens per level (default
      :data:`DEFAULT_REASONING_TOKENS`, low 200 ... max 5000), counted in the
      output tokens and itemized as ``completion_tokens_details`` (Chat) /
      ``output_tokens_details`` (Responses) ``.reasoning_tokens``; Anthropic
      itemizes none: ``mock.reasoning_tokens_by_effort = {"low": 100, "high": 100}``
    - ``reasoning_visible`` reasoning returned: "raw" (one word per reasoning
      token), "summary" (:data:`REASONING_SUMMARY`), "redacted" (encrypted
      only: an Anthropic ``redacted_thinking`` block, a Responses reasoning item
      with only ``encrypted_content``; nothing on Chat) or "none". Channels:
      Chat ``reasoning_content``; Anthropic ``thinking`` blocks; Responses
      reasoning item ``content`` (raw) or ``summary``: ``mock.reasoning_visible = "raw"``
    - ``reasoning_ms_per_token`` simulated thinking time per reasoning token
      (honest 2.0 ms, so high 1500 tokens = 3 s): ``mock.reasoning_ms_per_token = 0``
    - ``strip_effort`` relay drops the parameter: every value accepted, the
      default level served: ``mock.strip_effort = True``
    - ``pin_effort`` relay rewrites every sent level to this one:
      ``mock.pin_effort = "low"``
    - ``phantom_reasoning_tokens`` added to the reported reasoning tokens, with
      no thinking time and no text: ``mock.phantom_reasoning_tokens = 4000``;
      a dict pads by the requested level (missing levels 0), the padding that
      makes higher effort *look* like more reasoning:
      ``mock.phantom_reasoning_tokens = {"high": 6000}`` (Anthropic: padded
      ``output_tokens``, nothing itemized)
    - ``reasoning_collapse`` a non-reasoning substitute is served: the level is
      still validated, but no tokens, text or time: ``mock.reasoning_collapse = True``
    - ``real_time_scale`` share of the thinking time really slept when the
      virtual clock is not installed: ``mock.real_time_scale = 0``
    - ``known_fields`` a strict schema: a request with any other top-level
      field gets a 422 naming it (#369): ``mock.known_fields = {"model", ...}``

    Latency: the thinking time is added to the clients' clock, not slept, when
    the virtual clock is installed (``virtual_clock`` / ``reasoning_server``
    fixtures, :func:`install_virtual_clock`): ``duration_ms``, ``ttft_ms`` and
    ``first_reasoning_ms`` then grow by exactly the thinking time (a stream
    thinks before its first byte). Without it the handler sleeps
    ``thinking_ms * real_time_scale`` (default 1/1000: a few ms). Each request
    appends ``{"effort_sent", "level", "reasoning_tokens", "thinking_ms"}`` to
    ``reasoning_log`` (``level`` None: not reasoned, e.g. non-reasoning model).
    """

    # Wire protocol: openai (Chat Completions) | anthropic | responses
    protocol: str = "openai"

    # Identity / listing
    served_model: str = DEFAULT_MODEL  # value echoed in the "model" field
    self_identity: str = "I am GPT-4o, a large language model made by OpenAI."
    model_ids: list[str] = field(
        default_factory=lambda: ["gpt-4o", "gpt-4o-mini", "text-embedding-3-small"]
    )

    # Failure injection
    models_status: int = 200  # status for GET /v1/models
    chat_status: int = 200  # status for POST of the completion endpoint
    error_body: dict = field(
        default_factory=lambda: {"error": {"message": "boom", "type": "server_error"}}
    )

    # Context-window behaviour
    truncate_above_tokens: int | None = None  # 400 once prompt exceeds this many chars
    recall_needle: bool = True  # echo the embedded needle back

    # Content
    reply_text: str | None = None  # overrides the default echo reply

    # Streaming
    fake_stream: bool = False  # emit one giant chunk instead of many
    stream_chunk_words: int = 5  # words per delta chunk when honest

    # Usage
    emit_usage: bool = True
    inflate_usage_factor: float = 1.0  # multiply reported token counts
    usage_in_stream: bool = True  # include a trailing usage chunk

    # Capability
    tool_call: dict | None = None  # echo this tool_call back if set (Chat only)
    finish_reason: str = "stop"

    # Reasoning (#342; see the docstring). Defaults: not a reasoning model.
    reasoning_efforts: list[str] | None = None
    reasoning_default: str | None = None
    reasoning_effort_param: str | None = None  # None: DEFAULT_EFFORT_PARAMS[protocol]
    reasoning_tokens_by_effort: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_REASONING_TOKENS)
    )
    reasoning_visible: str = "none"  # raw | summary | redacted | none
    reasoning_ms_per_token: float = 2.0
    strip_effort: bool = False
    pin_effort: str | None = None
    phantom_reasoning_tokens: int | dict[str, int] = 0
    reasoning_collapse: bool = False
    real_time_scale: float = 0.001

    # Strict schema (#369): top-level request fields the endpoint knows; any
    # other gets a 422 naming it, as a strict vendor validator would. None:
    # unknown fields are ignored.
    known_fields: set[str] | None = None

    # Bookkeeping for assertions.
    requests: list[dict] = field(default_factory=list)
    reasoning_log: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.protocol not in _ROUTES:
            raise ValueError(f"MockServer: unknown protocol {self.protocol!r}")

    @classmethod
    def for_reasoning(
        cls, control: ReasoningControl, *, protocol: str = "openai", **knobs: Any
    ) -> MockServer:
        """An honest relay serving a reasoning model that behaves as ``control``
        says (accepted levels, default level, visible text, the wire path of
        ``protocol``); ``knobs`` set any other field, e.g. ``pin_effort="low"``."""
        values: dict[str, Any] = {
            "protocol": protocol,
            "served_model": REASONING_MODEL,
            "self_identity": "I am a reasoning language model.",
            "model_ids": [REASONING_MODEL],
            "reasoning_efforts": list(control.efforts),
            "reasoning_default": control.default,
            "reasoning_visible": control.visible,
            "reasoning_effort_param": control.effort_param(protocol),  # type: ignore[arg-type]
            **knobs,
        }
        return cls(**values)

    # -- handler ----------------------------------------------------------- #
    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/models"):
            return self._models_response()
        if request.method == "POST" and path.endswith(_ROUTES[self.protocol]):
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            self.requests.append(body)
            unknown = sorted(set(body) - self.known_fields) if self.known_fields is not None else []
            if unknown:
                return httpx.Response(422, json={"error": {
                    "message": f"Extra inputs are not permitted: {', '.join(unknown)}",
                    "type": "invalid_request_error", "param": unknown[0]}})
            return self._chat_response(body)
        return httpx.Response(404, json={"error": {"message": f"no route for {path}"}})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    @property
    def effort_path(self) -> str:
        """The dotted body path the effort level is read from."""
        return self.reasoning_effort_param or DEFAULT_EFFORT_PARAMS[self.protocol]

    # -- /v1/models -------------------------------------------------------- #
    def _models_response(self) -> httpx.Response:
        if self.models_status >= 400:
            return httpx.Response(self.models_status, json=self.error_body)
        data = {
            "object": "list",
            "data": [{"id": mid, "object": "model"} for mid in self.model_ids],
        }
        return httpx.Response(200, json=data)

    # -- the completion endpoint (any protocol) ----------------------------- #
    def _messages(self, body: dict) -> list:
        """The request's conversation as Chat-style messages: the system prompt
        Anthropic (``system``) and Responses (``instructions``) keep apart
        comes first."""
        if self.protocol == "openai":
            return body.get("messages", [])
        key, system = ("input", "instructions") if self.protocol == "responses" else (
            "messages", "system")
        items = body.get(key, [])
        messages = list(items) if isinstance(items, list) else [
            {"role": "user", "content": str(items)}]
        if isinstance(body.get(system), str):
            messages.insert(0, {"role": "system", "content": body[system]})
        return messages

    def _chat_response(self, body: dict) -> httpx.Response:
        if self.chat_status >= 400:
            return httpx.Response(self.chat_status, json=self.error_body)

        prompt_chars = len(json.dumps(self._messages(body)))
        if self.truncate_above_tokens is not None and prompt_chars > self.truncate_above_tokens:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "maximum context length exceeded",
                        "type": "invalid_request_error",
                    }
                },
            )

        reasoning = self._reason(body)
        if isinstance(reasoning, httpx.Response):
            return reasoning
        text = self._reply_for(body)
        stream = bool(body.get("stream"))
        if self.protocol == "anthropic":
            shape = self._anthropic_sse if stream else self._anthropic_json
        elif self.protocol == "responses":
            shape = self._responses_sse if stream else self._responses_json
        else:
            shape = self._sse_response if stream else self._json_response
        return shape(body, text, reasoning)

    # -- reasoning: one knob engine for every protocol ---------------------- #
    def _default_level(self) -> str | None:
        efforts = self.reasoning_efforts or []
        if self.reasoning_default is not None:
            return self.reasoning_default
        if "medium" in efforts:
            return "medium"
        return efforts[len(efforts) // 2] if efforts else None

    def _refusal(self, path: str, effort: Any) -> httpx.Response:
        """The 400 for a level the model refuses, in the protocol's error shape."""
        accepted = ", ".join(repr(e) for e in self.reasoning_efforts or [])
        if self.protocol == "anthropic":
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"{path}: Input should be one of {accepted}; got {effort!r}.",
                    },
                },
            )
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": (
                        f"Unsupported value: '{path}' does not support {effort!r} "
                        f"with this model. Supported values are: {accepted}."
                    ),
                    "type": "invalid_request_error",
                    "param": path,
                    "code": "unsupported_value",
                }
            },
        )

    def _reason(self, body: dict) -> dict | httpx.Response:
        """Apply the reasoning knobs to one request: a 400 for a refused level,
        else ``{"tokens", "reported", "text", "shown"}`` after the thinking
        time (``shown``: the visible form served, None for nothing)."""
        path = self.effort_path
        sent = _get_path(body, path)
        effort = sent
        if self.strip_effort:
            effort = None
        elif self.pin_effort is not None and effort is not None:
            effort = self.pin_effort
        level: str | None = None
        if self.reasoning_efforts is not None:
            if effort is not None and effort not in self.reasoning_efforts:
                return self._refusal(path, effort)
            if not self.reasoning_collapse:
                level = effort if effort is not None else self._default_level()
        tokens = 0
        if level is not None:
            if level not in self.reasoning_tokens_by_effort:
                raise ValueError(f"MockServer: no reasoning_tokens_by_effort entry for {level!r}")
            tokens = self.reasoning_tokens_by_effort[level]
        thinking_ms = tokens * self.reasoning_ms_per_token
        self._think(thinking_ms)
        self.reasoning_log.append(
            {"effort_sent": sent, "level": level, "reasoning_tokens": tokens,
             "thinking_ms": thinking_ms}
        )
        text = ""
        shown = self.reasoning_visible if tokens and self.reasoning_visible != "none" else None
        if shown == "raw":
            words = _REASONING_WORDS
            text = " ".join(words[i % len(words)] for i in range(tokens))
        elif shown == "summary":
            text = REASONING_SUMMARY
        reasoning_model = self.reasoning_efforts is not None
        phantom = self.phantom_reasoning_tokens
        if isinstance(phantom, dict):
            phantom = phantom.get(sent, 0) if isinstance(sent, str) else 0
        return {
            "tokens": tokens + phantom,
            # reasoning tokens itemized only for a reasoning model or phantom tokens
            "reported": reasoning_model or phantom > 0,
            "text": text,
            "shown": shown,
        }

    def _think(self, ms: float) -> None:
        if ms <= 0:
            return
        if _CLOCK_INSTALLED:
            _SIMULATED_S.set(_SIMULATED_S.get() + ms / 1000)
        elif self.real_time_scale > 0:
            time.sleep(ms * self.real_time_scale / 1000)

    def _reply_for(self, body: dict) -> str:
        """Decide the assistant text for this request."""
        if self.reply_text is not None:
            return self.reply_text
        messages = self._messages(body)
        user = " ".join(
            m.get("content", "") for m in messages if isinstance(m.get("content"), str)
        ).lower()
        # Identity question -> served identity (the downgrade tell).
        if (
            "who are you" in user
            or "which model" in user
            or "what model are you" in user
            or "identify" in user
        ):
            return self.self_identity
        # Needle recall: echo back the marker found in the prompt if asked to.
        if "pass phrase" in user or "secret" in user:
            return self._needle_from(messages) if self.recall_needle else "I don't know."
        # Echo-canary style instruction "reply with exactly this text: X".
        marker = self._marker_after(user, "nothing else:")
        if marker:
            return marker
        return "The quick brown fox."

    @staticmethod
    def _marker_after(text: str, sep: str) -> str | None:
        if sep in text:
            tail = text.split(sep, 1)[1].strip()
            return tail or None
        return None

    @staticmethod
    def _needle_from(messages: list[dict]) -> str:
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str) and "pass phrase is" in content.lower():
                after = content.lower().split("pass phrase is", 1)[1]
                token = after.strip().split()[0].strip(".,").upper()
                return token
        return "UNKNOWN"

    def _text_pieces(self, text: str) -> list[str]:
        """The answer's stream deltas (one buffered chunk when ``fake_stream``)."""
        return [text] if self.fake_stream else _pieces(text, self.stream_chunk_words)

    def _token_counts(
        self, body: dict, visible_tokens: int, reasoning: dict | None
    ) -> tuple[int, int, int]:
        """(prompt, output, reasoning) tokens to report; the output tokens
        include the reasoning tokens."""
        # ~5 characters of the JSON messages per token: an English BPE tokenizer
        # lands within the billing detector's slope tolerance of ekte's estimate.
        prompt = max(1, len(json.dumps(self._messages(body))) // 5)
        prompt = int(prompt * self.inflate_usage_factor)
        reasoning_tokens = reasoning["tokens"] if reasoning else 0
        completion = int((visible_tokens + reasoning_tokens) * self.inflate_usage_factor)
        return prompt, completion, reasoning_tokens

    # -- Chat Completions shapes -------------------------------------------- #
    def _usage(
        self, body: dict, completion_tokens: int, reasoning: dict | None = None
    ) -> dict | None:
        if not self.emit_usage:
            return None
        prompt, completion, reasoning_tokens = self._token_counts(
            body, completion_tokens, reasoning)
        usage: dict[str, Any] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if reasoning and reasoning["reported"]:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        return usage

    def _json_response(
        self, body: dict, text: str, reasoning: dict | None = None
    ) -> httpx.Response:
        message: dict = {"role": "assistant", "content": text}
        if reasoning and reasoning["text"]:
            message["reasoning_content"] = reasoning["text"]
        if self.tool_call is not None:
            message["tool_calls"] = [self.tool_call]
            message["content"] = None
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1767225600,
            "model": self.served_model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if self.tool_call else self.finish_reason,
                }
            ],
        }
        usage = self._usage(body, max(1, len(text.split())), reasoning)
        if usage is not None:
            payload["usage"] = usage
        return httpx.Response(200, json=payload)

    def _sse_response(
        self, body: dict, text: str, reasoning: dict | None = None
    ) -> httpx.Response:
        words = text.split() or [text]
        chunks: list[str] = []

        def event(delta: dict, finish: str | None = None) -> str:
            ev = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": self.served_model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(ev)}\n\n"

        # role priming chunk
        chunks.append(event({"role": "assistant"}))
        if reasoning and reasoning["text"]:
            for piece in _pieces(reasoning["text"], _REASONING_CHUNK_WORDS):
                chunks.append(event({"reasoning_content": piece}))
        # fake_stream: one buffered-then-dumped chunk, the fake-streaming tell
        for piece in self._text_pieces(text):
            chunks.append(event({"content": piece}))
        if self.tool_call is not None:
            chunks.append(event({"tool_calls": [self.tool_call]}))
        # final chunk with finish_reason
        chunks.append(event({}, finish="tool_calls" if self.tool_call else self.finish_reason))

        usage = self._usage(body, max(1, len(words)), reasoning)
        if usage is not None and self.usage_in_stream:
            usage_event = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": self.served_model,
                "choices": [],
                "usage": usage,
            }
            chunks.append(f"data: {json.dumps(usage_event)}\n\n")
        chunks.append("data: [DONE]\n\n")
        return _sse(chunks)

    # -- Anthropic Messages shapes ------------------------------------------ #
    def _anthropic_blocks(self, text: str, reasoning: dict | None) -> list[dict]:
        blocks: list[dict] = []
        shown = reasoning["shown"] if reasoning else None
        if shown in ("raw", "summary"):
            blocks.append({"type": "thinking", "thinking": reasoning["text"],  # type: ignore[index]
                           "signature": "sig-test"})
        elif shown == "redacted":
            blocks.append({"type": "redacted_thinking", "data": ENCRYPTED_REASONING})
        blocks.append({"type": "text", "text": text})
        return blocks

    def _anthropic_usage(self, body: dict, text: str, reasoning: dict | None) -> dict | None:
        """Messages usage: the thinking is inside ``output_tokens``, never itemized."""
        if not self.emit_usage:
            return None
        prompt, completion, _ = self._token_counts(body, max(1, len(text.split())), reasoning)
        return {"input_tokens": prompt, "output_tokens": completion}

    def _anthropic_message(self, content: list[dict], stop: str | None) -> dict:
        return {"id": "msg_test", "type": "message", "role": "assistant",
                "model": self.served_model, "content": content,
                "stop_reason": stop, "stop_sequence": None}

    def _anthropic_json(self, body: dict, text: str, reasoning: dict | None) -> httpx.Response:
        stop = _ANTHROPIC_STOP.get(self.finish_reason, self.finish_reason)
        payload = self._anthropic_message(self._anthropic_blocks(text, reasoning), stop)
        usage = self._anthropic_usage(body, text, reasoning)
        if usage is not None:
            payload["usage"] = usage
        return httpx.Response(200, json=payload)

    def _anthropic_sse(self, body: dict, text: str, reasoning: dict | None) -> httpx.Response:
        chunks: list[str] = []

        def event(name: str, **data: Any) -> None:
            chunks.append(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n")

        usage = self._anthropic_usage(body, text, reasoning) if self.usage_in_stream else None
        start = self._anthropic_message([], None)
        if usage is not None:
            start["usage"] = {"input_tokens": usage["input_tokens"], "output_tokens": 1}
        event("message_start", message=start)
        for index, block in enumerate(self._anthropic_blocks(text, reasoning)):
            if block["type"] == "thinking":
                event("content_block_start", index=index,
                      content_block={"type": "thinking", "thinking": ""})
                for piece in _pieces(block["thinking"], _REASONING_CHUNK_WORDS):
                    event("content_block_delta", index=index,
                          delta={"type": "thinking_delta", "thinking": piece})
                event("content_block_delta", index=index,
                      delta={"type": "signature_delta", "signature": block["signature"]})
            elif block["type"] == "text":
                event("content_block_start", index=index,
                      content_block={"type": "text", "text": ""})
                for piece in self._text_pieces(text):
                    event("content_block_delta", index=index,
                          delta={"type": "text_delta", "text": piece})
            else:  # redacted_thinking arrives whole
                event("content_block_start", index=index, content_block=block)
            event("content_block_stop", index=index)
        delta: dict[str, Any] = {
            "delta": {"stop_reason": _ANTHROPIC_STOP.get(self.finish_reason, self.finish_reason),
                      "stop_sequence": None}}
        if usage is not None:
            delta["usage"] = {"output_tokens": usage["output_tokens"]}
        event("message_delta", **delta)
        event("message_stop")
        return _sse(chunks)

    # -- Responses shapes --------------------------------------------------- #
    def _responses_reasoning_item(self, reasoning: dict | None) -> dict | None:
        shown = reasoning["shown"] if reasoning else None
        if shown is None:
            return None
        item: dict[str, Any] = {"type": "reasoning", "id": "rs_test", "summary": []}
        if shown == "raw":
            item["content"] = [{"type": "reasoning_text", "text": reasoning["text"]}]  # type: ignore[index]
        elif shown == "summary":
            item["summary"] = [{"type": "summary_text", "text": reasoning["text"]}]  # type: ignore[index]
        else:  # redacted: encrypted only
            item["encrypted_content"] = ENCRYPTED_REASONING
        return item

    @staticmethod
    def _responses_message(text: str) -> dict:
        return {"type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}]}

    def _responses_payload(
        self, body: dict, text: str, reasoning: dict | None, *, usage: bool = True
    ) -> dict:
        item = self._responses_reasoning_item(reasoning)
        output = [item] if item else []
        output.append(self._responses_message(text))
        payload: dict[str, Any] = {
            "id": "resp_test", "object": "response", "created_at": 1767225600,
            "model": self.served_model, "status": "completed", "output": output,
        }
        if self.finish_reason == "length":
            payload["status"] = "incomplete"
            payload["incomplete_details"] = {"reason": "max_output_tokens"}
        if usage and self.emit_usage:
            prompt, completion, reasoning_tokens = self._token_counts(
                body, max(1, len(text.split())), reasoning)
            payload["usage"] = {"input_tokens": prompt, "output_tokens": completion,
                                "total_tokens": prompt + completion}
            if reasoning and reasoning["reported"]:
                payload["usage"]["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        return payload

    def _responses_json(self, body: dict, text: str, reasoning: dict | None) -> httpx.Response:
        return httpx.Response(200, json=self._responses_payload(body, text, reasoning))

    def _responses_sse(self, body: dict, text: str, reasoning: dict | None) -> httpx.Response:
        chunks: list[str] = []

        def event(name: str, **data: Any) -> None:
            chunks.append(f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n")

        final = self._responses_payload(body, text, reasoning, usage=self.usage_in_stream)
        event("response.created", response={"id": "resp_test", "model": self.served_model,
                                            "status": "in_progress", "output": []})
        index = 0
        item = self._responses_reasoning_item(reasoning)
        if item is not None and reasoning is not None:
            event("response.output_item.added", output_index=index,
                  item={"type": "reasoning", "id": item["id"], "summary": []})
            if reasoning["shown"] in ("raw", "summary"):
                name = ("response.reasoning_text.delta" if reasoning["shown"] == "raw"
                        else "response.reasoning_summary_text.delta")
                for piece in _pieces(reasoning["text"], _REASONING_CHUNK_WORDS):
                    event(name, item_id=item["id"], output_index=index, delta=piece)
            event("response.output_item.done", output_index=index, item=item)
            index += 1
        message = self._responses_message(text)
        event("response.output_item.added", output_index=index,
              item={**message, "status": "in_progress", "content": []})
        for piece in self._text_pieces(text):
            event("response.output_text.delta", item_id=message["id"], output_index=index,
                  content_index=0, delta=piece)
        event("response.output_item.done", output_index=index, item=message)
        event("response.completed" if final["status"] == "completed" else "response.incomplete",
              response=final)
        return _sse(chunks)


def _sse(chunks: list[str]) -> httpx.Response:
    return httpx.Response(
        200,
        content="".join(chunks).encode("utf-8"),
        headers={"content-type": "text/event-stream"},
    )
