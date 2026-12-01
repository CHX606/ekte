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


@dataclass
class MockServer:
    """A configurable OpenAI-compatible endpoint backed by ``httpx.MockTransport``.

    Toggle the knobs before issuing a request to simulate a scenario. Every knob
    has an honest default, so an untouched server behaves like a faithful relay.

    Reasoning knobs (#342; Chat Completions only). With the defaults the served
    model is not a reasoning model and the effort parameter is ignored. Build a
    reasoning model with ``MockServer.for_reasoning(reasoning_control())`` or the
    ``reasoning_server`` fixture; then, per knob:

    - ``reasoning_efforts`` levels the model accepts; another value gets a 400
      naming the parameter (``param``/message): ``mock.reasoning_efforts = ["low", "high"]``
    - ``reasoning_default`` level served when the request names none (None:
      "medium" if accepted, else the middle level): ``mock.reasoning_default = "high"``
    - ``reasoning_effort_param`` dotted body path the level is read from:
      ``mock.reasoning_effort_param = "reasoning.effort"``
    - ``reasoning_tokens_by_effort`` reasoning tokens per level (default
      :data:`DEFAULT_REASONING_TOKENS`, low 200 ... max 5000), reported as
      ``usage.completion_tokens_details.reasoning_tokens`` and inside
      ``completion_tokens``: ``mock.reasoning_tokens_by_effort = {"low": 100, "high": 100}``
    - ``reasoning_visible`` reasoning text returned as ``reasoning_content``:
      "raw" (one word per reasoning token), "summary" (:data:`REASONING_SUMMARY`)
      or "none": ``mock.reasoning_visible = "raw"``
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
      ``mock.phantom_reasoning_tokens = {"high": 6000}``
    - ``reasoning_collapse`` a non-reasoning substitute is served: the level is
      still validated, but no tokens, text or time: ``mock.reasoning_collapse = True``
    - ``real_time_scale`` share of the thinking time really slept when the
      virtual clock is not installed: ``mock.real_time_scale = 0``

    Latency: the thinking time is added to the clients' clock, not slept, when
    the virtual clock is installed (``virtual_clock`` / ``reasoning_server``
    fixtures, :func:`install_virtual_clock`): ``duration_ms``, ``ttft_ms`` and
    ``first_reasoning_ms`` then grow by exactly the thinking time (a stream
    thinks before its first byte). Without it the handler sleeps
    ``thinking_ms * real_time_scale`` (default 1/1000: a few ms). Each request
    appends ``{"effort_sent", "level", "reasoning_tokens", "thinking_ms"}`` to
    ``reasoning_log`` (``level`` None: not reasoned, e.g. non-reasoning model).
    """

    # Identity / listing
    served_model: str = DEFAULT_MODEL  # value echoed in the "model" field
    self_identity: str = "I am GPT-4o, a large language model made by OpenAI."
    model_ids: list[str] = field(
        default_factory=lambda: ["gpt-4o", "gpt-4o-mini", "text-embedding-3-small"]
    )

    # Failure injection
    models_status: int = 200  # status for GET /v1/models
    chat_status: int = 200  # status for POST /v1/chat/completions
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
    tool_call: dict | None = None  # echo this tool_call back if set
    finish_reason: str = "stop"

    # Reasoning (#342; see the docstring). Defaults: not a reasoning model.
    reasoning_efforts: list[str] | None = None
    reasoning_default: str | None = None
    reasoning_effort_param: str = DEFAULT_EFFORT_PARAMS["openai"]
    reasoning_tokens_by_effort: dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_REASONING_TOKENS)
    )
    reasoning_visible: str = "none"  # raw | summary | none
    reasoning_ms_per_token: float = 2.0
    strip_effort: bool = False
    pin_effort: str | None = None
    phantom_reasoning_tokens: int | dict[str, int] = 0
    reasoning_collapse: bool = False
    real_time_scale: float = 0.001

    # Bookkeeping for assertions.
    requests: list[dict] = field(default_factory=list)
    reasoning_log: list[dict] = field(default_factory=list)

    @classmethod
    def for_reasoning(cls, control: ReasoningControl, **knobs: Any) -> MockServer:
        """An honest relay serving a reasoning model that behaves as ``control``
        says (accepted levels, default level, visible text, Chat wire path);
        ``knobs`` set any other field, e.g. ``pin_effort="low"``."""
        values: dict[str, Any] = {
            "served_model": REASONING_MODEL,
            "self_identity": "I am a reasoning language model.",
            "model_ids": [REASONING_MODEL],
            "reasoning_efforts": list(control.efforts),
            "reasoning_default": control.default,
            "reasoning_visible": control.visible,
            "reasoning_effort_param": control.effort_param("openai"),
            **knobs,
        }
        return cls(**values)

    # -- handler ----------------------------------------------------------- #
    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/models"):
            return self._models_response()
        if request.method == "POST" and path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            self.requests.append(body)
            return self._chat_response(body)
        return httpx.Response(404, json={"error": {"message": f"no route for {path}"}})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    # -- /v1/models -------------------------------------------------------- #
    def _models_response(self) -> httpx.Response:
        if self.models_status >= 400:
            return httpx.Response(self.models_status, json=self.error_body)
        data = {
            "object": "list",
            "data": [{"id": mid, "object": "model"} for mid in self.model_ids],
        }
        return httpx.Response(200, json=data)

    # -- /v1/chat/completions ---------------------------------------------- #
    def _chat_response(self, body: dict) -> httpx.Response:
        if self.chat_status >= 400:
            return httpx.Response(self.chat_status, json=self.error_body)

        prompt_chars = len(json.dumps(body.get("messages", [])))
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
        if body.get("stream"):
            return self._sse_response(body, text, reasoning)
        return self._json_response(body, text, reasoning)

    # -- reasoning ---------------------------------------------------------- #
    def _default_level(self) -> str | None:
        efforts = self.reasoning_efforts or []
        if self.reasoning_default is not None:
            return self.reasoning_default
        if "medium" in efforts:
            return "medium"
        return efforts[len(efforts) // 2] if efforts else None

    def _reason(self, body: dict) -> dict | httpx.Response:
        """Apply the reasoning knobs to one request: a 400 for a refused level,
        else ``{"tokens", "reported", "text"}`` after the thinking time."""
        path = self.reasoning_effort_param
        sent = _get_path(body, path)
        effort = sent
        if self.strip_effort:
            effort = None
        elif self.pin_effort is not None and effort is not None:
            effort = self.pin_effort
        level: str | None = None
        if self.reasoning_efforts is not None:
            if effort is not None and effort not in self.reasoning_efforts:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": (
                                f"Unsupported value: '{path}' does not support {effort!r} "
                                f"with this model. Supported values are: "
                                f"{', '.join(repr(e) for e in self.reasoning_efforts)}."
                            ),
                            "type": "invalid_request_error",
                            "param": path,
                            "code": "unsupported_value",
                        }
                    },
                )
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
        if tokens and self.reasoning_visible == "raw":
            words = _REASONING_WORDS
            text = " ".join(words[i % len(words)] for i in range(tokens))
        elif tokens and self.reasoning_visible == "summary":
            text = REASONING_SUMMARY
        reasoning_model = self.reasoning_efforts is not None
        phantom = self.phantom_reasoning_tokens
        if isinstance(phantom, dict):
            phantom = phantom.get(sent, 0) if isinstance(sent, str) else 0
        return {
            "tokens": tokens + phantom,
            # completion_tokens_details only for a reasoning model or phantom tokens
            "reported": reasoning_model or phantom > 0,
            "text": text,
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
        messages = body.get("messages", [])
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

    def _usage(
        self, body: dict, completion_tokens: int, reasoning: dict | None = None
    ) -> dict | None:
        if not self.emit_usage:
            return None
        # ~5 characters of the JSON messages per token: an English BPE tokenizer
        # lands within the billing detector's slope tolerance of ekte's estimate.
        prompt = max(1, len(json.dumps(body.get("messages", []))) // 5)
        prompt = int(prompt * self.inflate_usage_factor)
        reasoning_tokens = reasoning["tokens"] if reasoning else 0
        completion = int((completion_tokens + reasoning_tokens) * self.inflate_usage_factor)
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
            r_words = reasoning["text"].split()
            for i in range(0, len(r_words), _REASONING_CHUNK_WORDS):
                piece = " ".join(r_words[i : i + _REASONING_CHUNK_WORDS])
                if i + _REASONING_CHUNK_WORDS < len(r_words):
                    piece += " "
                chunks.append(event({"reasoning_content": piece}))
        if self.fake_stream:
            # One buffered-then-dumped chunk: the fake-streaming tell.
            chunks.append(event({"content": text}))
        else:
            step = max(1, self.stream_chunk_words)
            for i in range(0, len(words), step):
                piece = " ".join(words[i : i + step])
                if i + step < len(words):
                    piece += " "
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

        return httpx.Response(
            200,
            content="".join(chunks).encode("utf-8"),
            headers={"content-type": "text/event-stream"},
        )
