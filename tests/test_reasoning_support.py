"""Detector ``reasoning_support`` (#343): every effort level accepted or refused
as the knowledge base says, behind an endpoint that validates the parameter.

The judgement (ekte/detectors/reasoning_probe.py) is pure and tested on its
own; the detector runs against the mock relay's reasoning knobs.
"""

from __future__ import annotations

import json

import httpx
import pytest

from ekte.clients import AnthropicClient, OpenAICompatibleClient, ResponsesClient
from ekte.config import AuditOptions
from ekte.context import AuditContext
from ekte.detectors.base import select_detectors
from ekte.detectors.reasoning_probe import (
    CONTROL_VALUE,
    classify_control,
    classify_level,
    is_candidate,
    levels_to_probe,
)
from ekte.detectors.reasoning_support import (
    APPLICABLE,
    CONTROL,
    LEVEL,
    SCALE,
    ReasoningSupportDetector,
)
from ekte.knowledge.schema import KNOWN_EFFORTS
from ekte.models import (
    CompletionOutcome,
    DetectorResult,
    Dimension,
    RiskLevel,
    Severity,
    Status,
    TargetConfig,
)
from ekte.runner import _fit_client
from ekte.scoring import build_dimensions, build_verdict
from tests._helpers import (
    BASE_URL,
    REASONING_MODEL,
    MockServer,
    reasoning_control,
    reasoning_profile,
)

ALL = list(KNOWN_EFFORTS)  # the levels probed for reasoning_control()
SUPPORTED = {"low", "medium", "high"}


def _out(status: int | None) -> CompletionOutcome:
    ok = status is not None and 200 <= status < 300
    return CompletionOutcome(ok=ok, status_code=status, content="OK" if ok else "")


async def _run(ctx: AuditContext) -> DetectorResult:
    return await ReasoningSupportDetector().run(ctx)


def _levels(result: DetectorResult) -> dict[str, str]:
    return {f.subject: f.outcome for f in result.findings if f.check == LEVEL}  # type: ignore[misc]


def _control(result: DetectorResult) -> str | None:
    return next(f.outcome for f in result.findings if f.id == CONTROL)


def _sent_efforts(server: MockServer) -> list[str]:
    return [b.get("reasoning_effort") for b in server.requests]


def _high(result: DetectorResult) -> list[str]:
    return [f.id for f in result.findings if f.severity == Severity.HIGH]


# --------------------------------------------------------------------------- #
# Pure judgement
# --------------------------------------------------------------------------- #
def test_levels_to_probe_is_the_vocabulary_plus_the_profiles_own_names():
    assert levels_to_probe(reasoning_control()) == ALL
    rc = reasoning_control(efforts=["low", "turbo", "high"])
    assert levels_to_probe(rc) == [*ALL, "turbo"]


def test_control_classification():
    assert classify_control(_out(400)) == "validated"
    assert classify_control(_out(200)) == "not_validated"
    assert classify_control(_out(503)) == "no_response"
    assert classify_control(_out(None)) == "no_response"


@pytest.mark.parametrize(
    ("supported", "status", "control", "repeat", "baseline", "key"),
    [
        (True, 200, "validated", None, None, "accepted"),
        (False, 400, "validated", None, None, "refused"),
        (True, 400, "validated", None, None, "rejected"),
        (True, 400, "validated", None, 200, "dropped_by_relay"),
        (True, 400, "validated", None, 400, "model_limit"),
        (True, 400, "validated", None, 503, "rejected"),
        (False, 200, "validated", 200, None, "accepted_unsupported"),
        (False, 200, "validated", 400, None, "unstable"),
        (False, 200, "validated", 503, None, "unstable"),
        (False, 200, "validated", None, None, "unstable"),  # never HIGH unrepeated
        (False, 200, "not_validated", 200, None, "unverifiable"),
        (False, 200, "no_response", 200, None, "unverifiable"),
        (True, 503, "validated", None, None, "no_response"),
        (False, None, "validated", None, None, "no_response"),
    ],
)
def test_level_classification(supported, status, control, repeat, baseline, key):
    got = classify_level(
        supported, _out(status), control=control,
        repeat=None if repeat is None else _out(repeat),
        baseline=None if baseline is None else _out(baseline),
    )
    assert got == key
    assert key in SCALE.keys(LEVEL)


def test_only_an_accepted_unsupported_level_behind_a_validating_endpoint_is_a_candidate():
    assert is_candidate(False, _out(200), "validated")
    assert not is_candidate(True, _out(200), "validated")
    assert not is_candidate(False, _out(400), "validated")
    assert not is_candidate(False, _out(200), "not_validated")


def test_the_scale_matches_the_issue():
    rows = {(o.check, o.outcome): (o.score, o.status, o.severity) for o in SCALE.outcomes}
    assert rows[(LEVEL, "accepted_unsupported")] == (0.0, Status.FAIL, Severity.HIGH)
    assert rows[(CONTROL, "not_validated")] == (60.0, Status.WARN, Severity.LOW)
    assert rows[(LEVEL, "dropped_by_relay")] == (15.0, Status.FAIL, Severity.MEDIUM)
    assert rows[(LEVEL, "rejected")] == (30.0, Status.WARN, Severity.MEDIUM)
    # HIGH only on the one outcome that needs all three preconditions
    assert [k for k, v in rows.items() if v[2] == Severity.HIGH] == [(LEVEL, "accepted_unsupported")]


# --------------------------------------------------------------------------- #
# The detector against the mock relay
# --------------------------------------------------------------------------- #
async def test_honest_relay_passes(reasoning_audit_context, reasoning_server):
    result = await _run(reasoning_audit_context)
    assert _control(result) == "validated"
    assert _levels(result) == {lv: "accepted" if lv in SUPPORTED else "refused" for lv in ALL}
    assert result.score == 100.0 and result.status == Status.PASS
    assert sorted(_sent_efforts(reasoning_server)) == sorted([CONTROL_VALUE, *ALL])
    assert _sent_efforts(reasoning_server)[0] == CONTROL_VALUE  # the control goes first
    ev = result.evidence
    assert ev["control"] == "validated" and ev["protocol"] == "openai"
    assert ev["param_path"] == "reasoning_effort" and ev["calls"] == 8
    assert list(ev["levels_probed"]) == ALL
    body = reasoning_server.requests[0]
    assert body["max_completion_tokens"] == 1024
    assert "max_tokens" not in body and "temperature" not in body
    assert body["model"] == REASONING_MODEL


async def test_a_stripping_relay_proves_nothing_about_unsupported_levels(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.strip_effort = True
    result = await _run(reasoning_audit_context)
    assert _control(result) == "not_validated"
    assert _levels(result) == {lv: "accepted" if lv in SUPPORTED else "unverifiable" for lv in ALL}
    assert _high(result) == []
    assert result.status == Status.WARN
    assert result.score == 90.0  # (60 + 3 × 100) / 4
    assert len(reasoning_server.requests) == 8  # no repeat without validation


async def test_a_level_the_claimed_model_refuses_is_accepted(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_efforts = ["low", "medium", "high", "max"]
    result = await _run(reasoning_audit_context)
    levels = _levels(result)
    assert levels["max"] == "accepted_unsupported"
    assert _high(result) == ["reasoning_support.level.max"]
    assert _sent_efforts(reasoning_server).count("max") == 2  # reproduced
    assert result.evidence["calls"] == 9 == ReasoningSupportDetector.cost_hint
    assert result.status == Status.FAIL
    finding = next(f for f in result.findings if f.subject == "max")
    assert finding.evidence["repeat_status_code"] == 200
    assert finding.evidence["expected"] == "not supported"
    dims = build_dimensions([result], None)
    verdict = build_verdict([result], dims, profile_matched=True, used_judge=False,
                            used_baseline=False)
    assert verdict.risk_level == RiskLevel.HIGH


async def test_a_candidate_not_reproduced_is_unstable(reasoning_audit_context, reasoning_server):
    reasoning_server.reasoning_efforts = ["low", "medium", "high", "max"]
    serve = reasoning_server._chat_response
    seen: list[str] = []

    def flaky(body: dict) -> httpx.Response:
        if body.get("reasoning_effort") == "max":
            seen.append("max")
            if len(seen) > 1:  # the repeat is refused
                return httpx.Response(400, json={"error": {"message": "unsupported value"}})
        return serve(body)

    reasoning_server._chat_response = flaky  # type: ignore[method-assign]
    result = await _run(reasoning_audit_context)
    assert _levels(result)["max"] == "unstable"
    assert _high(result) == []
    assert result.status == Status.INCONCLUSIVE and result.score == 100.0


async def test_a_supported_level_rejected_without_a_baseline(
    reasoning_audit_context, reasoning_server
):
    reasoning_server.reasoning_efforts = ["low", "medium"]
    result = await _run(reasoning_audit_context)
    assert _levels(result)["high"] == "rejected"
    finding = next(f for f in result.findings if f.subject == "high")
    assert finding.status == Status.WARN and finding.severity == Severity.MEDIUM
    assert finding.evidence["error"] and len(finding.evidence["error"]) <= 120
    assert result.baseline_compared is False


async def _with_baseline(ctx: AuditContext, base: MockServer, run):
    target = TargetConfig(name="base", kind="baseline", base_url="http://base.test/v1",
                          api_key="sk-base", model=REASONING_MODEL)
    async with OpenAICompatibleClient(target, transport=base.transport) as client:
        _fit_client(client, ctx.profile)
        ctx.baseline, ctx.baseline_client = target, client
        return await run(ctx)


@pytest.mark.parametrize(
    ("base_efforts", "key"), [(["low", "medium", "high"], "dropped_by_relay"),
                              (["low", "medium"], "model_limit")]
)
async def test_a_baseline_tells_a_dropping_relay_from_a_model_limit(
    reasoning_audit_context, reasoning_server, base_efforts, key
):
    reasoning_server.reasoning_efforts = ["low", "medium"]
    base = MockServer.for_reasoning(reasoning_control(), reasoning_efforts=base_efforts)
    result = await _with_baseline(reasoning_audit_context, base, _run)
    assert _levels(result)["high"] == key
    assert result.baseline_compared is True
    # only levels that are not plainly accepted / refused go to the baseline
    assert _sent_efforts(base) == ["high"]


async def test_server_errors_are_inconclusive(reasoning_audit_context, reasoning_server):
    reasoning_server.chat_status = 503
    result = await _run(reasoning_audit_context)
    assert _control(result) == "no_response"
    assert set(_levels(result).values()) == {"no_response"}
    assert result.score is None and result.status == Status.INCONCLUSIVE


# --------------------------------------------------------------------------- #
# Not applicable: nothing is sent, nothing is scored
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("profile", "key"),
    [
        (lambda: reasoning_profile(reasoning=False, reasoning_control=None), "not_claimed"),
        (lambda: reasoning_profile(reasoning_control=None), "no_reference"),
        (lambda: None, "no_reference"),
    ],
)
async def test_without_a_reference_nothing_is_sent(
    reasoning_audit_context, reasoning_server, profile, key
):
    reasoning_audit_context.profile = profile()
    result = await _run(reasoning_audit_context)
    assert reasoning_server.requests == []
    assert [(f.id, f.outcome, f.status) for f in result.findings] == [
        (APPLICABLE, key, Status.INFO)
    ]
    assert result.score is None and result.status == Status.INFO
    other = DetectorResult(id="model_identity", name="m", dimension=Dimension.MODEL_IDENTITY,
                           score=80.0, status=Status.PASS)

    def identity(results):
        dims = build_dimensions(results, None)
        return next(d.score for d in dims if d.dimension == Dimension.MODEL_IDENTITY)

    assert identity([other, result]) == identity([other]) == 80.0


async def test_high_needs_all_three_preconditions(reasoning_audit_context, reasoning_server):
    # (a) no reasoning_control: nothing sent at all
    reasoning_server.reasoning_efforts = ["low", "medium", "high", "max"]
    reasoning_audit_context.profile = reasoning_profile(reasoning_control=None)
    assert _high(await _run(reasoning_audit_context)) == []
    # (b) the control is accepted too: acceptance proves nothing
    reasoning_audit_context.profile = reasoning_profile()
    reasoning_server.reasoning_efforts = ["low", "medium", "high", "max", CONTROL_VALUE]
    result = await _run(reasoning_audit_context)
    assert _levels(result)["max"] == "unverifiable" and _high(result) == []
    # (c) not reproduced: covered by test_a_candidate_not_reproduced_is_unstable;
    # with all three it is HIGH
    reasoning_server.reasoning_efforts = ["low", "medium", "high", "max"]
    assert _high(await _run(reasoning_audit_context)) == ["reasoning_support.level.max"]


# --------------------------------------------------------------------------- #
# The effort path of each wire protocol
# --------------------------------------------------------------------------- #
_BODIES = {
    "anthropic": {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                  "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
                  "usage": {"input_tokens": 5, "output_tokens": 1}},
    "responses": {"id": "resp_1", "object": "response", "status": "completed", "model": "m",
                  "output": [{"type": "message", "role": "assistant",
                              "content": [{"type": "output_text", "text": "OK"}]}],
                  "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6}},
    "openai": {"id": "c1", "object": "chat.completion", "created": 1700000000, "model": "m",
               "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
}
_CLIENTS = {"openai": OpenAICompatibleClient, "anthropic": AnthropicClient,
            "responses": ResponsesClient}
_PATHS = {"openai": ("reasoning_effort",), "anthropic": ("output_config", "effort"),
          "responses": ("reasoning", "effort")}
_LIMIT = {"openai": "max_completion_tokens", "anthropic": "max_tokens",
          "responses": "max_output_tokens"}


@pytest.mark.parametrize("api", list(_CLIENTS))
async def test_each_protocol_sends_its_effort_path(api, knowledge_base):
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        value = body
        for key in _PATHS[api]:
            value = value.get(key, {}) if isinstance(value, dict) else {}
        if value not in SUPPORTED:
            return httpx.Response(400, json={"error": {"message": f"bad effort {value}"}})
        return httpx.Response(200, json=_BODIES[api])

    target = TargetConfig(name="t", kind="target", base_url=BASE_URL, model=REASONING_MODEL,
                          api=api, api_key="sk-x")
    profile = reasoning_profile()
    async with _CLIENTS[api](target, transport=httpx.MockTransport(handler)) as client:
        _fit_client(client, profile)
        ctx = AuditContext(target=target, client=client, options=AuditOptions(suite="standard"),
                           kb=knowledge_base, profile=profile)
        result = await _run(ctx)
    assert result.evidence["param_path"] == ".".join(_PATHS[api])
    assert _levels(result) == {lv: "accepted" if lv in SUPPORTED else "refused" for lv in ALL}
    assert all(b[_LIMIT[api]] == 1024 for b in sent)
    assert len(sent) == 8


# --------------------------------------------------------------------------- #
# Suites
# --------------------------------------------------------------------------- #
def _ids(suite: str, dims: list[str] | None = None) -> set[str]:
    return {d.id for d in select_detectors(suite, has_judge=False, has_baseline=False,
                                           enabled=lambda _: True, dimensions=dims)}


def test_selected_in_standard_and_up_and_custom_model_identity():
    for suite in ("standard", "deep", "full"):
        assert "reasoning_support" in _ids(suite)
    assert "reasoning_support" in _ids("custom", ["model_identity"])
    assert "reasoning_support" not in _ids("custom", ["capability"])
    assert "reasoning_support" not in _ids("smoke")
