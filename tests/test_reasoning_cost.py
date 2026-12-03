"""The reasoning detectors' request counts (#371): ``planned_calls`` and the
``--dry-run`` estimate must match the requests actually sent to the mock
relay, for a profile with several levels it does not list (repeats) and one
with a vendor-specific level, with and without a baseline."""

from __future__ import annotations

import json
from typing import Any

import pytest

import ekte.cli as cli
from ekte.clients import make_client
from ekte.config import AuditOptions
from ekte.context import AuditContext
from ekte.detectors.base import Detector
from ekte.detectors.reasoning_channel import ReasoningChannelDetector
from ekte.detectors.reasoning_effort import ReasoningEffortDetector
from ekte.detectors.reasoning_probe import levels_to_probe
from ekte.detectors.reasoning_support import ReasoningSupportDetector
from ekte.knowledge import load_knowledge_base
from ekte.knowledge.schema import KNOWN_EFFORTS
from ekte.models import TargetConfig
from ekte.runner import _fit_client
from tests._helpers import (
    BASE_URL,
    DEFAULT_REASONING_TOKENS,
    REASONING_MODEL,
    MockServer,
    reasoning_control,
    reasoning_profile,
)

DETECTORS: dict[str, type[Detector]] = {
    "reasoning_support": ReasoningSupportDetector,
    "reasoning_channel": ReasoningChannelDetector,
    "reasoning_effort": ReasoningEffortDetector,
}
# Several vocabulary levels the profile does not list (each accepted one is
# repeated), and a vendor-specific level ranked below high.
PROFILES = {
    "unsupported": ["none", "high"],
    "vendor_level": ["low", "turbo", "high", "max"],
}


def _server(control: Any, *, accept_all: bool) -> MockServer:
    """An honest relay, or (``accept_all``) a substitute that takes every
    level probed: the worst case, every level the profile refuses repeated."""
    server = MockServer.for_reasoning(control)
    server.reasoning_tokens_by_effort = {**DEFAULT_REASONING_TOKENS, "turbo": 900}
    if accept_all:
        server.reasoning_efforts = levels_to_probe(control)
    return server


async def _sent(det_id: str, efforts: list[str], suite: str, *, baseline: bool,
                accept_all: bool) -> tuple[int, int]:
    """(requests the target and baseline relays received, planned_calls)."""
    control = reasoning_control(efforts=efforts, default=None)
    profile = reasoning_profile(control)
    target = TargetConfig(name="target", kind="target", base_url=BASE_URL,
                          api_key="sk-test", model=REASONING_MODEL)
    base_cfg = TargetConfig(name="baseline", kind="baseline", base_url=BASE_URL,
                            api_key="sk-base", model=REASONING_MODEL)
    t_srv = _server(control, accept_all=accept_all)
    b_srv = _server(control, accept_all=False)
    options = AuditOptions(suite=suite)
    async with make_client(target, transport=t_srv.transport) as c, \
            make_client(base_cfg, transport=b_srv.transport) as bc:
        _fit_client(c, profile)
        _fit_client(bc, profile)
        ctx = AuditContext(target=target, client=c, options=options,
                           kb=load_knowledge_base(), profile=profile,
                           baseline=base_cfg if baseline else None,
                           baseline_client=bc if baseline else None)
        detector = DETECTORS[det_id]()
        result = await detector.run(ctx)
    sent = len(t_srv.requests) + len(b_srv.requests)
    assert result.evidence["calls"] == sent
    return sent, detector.planned_calls(options, profile, has_baseline=baseline)


@pytest.mark.parametrize("profile", sorted(PROFILES))
@pytest.mark.parametrize("suite", ["deep", "full"])
@pytest.mark.parametrize("det_id", sorted(DETECTORS))
async def test_planned_calls_are_the_requests_sent(virtual_clock, det_id, suite, profile):
    efforts = PROFILES[profile]
    sent, planned = await _sent(det_id, efforts, suite, baseline=False, accept_all=True)
    assert sent == planned
    if det_id == "reasoning_support":
        unsupported = len(KNOWN_EFFORTS) - sum(e in KNOWN_EFFORTS for e in efforts)
        extra = sum(e not in KNOWN_EFFORTS for e in efforts)
        assert planned == 1 + len(KNOWN_EFFORTS) + extra + unsupported
        honest, _ = await _sent(det_id, efforts, suite, baseline=False, accept_all=False)
        assert honest == 1 + len(KNOWN_EFFORTS) + extra  # nothing to repeat
    if det_id == "reasoning_effort":
        assert planned == 2 * (len(efforts) if suite == "full" else 2)


@pytest.mark.parametrize("profile", sorted(PROFILES))
@pytest.mark.parametrize("det_id", sorted(DETECTORS))
async def test_planned_calls_bound_compare_mode(virtual_clock, det_id, profile):
    sent, planned = await _sent(det_id, PROFILES[profile], "full", baseline=True,
                                accept_all=True)
    if det_id == "reasoning_support":
        # the baseline answers only the levels left open: an upper bound
        assert sent <= planned
    else:
        assert sent == planned


@pytest.mark.parametrize("profile", sorted(PROFILES))
@pytest.mark.parametrize("suite", ["deep", "full"])
async def test_the_dry_run_estimate_is_the_planned_count(monkeypatch, suite, profile):
    """The dry-run rows take each reasoning detector's planned_calls for the
    resolved profile, and keep them out of the compare-mode factor."""
    resolved = reasoning_profile(reasoning_control(efforts=PROFILES[profile], default=None))
    monkeypatch.setattr(cli, "_dry_run_profile", lambda target, kb_dirs: resolved)
    target = TargetConfig(name="target", kind="target", base_url=BASE_URL, model=REASONING_MODEL)
    options = AuditOptions(suite=suite, only=list(DETECTORS))
    plan = cli._build_dry_run_plan(target, options, None, None, "check")
    rows = {r["id"]: r["est_calls"] for r in plan["detectors"]}
    expected = {d: cls.planned_calls(options, resolved, has_baseline=False)
                for d, cls in DETECTORS.items() if d in rows}
    assert rows == expected and plan["estimated_api_calls"] == sum(expected.values())
    base = TargetConfig(name="baseline", kind="baseline", base_url=BASE_URL, model=REASONING_MODEL)
    plan = cli._build_dry_run_plan(target, options, base, None, "compare")
    rows = {r["id"]: r["est_calls"] for r in plan["detectors"]}
    expected = {d: cls.planned_calls(options, resolved, has_baseline=True)
                for d, cls in DETECTORS.items() if d in rows}
    assert rows == expected and plan["estimated_api_calls"] == sum(expected.values())


def test_cost_hints_bound_every_packaged_profile():
    """The static cost_hint is an upper bound for every packaged reasoning
    profile without a baseline (the dry run counts the profile itself)."""
    kb = load_knowledge_base()
    for model in kb.all_models():
        model = model[1] if isinstance(model, tuple) else model
        if not model.reasoning or model.reasoning_control is None:
            continue
        profile = reasoning_profile(model.reasoning_control)
        for suite in ("deep", "full"):
            for cls in DETECTORS.values():
                planned = cls.planned_calls(AuditOptions(suite=suite), profile,
                                            has_baseline=False)
                assert planned <= cls.cost_hint, (model.id, cls.id, suite)


@pytest.mark.parametrize(
    ("model", "suite", "expected"),
    [
        # none/high: the 5 other vocabulary levels may be repeated
        ("mistral-small-2603", "full",
         {"reasoning_support": 13, "reasoning_channel": 2, "reasoning_effort": 4}),
        # a vendor-specific level (ultra) on top of the vocabulary
        ("deepseek-flash", "full",
         {"reasoning_support": 10, "reasoning_channel": 2, "reasoning_effort": 14}),
        ("deepseek-flash", "deep",
         {"reasoning_support": 10, "reasoning_channel": 2, "reasoning_effort": 4}),
        # no profile: the detectors send nothing
        (REASONING_MODEL, "full",
         {"reasoning_support": 0, "reasoning_channel": 0, "reasoning_effort": 0}),
    ],
)
def test_the_cli_dry_run_resolves_the_profile(model, suite, expected):
    from typer.testing import CliRunner

    res = CliRunner().invoke(cli.app, ["check", "--base-url", BASE_URL, "--model", model,
                                       "--suite", suite, "--dry-run", "--json"])
    assert res.exit_code == 0, res.output
    rows = {d["id"]: d["est_calls"] for d in json.loads(res.stdout)["detectors"]}
    assert {d: rows[d] for d in DETECTORS} == expected
