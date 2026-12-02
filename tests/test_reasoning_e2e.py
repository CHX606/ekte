"""End-to-end: the reasoning audit (#339) inside a whole audit (#346).

``run_audit`` against the mock relay with a knowledge-base profile of a
reasoning model: which suites run the three reasoning detectors, the honest
relay, two dishonest ones, the score regression for a profile without
``reasoning_control``, the dry-run plan and the re-score of an evidence file
recorded before the detectors existed.
"""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ekte import replay
from ekte.clients import make_client as real_client
from ekte.config import AuditOptions
from ekte.models import TargetConfig
from ekte.runner import run_audit
from tests._helpers import BASE_URL, REASONING_MODEL, MockServer, reasoning_control

FIXTURES = Path(__file__).parent / "fixtures"
REASONING = ("reasoning_support", "reasoning_channel", "reasoning_effort")
CONTROL_YAML = (
    "    reasoning_control:\n"
    "      efforts: [low, medium, high]\n"
    "      default: medium\n"
    "      visible: none\n"
)


def _kb(tmp_path: Path, *, control: bool = True) -> Path:
    kb = tmp_path / "kb"
    kb.mkdir(exist_ok=True)
    (kb / "reasoner.yaml").write_text(
        f"provider: openai\nmodels:\n  - id: {REASONING_MODEL}\n    reasoning: true\n"
        + (CONTROL_YAML if control else "")
    )
    return kb


async def _audit(
    monkeypatch: pytest.MonkeyPatch,
    kb: Path,
    suite: str,
    *,
    skip: tuple[str, ...] = (),
    **knobs: Any,
) -> tuple[dict[str, Any], MockServer]:
    """One audit of a relay serving the reasoning model (knobs: dishonesty);
    the report as JSON and the relay."""
    server = MockServer.for_reasoning(reasoning_control(), **knobs)
    monkeypatch.setattr(
        "ekte.runner.make_client",
        lambda config, **_: real_client(config, transport=server.transport),
    )
    report = await run_audit(
        TargetConfig(name="t", kind="target", base_url=BASE_URL, model=REASONING_MODEL),
        AuditOptions(suite=suite, skip=list(skip)),
        kb_dirs=[kb],
        use_user_kb=False,
        run_nonce="e2e",
    )
    return json.loads(report.model_dump_json()), server


def _detectors(report: dict) -> dict[str, dict]:
    return {d["id"]: d for d in report["detectors"]}


def _dimensions(report: dict) -> dict[str, float | None]:
    return {d["dimension"]: d["score"] for d in report["dimensions"]}


def _outcomes(detector: dict) -> dict[str, str | None]:
    return {f["id"]: f["outcome"] for f in detector["findings"]}


# --------------------------------------------------------------------------- #
# Suites
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("suite", "expected"),
    [
        ("smoke", set()),
        ("standard", {"reasoning_support"}),
        ("deep", set(REASONING)),
        ("full", set(REASONING)),
    ],
)
async def test_each_suite_runs_its_reasoning_detectors(
    monkeypatch, virtual_clock, tmp_path, suite, expected
):
    report, server = await _audit(monkeypatch, _kb(tmp_path), suite)
    assert set(_detectors(report)) & set(REASONING) == expected
    if not expected:
        # smoke sends no effort level at all
        assert all(entry["effort_sent"] is None for entry in server.reasoning_log)


@pytest.mark.parametrize(
    ("suite", "levels"), [("deep", ["low", "high"]), ("full", ["low", "medium", "high"])]
)
async def test_full_runs_the_effort_ladder_over_every_level(
    monkeypatch, virtual_clock, tmp_path, suite, levels
):
    report, _ = await _audit(monkeypatch, _kb(tmp_path), suite)
    effort = _detectors(report)["reasoning_effort"]
    assert effort["evidence"]["levels"] == levels
    assert effort["evidence"]["calls"] == 2 * len(levels)


# --------------------------------------------------------------------------- #
# Honest and dishonest relays
# --------------------------------------------------------------------------- #
async def test_an_honest_relay_passes_and_changes_no_other_score(
    monkeypatch, virtual_clock, tmp_path
):
    kb = _kb(tmp_path)
    report, _ = await _audit(monkeypatch, kb, "deep")
    without, _ = await _audit(monkeypatch, kb, "deep", skip=REASONING)
    detectors = _detectors(report)
    assert {d: detectors[d]["status"] for d in REASONING} == dict.fromkeys(REASONING, "pass")
    assert not set(REASONING) & set(_detectors(without))
    # every other detector judged exactly as without the reasoning checks
    others = {k: (v["status"], v["score"]) for k, v in detectors.items() if k not in REASONING}
    assert others == {k: (v["status"], v["score"]) for k, v in _detectors(without).items()}
    v, w = report["verdict"], without["verdict"]
    assert (v["overall_score"], v["risk_level"]) == (w["overall_score"], w["risk_level"])
    dims, dims_without = _dimensions(report), _dimensions(without)
    # Model identity and Capability gain the new 100-point passes; the mock
    # relay's own capability gaps (no tool calling) keep Capability below
    # 100, so only there the passes lift the dimension mean.
    assert dims["model_identity"] == dims_without["model_identity"] == 100.0
    assert dims["capability"] >= dims_without["capability"]
    hosts = {"model_identity", "capability"}
    assert {k: s for k, s in dims.items() if k not in hosts} == {
        k: s for k, s in dims_without.items() if k not in hosts
    }


async def test_reasoning_collapse_is_a_high_model_identity_finding(
    monkeypatch, virtual_clock, tmp_path
):
    report, _ = await _audit(monkeypatch, _kb(tmp_path), "deep", reasoning_collapse=True)
    channel = _detectors(report)["reasoning_channel"]
    presence = next(f for f in channel["findings"] if f["id"] == "reasoning_channel.presence")
    assert (presence["status"], presence["severity"]) == ("fail", "high")
    assert channel["dimension"] == "model_identity"
    verdict = report["verdict"]
    assert verdict["risk_level"] == "high"
    assert "model_identity" in verdict["drivers"]
    # the verdict names the finding first among its key findings
    assert verdict["key_findings"][0] == presence["title"]


async def test_a_relay_that_strips_the_effort_is_caught_without_a_high(
    monkeypatch, virtual_clock, tmp_path
):
    report, _ = await _audit(monkeypatch, _kb(tmp_path), "deep", strip_effort=True)
    detectors = _detectors(report)
    findings = [f for d in REASONING for f in detectors[d]["findings"]]
    assert not [f for f in findings if f["severity"] in ("high", "critical")]
    assert _outcomes(detectors["reasoning_support"])["reasoning_support.control"] == "not_validated"
    assert _outcomes(detectors["reasoning_effort"])["reasoning_effort.effect.high"] == "flat"


# --------------------------------------------------------------------------- #
# Regression: a profile without reasoning_control scores as before #343
# --------------------------------------------------------------------------- #
async def test_a_profile_without_reasoning_control_scores_as_before_the_feature(
    monkeypatch, virtual_clock, tmp_path
):
    """The fixture is the same full audit recorded with the code before the
    first reasoning detector landed (#343)."""
    before = json.loads(
        (FIXTURES / "reasoning_regression" / "full_without_control.json").read_text()
    )
    report, server = await _audit(monkeypatch, _kb(tmp_path, control=False), "full")
    verdict = report["verdict"]
    assert verdict["overall_score"] == before["overall_score"]
    assert verdict["uncapped_score"] == before["uncapped_score"]
    assert verdict["risk_level"] == before["risk_level"]
    assert _dimensions(report) == before["dimensions"]
    scores = {k: [v["status"], v["score"]] for k, v in _detectors(report).items()}
    assert {k: v for k, v in scores.items() if k in before["detectors"]} == before["detectors"]
    # the new detectors: "no reference", not scored, nothing sent
    assert {k: v for k, v in scores.items() if k not in before["detectors"]} == {
        d: ["info", None] for d in REASONING
    }
    assert all(entry["effort_sent"] is None for entry in server.reasoning_log)


# --------------------------------------------------------------------------- #
# Dry run and re-score
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("suite", "effort_calls"), [("deep", 4), ("full", 10)])
def test_the_dry_run_lists_the_reasoning_detectors_with_their_cost(suite, effort_calls):
    from typer.testing import CliRunner

    from ekte.cli import app

    # gpt-5.5: none/low/medium/high/xhigh (#371: counted from the profile;
    # tests/test_reasoning_cost.py checks the counts against the mock relay)
    res = CliRunner().invoke(
        app,
        ["check", "--base-url", BASE_URL, "--model", "gpt-5.5",
         "--suite", suite, "--dry-run", "--json"],
    )
    assert res.exit_code == 0, res.output
    rows = {d["id"]: d for d in json.loads(res.stdout)["detectors"]}
    assert {d: rows[d]["est_calls"] for d in REASONING} == {
        "reasoning_support": 10, "reasoning_channel": 2, "reasoning_effort": effort_calls,
    }
    assert rows["reasoning_support"]["min_suite"] == "standard"
    assert rows["reasoning_channel"]["min_suite"] == rows["reasoning_effort"]["min_suite"] == "deep"


def test_an_evidence_file_recorded_before_the_reasoning_detectors_rescores(tmp_path):
    """A deep audit of a profile *with* ``reasoning_control``, recorded before
    #343: the new detectors' requests have no recorded answer, so they end
    inconclusive (``replay.missing``), never as errors; nothing else moves."""
    src = FIXTURES / "replay_pre_reasoning_deep"
    path = tmp_path / "evidence.jsonl.zst"
    shutil.copy(src / "evidence.jsonl.zst", path)
    before = json.loads((src / "report.json").read_text(encoding="utf-8"))
    after = json.loads(asyncio.run(replay.rescore(before, path)).model_dump_json())
    assert after["rescored_from"]["unused"] == 0
    assert set(after["rescored_from"]["missing"]) == set(REASONING)
    old = {d["id"]: (d["status"], d["score"]) for d in before["detectors"]}
    new = _detectors(after)
    for d in REASONING:
        assert d not in old
        assert new[d]["status"] in ("inconclusive", "info"), d
        assert new[d]["error"] is None
        assert "replay.missing" in {f["id"] for f in new[d]["findings"]}
    assert {k: (v["status"], v["score"]) for k, v in new.items() if k in old} == old
    v, b = after["verdict"], before["verdict"]
    assert (v["overall_score"], v["risk_level"]) == (b["overall_score"], b["risk_level"])
