"""The knowledge base's ``reasoning_control`` block (#340): schema rules, the
snapshot hash it must not disturb, the research prompt and the importer."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from ekte import cli
from ekte.knowledge import importer, load_knowledge_base, research
from ekte.knowledge.importer import import_yaml, scan
from ekte.knowledge.research import research_prompt
from ekte.knowledge.schema import (
    DEFAULT_EFFORT_PARAMS,
    KNOWN_EFFORTS,
    ModelProfile,
    ReasoningControl,
)
from ekte.knowledge.snapshot import content_hash, resolved_from_snapshot, snapshot

VALID = {
    "efforts": ["low", "medium", "high"],
    "default": "medium",
    "visible": "summary",
    "params": {"anthropic": "output_config.effort"},
    "extra": {"thinking": {"type": "enabled"}},
    "source": "https://docs.example.test/reasoning",
    "verified": "2026-11",
}


def _rc(**overrides):
    return ReasoningControl(**{**VALID, **overrides})


def _model(rc, reasoning=True):
    return ModelProfile(id="example-reasoner", reasoning=reasoning, reasoning_control=rc)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("EKTE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("EKTE_NO_USER_KB", raising=False)
    monkeypatch.delenv("EKTE_KB_DIR", raising=False)
    return tmp_path


# ----- schema rules --------------------------------------------------------- #
def test_valid_block():
    m = _model(VALID)
    rc = m.reasoning_control
    assert rc is not None and rc.efforts == ["low", "medium", "high"] and rc.visible == "summary"
    assert rc.effort_param("anthropic") == "output_config.effort"
    assert rc.effort_param("openai") == DEFAULT_EFFORT_PARAMS["openai"] == "reasoning_effort"
    assert rc.effort_param("responses") == "reasoning.effort"
    # Only efforts and visible are required.
    minimal = ReasoningControl(efforts=["high"], visible="none")
    assert minimal.default is None and minimal.params == {} and minimal.extra == {} and minimal.source == ""


def test_anthropic_default_path():
    assert DEFAULT_EFFORT_PARAMS["anthropic"] == "output_config.effort"


def _error_locs(exc: ValidationError) -> list[tuple]:
    return [tuple(e["loc"]) for e in exc.errors()]


@pytest.mark.parametrize(("overrides", "loc"), [
    ({"default": "max"}, ("default",)),
    ({"efforts": ["low", "high", "low"]}, ("efforts",)),
    ({"efforts": []}, ("efforts",)),
    ({"efforts": ["Low"]}, ("efforts",)),
    ({"visible": "full"}, ("visible",)),
    ({"params": {"gemini": "effort"}}, ("params", "gemini", "[key]")),
    ({"params": {"openai": "reasoning effort"}}, ("params",)),
    ({"params": {"openai": "reasoning..effort"}}, ("params",)),
    ({"extra": {"output_config": {"effort": "high"}}}, ("extra",)),
    ({"extra": {"reasoning_effort": "high"}}, ("extra",)),
    ({"params": {"openai": "effort_level"}, "extra": {"effort_level": "x"}}, ("extra",)),
    ({"verified": "2026-13"}, ("verified",)),
    ({"verified": "2026-11-01"}, ("verified",)),
    ({"source": "docs.example.test"}, ("source",)),
    ({"unknown": 1}, ("unknown",)),
])
def test_rules(overrides, loc):
    with pytest.raises(ValidationError) as exc:
        _rc(**overrides)
    assert loc in _error_locs(exc.value)


def test_missing_visible_is_an_error():
    with pytest.raises(ValidationError):
        ReasoningControl(efforts=["low"])


def test_extra_may_carry_other_reasoning_fields():
    rc = _rc(extra={"reasoning": {"summary": "auto"}, "thinking": {"type": "enabled"}})
    assert rc.extra["reasoning"] == {"summary": "auto"}


def test_block_needs_a_reasoning_model():
    with pytest.raises(ValidationError) as exc:
        _model(VALID, reasoning=False)
    assert ("reasoning_control",) in _error_locs(exc.value)


def test_unknown_effort_names_are_allowed_by_the_schema():
    assert _rc(efforts=["low", "turbo"], default="turbo").efforts == ["low", "turbo"]


# ----- packaged data -------------------------------------------------------- #
def test_no_packaged_profile_has_a_block_yet():
    kb = load_knowledge_base(include_user=False)
    assert all(m.reasoning_control is None for p in kb.providers.values() for m in p.models)


# ----- snapshot ------------------------------------------------------------- #
# content_hash of the packaged gpt-4o-mini profile, taken before the block
# existed. If an edit to openai.yaml changes it, re-pin from main: the point is
# that adding the field to the schema left the hash alone.
GPT_4O_MINI_HASH = "sha256:6ab0d162c3c0239ede597dd77cd3c4c1a41d4df450b78f24af7f70a83cdfdb36"


def test_snapshot_without_the_block_keeps_its_hash():
    r = load_knowledge_base(include_user=False).resolve("gpt-4o-mini")
    assert r is not None and r.model.reasoning_control is None
    snap = snapshot(r)
    assert "reasoning_control" not in snap["model"]
    assert content_hash(snap) == GPT_4O_MINI_HASH


def test_every_packaged_snapshot_matches_the_dump_without_the_field():
    kb = load_knowledge_base(include_user=False)
    for p in kb.providers.values():
        for m in p.models:
            r = kb.resolve(m.id, p.provider)
            if r is None or r.model.id != m.id:
                continue
            legacy = {
                "provider": r.provider.model_dump(mode="json", exclude={"models"}),
                "model": r.model.model_dump(mode="json", exclude={"reasoning_control"}),
            }
            assert json.dumps(snapshot(r), sort_keys=True) == json.dumps(legacy, sort_keys=True)


def test_snapshot_with_the_block_round_trips():
    base = load_knowledge_base(include_user=False).resolve("o3")
    assert base is not None and base.model.reasoning
    model = base.model.model_copy(update={"reasoning_control": ReasoningControl(**VALID)})
    resolved = base.model_copy(update={"model": model})
    snap = snapshot(resolved)
    assert snap["model"]["reasoning_control"]["efforts"] == VALID["efforts"]
    back = resolved_from_snapshot(json.loads(json.dumps(snap)))
    assert back.model.reasoning_control == model.reasoning_control
    assert content_hash(snapshot(back)) == content_hash(snap)
    assert content_hash(snap) != content_hash(snapshot(base))


# ----- research prompt ------------------------------------------------------ #
def test_research_prompt_lists_the_block():
    text = research_prompt("acme-think-1", "acmeai", load_knowledge_base(include_user=False))
    assert "- reasoning_control (ReasoningControl | None, default None): reasoning models only" in text
    section = text[text.index("Reasoning control fields"):text.index("Fingerprint fields")]
    for name in ReasoningControl.model_fields:
        assert f"  - {name} (" in section
        assert research._RC_HELP[name] in section
    assert "output_config.effort" in section and "xhigh" in section
    # The fingerprint's own `verified` keeps its (empty) help.
    fp = text[text.index("Fingerprint fields"):]
    assert "YYYY-MM the entry was checked" not in fp


# ----- importer ------------------------------------------------------------- #
def _yaml(block: str, reasoning: str = "true") -> str:
    return f"""
provider: acmeai
display_name: Acme AI
base_url_hints: [https://api.acme.test/v1]
models:
- id: acme-think-1
  identity_keywords: [acme]
  reasoning: {reasoning}
  reasoning_control:
{block}
"""


GOOD_BLOCK = """    efforts: [low, medium, high]
    default: medium
    visible: summary
    params: {openai: reasoning_effort}
    extra: {thinking: {type: enabled}}
    source: https://docs.acme.test/reasoning
    verified: 2026-11"""


def test_import_stores_a_valid_block(data_dir):
    result, ids = import_yaml(_yaml(GOOD_BLOCK), origin="import:acme.yaml")
    assert result.ok, result.errors
    assert not result.warnings
    r = load_knowledge_base().resolve("acme-think-1")
    assert r is not None and r.model.reasoning_control is not None
    assert r.model.reasoning_control.default == "medium"
    assert r.model.reasoning_control.extra == {"thinking": {"type": "enabled"}}


@pytest.mark.parametrize(("block", "reasoning", "path"), [
    (GOOD_BLOCK.replace("default: medium", "default: max"), "true", "models[0].reasoning_control.default"),
    (GOOD_BLOCK.replace("visible: summary", "visible: full"), "true", "models[0].reasoning_control.visible"),
    (GOOD_BLOCK.replace("[low, medium, high]", "[low, low, medium]"), "true",
     "models[0].reasoning_control.efforts"),
    (GOOD_BLOCK.replace("verified: 2026-11", "verified: nov 2026"), "true",
     "models[0].reasoning_control.verified"),
    (GOOD_BLOCK, "false", "models[0].reasoning_control"),
])
def test_import_rejects_an_invalid_block_with_its_path(data_dir, block, reasoning, path):
    result = scan(_yaml(block, reasoning))
    assert not result.ok
    assert path in [e["path"] for e in result.errors], result.errors


def test_unknown_effort_name_is_a_warning(data_dir):
    block = GOOD_BLOCK.replace("[low, medium, high]", "[low, medium, turbo]")
    result = scan(_yaml(block))
    assert result.ok, result.errors
    paths = [w["path"] for w in result.warnings]
    assert "models[0].reasoning_control.efforts[2]" in paths


def test_cli_kb_import(data_dir, tmp_path):
    runner = CliRunner()
    good = tmp_path / "good.yaml"
    good.write_text(_yaml(GOOD_BLOCK.replace("[low, medium, high]", "[low, medium, turbo]")), encoding="utf-8")
    out = json.loads(runner.invoke(cli.app, ["kb-import", str(good), "--json"]).stdout)
    assert out["ok"] and out["entry_ids"]
    assert any(w["path"] == "models[0].reasoning_control.efforts[2]" for w in out["warnings"])
    rc = load_knowledge_base().resolve("acme-think-1").model.reasoning_control
    assert rc is not None and rc.efforts == ["low", "medium", "turbo"]

    bad = tmp_path / "bad.yaml"
    bad.write_text(_yaml(GOOD_BLOCK.replace("default: medium", "default: max")), encoding="utf-8")
    res = runner.invoke(cli.app, ["kb-import", str(bad), "--json"])
    assert res.exit_code == 1
    assert any(e["path"] == "models[0].reasoning_control.default" for e in json.loads(res.stdout)["errors"])


# ----- one definition ------------------------------------------------------- #
def test_constants_are_defined_once():
    assert importer.KNOWN_EFFORTS is KNOWN_EFFORTS
    assert research.KNOWN_EFFORTS is KNOWN_EFFORTS
    assert research.DEFAULT_EFFORT_PARAMS is DEFAULT_EFFORT_PARAMS
    assert KNOWN_EFFORTS == ("none", "minimal", "low", "medium", "high", "xhigh", "max")
