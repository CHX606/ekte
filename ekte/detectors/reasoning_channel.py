"""Reasoning channel — does a claimed reasoning model reason, and does its
reasoning come back the way the claimed model's native API returns it?

Two identity questions from the same two samples at high effort:

- **Presence (collapse):** a non-reasoning substitute behind a reasoning claim
  (the ``downgrade.reasoning-collapse`` trick) shows no reasoning signal at all:
  no itemized reasoning tokens, no reasoning text and no output tokens far
  above the visible answer.
- **Shape:** raw reasoning text from a model whose native API never returns
  reasoning text points to a different (typically open) model; no text where
  the native API returns it points to a relay or protocol translation that
  drops it (weak evidence).

The prompt is the shared nonce-derived puzzle of
:mod:`ekte.detectors.reasoning_probe`, which also holds every rule. HIGH needs
the knowledge-base reference and both samples; a baseline that shows the same
behaviour turns a finding into "not assessed" or "matches".
"""

from __future__ import annotations

import asyncio
from typing import Any

from ekte.clients import detect_api
from ekte.context import AuditContext
from ekte.detectors import advice
from ekte.detectors.base import Detector, register
from ekte.detectors.reasoning_probe import (
    Puzzle,
    make_puzzle,
    output_limit,
    output_tokens,
    probe_level,
    puzzle_correct,
    reported_reasoning_tokens,
    returns_reasoning_text,
    shows_reasoning,
    usable,
)
from ekte.detectors.scale import Scale, outcome
from ekte.models import (
    CompletionOutcome,
    DetectorResult,
    Dimension,
    RequestSpec,
    Severity,
    Status,
)

PRESENCE = "reasoning_channel.presence"
SHAPE = "reasoning_channel.shape"
APPLICABLE = "reasoning_channel.applicable"

_NOT_ASSESSED = ("A sample failed, or the baseline shows no reasoning either; "
                 "not counted.")

SCALE = Scale(
    outcome(PRESENCE, "present", 100.0, Status.PASS,
            label="The claimed reasoning model shows a reasoning signal at high effort."),
    outcome(PRESENCE, "absent", 0.0, Status.FAIL, Severity.HIGH,
            label="No reasoning signal in either sample at high effort: a non-reasoning "
            "model is served."),
    outcome(PRESENCE, "not_assessed", None, Status.INCONCLUSIVE, Severity.LOW,
            label=_NOT_ASSESSED),
    outcome(SHAPE, "matches", 100.0, Status.PASS,
            label="Reasoning text is returned or withheld as the claimed model's native "
            "API does."),
    outcome(SHAPE, "unexpected_text", 0.0, Status.FAIL, Severity.HIGH,
            label="Reasoning text was returned where the claimed model's native API "
            "returns none: another model is served."),
    outcome(SHAPE, "stripped", 70.0, Status.WARN, Severity.LOW,
            label="Reasoning text was expected but missing: a relay or protocol "
            "translation may drop it."),
    outcome(SHAPE, "not_assessed", None, Status.INCONCLUSIVE, Severity.LOW,
            label="No reasoning was confirmed, so its shape was not judged; not counted."),
    outcome(APPLICABLE, "not_claimed", None, Status.INFO,
            label="The profile does not claim a reasoning model, so no reasoning probe "
            "was sent."),
    outcome(APPLICABLE, "no_reference", None, Status.INFO,
            label="The knowledge base has no reasoning control reference for this model, "
            "so no reasoning probe was sent."),
)

_PRESENCE_TITLES = {
    "present": "Reasoning present",
    "absent": "No reasoning at high effort",
    "not_assessed": "Reasoning presence not assessed",
}
_SHAPE_TITLES = {
    "matches": "Reasoning output as expected",
    "unexpected_text": "Unexpected reasoning text",
    "stripped": "Reasoning text missing",
    "not_assessed": "Reasoning output not assessed",
}
_APPLICABLE_TITLES = {
    "not_claimed": "Reasoning not claimed — skipped",
    "no_reference": "No reasoning reference — skipped",
}

SAMPLES = 2
# Room to think: a genuine reasoning model is never cut off before it answers.
_OUTPUT_LIMIT = 8192


def judge_presence(
    target: list[CompletionOutcome], baseline: list[CompletionOutcome] | None = None
) -> str:
    """``present`` / ``absent`` / ``not_assessed`` from the target's samples
    (both must be usable) and, in compare mode, the baseline's: a baseline
    that shows no reasoning either means the probe does not discriminate."""
    if len(target) < SAMPLES or not all(usable(o) for o in target):
        return "not_assessed"
    if any(shows_reasoning(o) for o in target):
        return "present"
    if baseline is not None:
        base_ok = [o for o in baseline if usable(o)]
        if base_ok and not any(shows_reasoning(o) for o in base_ok):
            return "not_assessed"
    return "absent"


def _kinds(samples: list[CompletionOutcome]) -> set[str]:
    return {k for o in samples for k in o.reasoning_kinds}


def judge_shape(
    presence: str,
    visible: str,
    target: list[CompletionOutcome],
    baseline: list[CompletionOutcome] | None = None,
) -> str:
    """``matches`` / ``unexpected_text`` / ``stripped`` / ``not_assessed``.

    ``visible`` is the knowledge base's ``reasoning_control.visible``. Raw
    against summary text is not scored. A baseline returning text in the same
    channel as the target shows the reference is stale: ``matches``.

    Only readable text counts as unexpected: an encrypted reasoning block
    (Anthropic ``redacted_thinking``) carries none, but it is reasoning returned
    in the native form, so it is never ``stripped`` either."""
    if presence != "present":
        return "not_assessed"
    text = any(o.reasoning_chars > 0 for o in target)
    if visible == "none" and text:
        if baseline is not None and _kinds(target) & _kinds([o for o in baseline if o.ok]):
            return "matches"
        return "unexpected_text"
    if visible in ("raw", "summary") and not any(returns_reasoning_text(o) for o in target):
        return "stripped"
    return "matches"


def _sample_evidence(o: CompletionOutcome, puzzle: Puzzle) -> dict[str, Any]:
    reported, local = output_tokens(o)
    return {
        "status_code": o.status_code,
        "reasoning_tokens": reported_reasoning_tokens(o),
        "reasoning_chars": o.reasoning_chars,
        "reasoning_kinds": list(o.reasoning_kinds),
        "output_tokens_reported": reported,
        "output_tokens_estimated": local,
        "latency_ms": None if o.duration_ms is None else round(o.duration_ms, 1),
        "shows_reasoning": shows_reasoning(o),
        # informational only, never scored
        "answer_correct": puzzle_correct(puzzle, o.content) if o.ok else None,
    }


@register
class ReasoningChannelDetector(Detector):
    id = "reasoning_channel"
    name = "Reasoning channel"
    dimension = Dimension.MODEL_IDENTITY
    min_suite = "deep"
    cost_hint = SAMPLES  # twice that in compare mode

    async def run(self, ctx: AuditContext) -> DetectorResult:
        result = self.new_result(scoring=SCALE.scoring())
        model = ctx.profile.model if ctx.profile else None
        control_ref = model.reasoning_control if model else None
        if model is None or not model.reasoning or control_ref is None:
            key = "not_claimed" if model is not None and not model.reasoning else "no_reference"
            result.findings.append(
                SCALE.finding(
                    APPLICABLE,
                    key,
                    calls=[],
                    title=_APPLICABLE_TITLES[key],
                    summary=SCALE.get(APPLICABLE, key).label,
                    evidence={"has_profile": model is not None,
                              "reasoning": bool(model and model.reasoning)},
                )
            )
            result.status = Status.INFO
            result.score = None
            return result

        level = probe_level(control_ref)
        puzzle = make_puzzle(ctx.run_nonce)
        protocol = detect_api(ctx.target)
        calls = 0

        async def send(client: Any, chat: bool) -> CompletionOutcome:
            nonlocal calls
            calls += 1
            # The output limit in the field this vendor takes (#369).
            limit, limit_body = output_limit(
                chat, getattr(client, "unsupported_params", set()), _OUTPUT_LIMIT)
            return await client.complete(
                RequestSpec(
                    messages=[{"role": "user", "content": puzzle.prompt}],
                    temperature=None,
                    reasoning_retry=False,
                    reasoning_effort=level,
                    stream=False,
                    max_tokens=limit,
                    extra_body=limit_body,
                )
            )

        chat = protocol == "openai"
        target = list(await asyncio.gather(*(send(ctx.client, chat) for _ in range(SAMPLES))))
        baseline: list[CompletionOutcome] | None = None
        if ctx.baseline_client is not None and ctx.baseline is not None:
            base_chat = detect_api(ctx.baseline) == "openai"
            baseline = list(await asyncio.gather(
                *(send(ctx.baseline_client, base_chat) for _ in range(SAMPLES))
            ))
            if not any(usable(o) for o in baseline):
                baseline = None
            result.baseline_compared = baseline is not None

        presence = judge_presence(target, baseline)
        shape = judge_shape(presence, control_ref.visible, target, baseline)
        samples = [_sample_evidence(o, puzzle) for o in target]
        common: dict[str, Any] = {"level": level, "visible": control_ref.visible,
                                  "samples": samples}
        if baseline is not None:
            common["baseline_samples"] = [_sample_evidence(o, puzzle) for o in baseline]

        failed = next((o for o in target if not usable(o)), None)
        presence_rec: str | None = None
        if presence == "absent":
            presence_rec = ("A claimed reasoning model that never reasons at high effort is "
                            "a substitute: ask the relay which model it serves.")
        elif presence == "not_assessed" and failed is not None:
            presence_rec = advice.failure_advice(failed)
        result.findings.append(SCALE.finding(
            PRESENCE, presence, calls=target, title=_PRESENCE_TITLES[presence],
            summary=f"Effort {level}: {SCALE.get(PRESENCE, presence).label}",
            evidence={**common, "outcome": presence}, recommendation=presence_rec,
        ))
        shape_rec: str | None = None
        if shape == "unexpected_text":
            shape_rec = ("The claimed model's native API returns no reasoning text: ask the "
                         "relay which model it serves.")
        elif shape == "stripped":
            shape_rec = ("A relay that passes the reasoning output through lets you see "
                         "what the model thought.")
        result.findings.append(SCALE.finding(
            SHAPE, shape, calls=target, title=_SHAPE_TITLES[shape],
            summary=f"Expected reasoning text: {control_ref.visible}. "
                    f"{SCALE.get(SHAPE, shape).label}",
            evidence={"outcome": shape, "visible": control_ref.visible,
                      "text_returned": any(returns_reasoning_text(o) for o in target),
                      "kinds": sorted(_kinds(target))},
            recommendation=shape_rec,
        ))
        result.evidence.update({
            "level": level,
            "visible": control_ref.visible,
            "protocol": protocol,
            "presence": presence,
            "shape": shape,
            "puzzle_answer": puzzle.answer,
            "calls": calls,
        })
        result.score = Scale.mean(result.findings)
        result.status = Scale.roll_up(result.findings)
        return result
