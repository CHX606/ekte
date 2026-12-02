"""Reasoning channel — does a claimed reasoning model reason, and does its
reasoning come back the way the claimed model's native API returns it?

Two identity questions from the same two samples at high effort:

- **Presence (collapse):** a non-reasoning substitute behind a reasoning claim
  (the ``downgrade.reasoning-collapse`` trick) shows no reasoning signal at all:
  no itemized reasoning tokens, no reasoning text and no output tokens far
  above the visible answer. Reasoning tokens the answer came back too fast to
  have produced are not credited (``implausible``, MEDIUM at most, #370): a
  relay can write any number into the usage, not the time it took.
- **Shape:** raw reasoning text from a model whose native API never returns
  reasoning text points to a different (typically open) model; no text where
  the native API returns it points to a relay or protocol translation that
  drops it (weak evidence). Only raw text in both samples is HIGH: text of the
  size of the reasoning the usage claims, or on a raw-only channel of the
  native protocol. Summary-sized text, or text in one sample, may come from a
  relay that adds summaries (``summary_text``, not counted, #365).

The puzzle's answer is recorded but not scored: a strong non-reasoning model
solves a small remainder puzzle too, and a genuine reasoning model may slip or
run into the output limit, so correctness tells the two apart in neither
direction; the timing check is what catches a substitute that fakes the usage.

The prompt is the shared nonce-derived puzzle of
:mod:`ekte.detectors.reasoning_probe`, which also holds every rule. HIGH needs
the knowledge-base reference and both samples; a baseline that shows the same
behaviour turns a finding into "not assessed" or "matches".
"""

from __future__ import annotations

import asyncio
from typing import Any

from ekte.clients import detect_api
from ekte.config import AuditOptions
from ekte.context import AuditContext
from ekte.detectors import advice
from ekte.detectors.base import Detector, register
from ekte.detectors.reasoning_probe import (
    BILLING_CEILING_TPS,
    Puzzle,
    billing_ceiling,
    make_puzzle,
    output_limit,
    output_tokens,
    probe_level,
    profile_control,
    puzzle_correct,
    raw_text,
    reported_reasoning_tokens,
    returns_reasoning_text,
    shows_reasoning,
    timing_plausible,
    timing_rate,
    usable,
)
from ekte.detectors.scale import Scale, outcome
from ekte.knowledge.schema import ResolvedProfile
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
    outcome(PRESENCE, "implausible", 30.0, Status.WARN, Severity.MEDIUM,
            label="Reasoning tokens were reported, but the answer came back too fast to "
            "have produced them: the reported reasoning is not credited."),
    outcome(PRESENCE, "not_assessed", None, Status.INCONCLUSIVE, Severity.LOW,
            label=_NOT_ASSESSED),
    outcome(SHAPE, "matches", 100.0, Status.PASS,
            label="Reasoning text is returned or withheld as the claimed model's native "
            "API does."),
    outcome(SHAPE, "unexpected_text", 0.0, Status.FAIL, Severity.HIGH,
            label="Raw reasoning text was returned in both samples where the claimed "
            "model's native API returns none: another model is served."),
    outcome(SHAPE, "summary_text", None, Status.INFO,
            label="Reasoning text was returned where the claimed model's native API "
            "returns none, but only summary-sized or in one sample: a relay may add "
            "summaries; not counted."),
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
    "implausible": "Reported reasoning too fast",
    "not_assessed": "Reasoning presence not assessed",
}
_SHAPE_TITLES = {
    "matches": "Reasoning output as expected",
    "unexpected_text": "Unexpected reasoning text",
    "summary_text": "Unexpected summary text",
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
    target: list[CompletionOutcome],
    baseline: list[CompletionOutcome] | None = None,
    *,
    ceiling: float = BILLING_CEILING_TPS,
) -> str:
    """``present`` / ``implausible`` / ``absent`` / ``not_assessed`` from the
    target's samples (both must be usable) and, in compare mode, the
    baseline's: a baseline that shows no reasoning either means the probe does
    not discriminate.

    ``implausible``: a sample claims reasoning tokens faster than ``ceiling``
    tokens per second (:func:`timing_plausible`); the claim is not credited,
    whatever else the samples show, and never makes a HIGH (#370)."""
    if len(target) < SAMPLES or not all(usable(o) for o in target):
        return "not_assessed"
    if not all(timing_plausible(o, ceiling) for o in target):
        return "implausible"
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
    *,
    protocol: str | None = None,
    native: bool = False,
) -> str:
    """``matches`` / ``unexpected_text`` / ``summary_text`` / ``stripped`` /
    ``not_assessed``.

    ``visible`` is the knowledge base's ``reasoning_control.visible``. Text
    where it is ``none`` is ``unexpected_text`` only when every sample returns
    raw text (:func:`~ekte.detectors.reasoning_probe.raw_text`; ``protocol``
    and ``native`` say whether a raw-only channel counts); summary-sized text,
    or text in one sample, is ``summary_text`` (#365). Raw against summary
    text is not scored otherwise. A baseline returning text in the same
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
        if all(raw_text(o, protocol, native=native) for o in target):
            return "unexpected_text"
        return "summary_text"
    if visible in ("raw", "summary") and not any(returns_reasoning_text(o) for o in target):
        return "stripped"
    return "matches"


def _sample_evidence(
    o: CompletionOutcome, puzzle: Puzzle, protocol: str, native: bool
) -> dict[str, Any]:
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
        "claimed_tokens_per_s": None if (r := timing_rate(o)) is None else round(r, 1),
        "raw_text": raw_text(o, protocol, native=native),
        # informational only, never scored
        "answer_correct": puzzle_correct(puzzle, o.content) if o.ok else None,
    }


@register
class ReasoningChannelDetector(Detector):
    id = "reasoning_channel"
    name = "Reasoning channel"
    dimension = Dimension.MODEL_IDENTITY
    min_suite = "deep"
    cost_hint = SAMPLES  # twice that in compare mode (planned_calls)

    @classmethod
    def planned_calls(cls, options: AuditOptions, profile: ResolvedProfile | None, *,
                      has_baseline: bool) -> int:
        """Two samples at one level, and two on the baseline in compare mode;
        none without a reference (#371)."""
        if profile_control(profile) is None:
            return 0
        return SAMPLES * (2 if has_baseline else 1)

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

        # The timing ceiling: 3 x the baseline's own fastest claimed rate in
        # compare mode, else 3 x the profile's decode rate, else a constant.
        base_rates = [r for o in baseline or [] if (r := timing_rate(o)) is not None]
        perf = model.performance
        ceiling, ceiling_source = billing_ceiling(
            perf.decode_tps if perf else None, max(base_rates) if base_rates else None)
        native = ctx.profile is not None and protocol in ctx.profile.native_protocols()
        presence = judge_presence(target, baseline, ceiling=ceiling)
        shape = judge_shape(presence, control_ref.visible, target, baseline,
                            protocol=protocol, native=native)
        samples = [_sample_evidence(o, puzzle, protocol, native) for o in target]
        common: dict[str, Any] = {"level": level, "visible": control_ref.visible,
                                  "samples": samples, "ceiling_tps": round(ceiling, 1),
                                  "ceiling_source": ceiling_source,
                                  "answers_correct": sum(
                                      1 for o in target if o.ok
                                      and puzzle_correct(puzzle, o.content))}
        if baseline is not None:
            common["baseline_samples"] = [_sample_evidence(o, puzzle, protocol, native)
                                          for o in baseline]

        failed = next((o for o in target if not usable(o)), None)
        presence_rec: str | None = None
        if presence == "absent":
            presence_rec = ("A claimed reasoning model that never reasons at high effort is "
                            "a substitute: ask the relay which model it serves.")
        elif presence == "implausible":
            presence_rec = ("The usage reports reasoning the response time cannot account "
                            "for: ask the relay which model it serves and how it counts "
                            "reasoning tokens.")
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
                      "raw_text": [raw_text(o, protocol, native=native) for o in target],
                      "native_protocol": native,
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
