"""Reasoning effort support — does the endpoint accept exactly the effort levels
the claimed model accepts?

Which effort levels a reasoning model takes differs between models of the same
vendor, so sending every level and comparing accepted against refused with the
knowledge base (``reasoning_control.efforts``) is cheap, near-deterministic
model-level identity evidence. An invalid control value first tells a relay
that forwards the parameter to a validating endpoint from one that strips it:
only behind a validating endpoint does an accepted level prove anything.

Each level is one subject of the parametrized check ``reasoning_support.level``;
the judgement lives in :mod:`ekte.detectors.reasoning_probe`. HIGH needs the
knowledge-base reference, a validated control and a reproduced 2xx.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ekte import prompts
from ekte.clients import detect_api
from ekte.context import AuditContext
from ekte.detectors import advice
from ekte.detectors.base import Detector, register
from ekte.detectors.helpers import stable_marker
from ekte.detectors.reasoning_probe import (
    CONTROL_VALUE,
    classify_control,
    classify_level,
    is_candidate,
    levels_to_probe,
)
from ekte.detectors.scale import Scale, outcome
from ekte.detectors.wire_attrs import is_rejection
from ekte.models import (
    CompletionOutcome,
    DetectorResult,
    Dimension,
    Finding,
    RequestSpec,
    Severity,
    Status,
)
from ekte.utils.redact import redact_text

CONTROL = "reasoning_support.control"
LEVEL = "reasoning_support.level"
APPLICABLE = "reasoning_support.applicable"

_NO_RESPONSE = "Server error or no response; not counted."

SCALE = Scale(
    outcome(CONTROL, "validated", None, Status.INFO,
            label="The invalid effort value was rejected with a 4xx: the parameter reaches "
            "a validating endpoint; not counted."),
    outcome(CONTROL, "not_validated", 60.0, Status.WARN, Severity.LOW,
            label="The invalid effort value was accepted: the relay strips the parameter "
            "or does not validate it."),
    outcome(CONTROL, "no_response", None, Status.INCONCLUSIVE, Severity.LOW,
            label=_NO_RESPONSE),
    outcome(LEVEL, "accepted", 100.0, Status.PASS,
            label="A level the knowledge base lists was accepted."),
    outcome(LEVEL, "refused", 100.0, Status.PASS,
            label="A level the knowledge base does not list was refused with a 4xx."),
    outcome(LEVEL, "rejected", 30.0, Status.WARN, Severity.MEDIUM,
            label="A level the knowledge base lists was rejected with a 4xx, with no "
            "baseline to compare."),
    outcome(LEVEL, "dropped_by_relay", 15.0, Status.FAIL, Severity.MEDIUM,
            label="A level the knowledge base lists was rejected with a 4xx, while the "
            "baseline accepts it."),
    outcome(LEVEL, "model_limit", None, Status.INFO,
            label="A level the knowledge base lists was rejected by the baseline too: a "
            "limit of the model; not counted."),
    outcome(LEVEL, "accepted_unsupported", 0.0, Status.FAIL, Severity.HIGH,
            label="A level the claimed model refuses was accepted on two calls, while the "
            "invalid value was rejected: another model is served."),
    outcome(LEVEL, "unverifiable", None, Status.INCONCLUSIVE, Severity.LOW,
            label="A level the knowledge base does not list was accepted, but so was the "
            "invalid value, so this proves nothing; not counted."),
    outcome(LEVEL, "unstable", None, Status.INCONCLUSIVE, Severity.LOW,
            label="A level the claimed model refuses was accepted once, but not on the "
            "repeat; not counted."),
    outcome(LEVEL, "no_response", None, Status.INCONCLUSIVE, Severity.LOW,
            label=_NO_RESPONSE),
    outcome(APPLICABLE, "not_claimed", None, Status.INFO,
            label="The profile does not claim a reasoning model, so no effort level "
            "was sent."),
    outcome(APPLICABLE, "no_reference", None, Status.INFO,
            label="The knowledge base has no reasoning control reference for this model, "
            "so no effort level was sent."),
    titles={LEVEL: "Reasoning effort levels"},
)

_CONTROL_TITLES = {
    "validated": "Effort parameter validated",
    "not_validated": "Effort parameter not validated",
    "no_response": "Effort parameter check got no response",
}
_APPLICABLE_TITLES = {
    "not_claimed": "Reasoning not claimed — skipped",
    "no_reference": "No reasoning reference — skipped",
}

# Probes in flight at once, as protocol_request.
_CONCURRENCY = 3
# Room to think before the one-word answer: a level is never rejected because
# its budget is too small for its thinking.
_OUTPUT_LIMIT = 1024
_PREVIEW = 120


def _finish(result: DetectorResult) -> DetectorResult:
    result.score = Scale.mean(result.findings)
    result.status = Scale.roll_up(result.findings)
    return result


@register
class ReasoningSupportDetector(Detector):
    id = "reasoning_support"
    name = "Reasoning effort support"
    dimension = Dimension.MODEL_IDENTITY
    min_suite = "standard"
    cost_hint = 9  # the control, 7 known levels and one repeat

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

        protocol = detect_api(ctx.target)
        param_path = getattr(ctx.client, "effort_param", None)
        prompt = prompts.text(
            "reasoning_support.probe", nonce=stable_marker("reasoning_support", ctx.run_nonce)
        )
        # Chat Completions reasoning models refuse max_tokens.
        chat = protocol == "openai"
        sem = asyncio.Semaphore(_CONCURRENCY)
        calls = 0

        async def send(client: Any, effort: str) -> CompletionOutcome:
            nonlocal calls
            calls += 1
            spec = RequestSpec(
                messages=[{"role": "user", "content": prompt}],
                temperature=None,
                # The rejection is the measurement: no adapting, no repeat.
                exact_params=True,
                reasoning_retry=False,
                reasoning_effort=effort,
                max_tokens=None if chat else _OUTPUT_LIMIT,
                extra_body={"max_completion_tokens": _OUTPUT_LIMIT} if chat else {},
            )
            async with sem:
                return await client.complete(spec)

        control_out = await send(ctx.client, CONTROL_VALUE)
        control = classify_control(control_out)
        levels = levels_to_probe(control_ref)
        supported = set(control_ref.efforts)
        outs = dict(zip(levels, await asyncio.gather(*(send(ctx.client, lv) for lv in levels)),
                        strict=True))

        candidates = [lv for lv in levels if is_candidate(lv in supported, outs[lv], control)]
        repeats = dict(zip(candidates,
                           await asyncio.gather(*(send(ctx.client, lv) for lv in candidates)),
                           strict=True))

        # A trusted baseline on the same protocol tells a relay that drops a
        # level from a model that never took it.
        baseline: dict[str, CompletionOutcome] = {}
        open_levels = [
            lv for lv in levels
            if classify_level(lv in supported, outs[lv], control=control,
                              repeat=repeats.get(lv)) not in ("accepted", "refused")
        ]
        if open_levels and ctx.baseline_client is not None and ctx.baseline is not None \
                and detect_api(ctx.baseline) == protocol:
            base_outs = await asyncio.gather(
                *(send(ctx.baseline_client, lv) for lv in open_levels)
            )
            baseline = dict(zip(open_levels, base_outs, strict=True))
            result.baseline_compared = any(o.ok or is_rejection(o) for o in base_outs)

        secrets_: list[str | None] = [ctx.target.api_key]
        result.findings.append(self._control_finding(control, control_out, secrets_))
        table: dict[str, str] = {}
        for lv in levels:
            key = classify_level(lv in supported, outs[lv], control=control,
                                 repeat=repeats.get(lv), baseline=baseline.get(lv))
            table[lv] = key
            result.findings.append(self._level_finding(
                lv, key, lv in supported, outs[lv], repeats.get(lv), baseline.get(lv), secrets_
            ))
        result.evidence.update({
            "levels_probed": table,
            "control": control,
            "protocol": protocol,
            "param_path": param_path,
            "calls": calls,
        })
        return _finish(result)

    @staticmethod
    def _control_finding(key: str, out: CompletionOutcome, secrets_: list[str | None]) -> Finding:
        evidence: dict[str, Any] = {"value": CONTROL_VALUE, "status_code": out.status_code}
        if out.error_message and not out.ok:
            evidence["error"] = redact_text(out.error_message, extra_secrets=secrets_)[:_PREVIEW]
        recommendation: str | None = None
        if key == "not_validated":
            recommendation = ("A relay that forwards the effort parameter unchanged lets the "
                              "model validate it; one that strips it hides which model answers.")
        elif key == "no_response":
            recommendation = advice.failure_advice(out)
        return SCALE.finding(
            CONTROL,
            key,
            calls=[out],
            title=_CONTROL_TITLES[key],
            summary=f"Invalid effort value {CONTROL_VALUE!r}: {SCALE.get(CONTROL, key).label}",
            evidence=evidence,
            recommendation=recommendation,
        )

    @staticmethod
    def _level_finding(
        level: str,
        key: str,
        supported: bool,
        out: CompletionOutcome,
        repeat: CompletionOutcome | None,
        baseline: CompletionOutcome | None,
        secrets_: list[str | None],
    ) -> Finding:
        evidence: dict[str, Any] = {
            "level": level,
            "outcome": key,
            "expected": "supported" if supported else "not supported",
            "status_code": out.status_code,
        }
        if out.error_message and not out.ok:
            evidence["error"] = redact_text(out.error_message, extra_secrets=secrets_)[:_PREVIEW]
        if repeat is not None:
            evidence["repeat_status_code"] = repeat.status_code
        if baseline is not None:
            evidence["baseline_status_code"] = baseline.status_code
        recommendation: str | None = None
        if key == "accepted_unsupported":
            recommendation = ("The served model accepts an effort level the claimed model "
                              "refuses: ask the relay which model it serves.")
        elif key in ("rejected", "dropped_by_relay"):
            recommendation = ("A conformant relay forwards every effort level the claimed "
                              "model supports.")
        return SCALE.finding(
            LEVEL,
            key,
            calls=[o for o in (out, repeat) if o is not None],
            subject=level,
            title=f"Effort level {level}",
            summary=f"{level}: {SCALE.get(LEVEL, key).label}",
            evidence=evidence,
            recommendation=recommendation,
        )
