"""Shared, pure judgement for the reasoning detectors.

Level selection and outcome classification for ``reasoning_support`` (and the
later reasoning detectors), kept free of clients and contexts the way
:mod:`ekte.detectors.wire_attrs` serves :mod:`ekte.detectors.protocol_attrs`,
so every rule is testable on its own.
"""

from __future__ import annotations

from ekte.detectors.wire_attrs import is_rejection
from ekte.knowledge.schema import KNOWN_EFFORTS, ReasoningControl
from ekte.models import CompletionOutcome

# An effort value no API accepts: a validating endpoint rejects it with a 4xx,
# one that strips or ignores the parameter answers normally.
CONTROL_VALUE = "ekte-invalid"


def levels_to_probe(control: ReasoningControl) -> list[str]:
    """Every known level plus the profile's own, in vocabulary order (the
    known levels lowest to highest, then the profile's other names)."""
    extra = [e for e in control.efforts if e not in KNOWN_EFFORTS]
    return [*KNOWN_EFFORTS, *extra]


def classify_control(o: CompletionOutcome) -> str:
    """Outcome of the invalid control value: ``validated`` (4xx),
    ``not_validated`` (accepted) or ``no_response`` (5xx / network)."""
    if is_rejection(o):
        return "validated"
    return "not_validated" if o.ok else "no_response"


def is_candidate(supported: bool, o: CompletionOutcome, control: str) -> bool:
    """Whether a level is a HIGH candidate that must be repeated before it is
    reported: not supported, accepted, and the control proved validation."""
    return not supported and o.ok and control == "validated"


def classify_level(
    supported: bool,
    o: CompletionOutcome,
    *,
    control: str,
    repeat: CompletionOutcome | None = None,
    baseline: CompletionOutcome | None = None,
) -> str:
    """Outcome key of one effort level.

    ``supported``: the knowledge base lists the level. ``control``: the
    :func:`classify_control` key. ``repeat``: the second call of a HIGH
    candidate (:func:`is_candidate`); without a 2xx repeat the candidate is
    ``unstable``, never ``accepted_unsupported``. ``baseline``: the same probe
    against a trusted endpoint, when one was configured.
    """
    if o.ok:
        if supported:
            return "accepted"
        if control != "validated":
            return "unverifiable"
        return "accepted_unsupported" if repeat is not None and repeat.ok else "unstable"
    if not is_rejection(o):
        return "no_response"
    if not supported:
        return "refused"
    if baseline is not None and baseline.ok:
        return "dropped_by_relay"
    if baseline is not None and is_rejection(baseline):
        return "model_limit"
    return "rejected"
