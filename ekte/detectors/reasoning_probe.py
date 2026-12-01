"""Shared, pure judgement for the reasoning detectors.

Level selection, signal extraction, the shared puzzle prompt and outcome
classification for the reasoning detectors, kept free of clients and contexts the way
:mod:`ekte.detectors.wire_attrs` serves :mod:`ekte.detectors.protocol_attrs`,
so every rule is testable on its own.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from ekte import prompts
from ekte.detectors.helpers import stable_marker
from ekte.detectors.wire_attrs import is_rejection
from ekte.knowledge.schema import KNOWN_EFFORTS, ReasoningControl
from ekte.models import CompletionOutcome
from ekte.perf.recorder import usage_tokens
from ekte.perf.summary import HIDDEN_REASONING_MIN_EXTRA, HIDDEN_REASONING_RATIO
from ekte.utils.tokenize import estimate_tokens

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


# --------------------------------------------------------------------------- #
# Level selection and reasoning signals (reasoning_channel, reasoning_effort)
# --------------------------------------------------------------------------- #
def probe_level(control: ReasoningControl, ceiling: str = "high") -> str:
    """The level to probe at: ``ceiling`` when supported, else the highest
    supported level below it in :data:`KNOWN_EFFORTS` order, else the lowest
    supported level (the first vocabulary level the profile lists, or its first
    own name when it lists none)."""
    supported = set(control.efforts)
    if ceiling in supported:
        return ceiling
    known = [lv for lv in KNOWN_EFFORTS if lv in supported]
    if ceiling in KNOWN_EFFORTS:
        below = [lv for lv in known if KNOWN_EFFORTS.index(lv) < KNOWN_EFFORTS.index(ceiling)]
        if below:
            return below[-1]
    return known[0] if known else control.efforts[0]


def reported_reasoning_tokens(o: CompletionOutcome) -> int | None:
    """Reasoning tokens the usage itemizes (``None`` when it itemizes none)."""
    return usage_tokens(o.usage)["reasoning"]


def output_tokens(o: CompletionOutcome) -> tuple[int | None, int]:
    """(reported output tokens, local estimate of the visible text)."""
    return usage_tokens(o.usage)["output"], estimate_tokens(o.content or "")


def returns_reasoning_text(o: CompletionOutcome) -> bool:
    """Reasoning text (or a reasoning block) came back in the response."""
    return o.reasoning_chars > 0 or bool(o.reasoning_kinds)


def hidden_output(reported: int | None, local: int) -> bool:
    """Reported output tokens far above the visible text: hidden reasoning
    (the rule of :func:`ekte.perf.summary.hidden_reasoning`, per request)."""
    return (
        reported is not None
        and reported >= HIDDEN_REASONING_RATIO * local
        and reported - local >= HIDDEN_REASONING_MIN_EXTRA
    )


def shows_reasoning(o: CompletionOutcome) -> bool:
    """Any reasoning signal: itemized reasoning tokens, reasoning text or
    blocks, or output tokens far above the visible text."""
    if (reported_reasoning_tokens(o) or 0) > 0 or returns_reasoning_text(o):
        return True
    return hidden_output(*output_tokens(o))


def usable(o: CompletionOutcome) -> bool:
    """A 2xx answer with visible content."""
    return o.ok and bool((o.content or "").strip())


# --------------------------------------------------------------------------- #
# The shared puzzle (reasoning_channel, reasoning_effort)
# --------------------------------------------------------------------------- #
# Pairwise coprime moduli: the answer is unique below their product.
_MODULI: tuple[tuple[int, int, int], ...] = (
    (5, 7, 9), (7, 9, 11), (5, 8, 9), (7, 8, 9), (4, 7, 9), (5, 7, 11),
    (8, 9, 11), (5, 9, 11), (7, 9, 10), (7, 10, 11), (5, 7, 13), (7, 11, 13),
)
# Below this the smallest number is found by trying a few candidates.
_PUZZLE_MIN_ANSWER = 60
_ANSWER_RE = re.compile(r"ANSWER\W{0,6}(-?\d[\d,]*)", re.IGNORECASE)
_INT_RE = re.compile(r"-?\d[\d,]*")


@dataclass(frozen=True)
class Puzzle:
    """One run's multi-step puzzle: the prompt text and its single answer."""

    prompt: str
    answer: int
    moduli: tuple[int, int, int]
    remainders: tuple[int, int, int]


def make_puzzle(nonce: str, seed: str = "reasoning.puzzle") -> Puzzle:
    """The puzzle for a run (``AuditContext.run_nonce``): find the smallest
    positive number with three given remainders (a small Chinese remainder
    problem). The moduli and remainders come from ``nonce`` and ``seed``, so
    every run asks a different instance and no relay can keep a table of
    answers; the same arguments always give the same puzzle."""
    material = f"{nonce}|{seed}".encode()
    counter = 0
    while True:
        digest = hashlib.sha256(material + str(counter).encode()).digest()
        moduli = _MODULI[digest[0] % len(_MODULI)]
        rems = (1 + digest[1] % (moduli[0] - 1), 1 + digest[2] % (moduli[1] - 1),
                1 + digest[3] % (moduli[2] - 1))
        answer = _solve(moduli, rems)
        if answer >= _PUZZLE_MIN_ANSWER:
            break
        counter += 1
    m1, m2, m3 = moduli
    r1, r2, r3 = rems
    text = prompts.text(
        "reasoning.puzzle",
        tag=stable_marker(seed, nonce, prefix="PUZZLE"),
        m1=m1, r1=r1, m2=m2, r2=r2, m3=m3, r3=r3,
    )
    return Puzzle(prompt=text, answer=answer, moduli=moduli, remainders=rems)


def _solve(moduli: tuple[int, int, int], rems: tuple[int, int, int]) -> int:
    product = moduli[0] * moduli[1] * moduli[2]
    return next(
        n for n in range(1, product + 1)
        if all(n % m == r for m, r in zip(moduli, rems, strict=True))
    )


def puzzle_answer(text: str) -> int | None:
    """The number an answer gives: the last ``ANSWER: <n>``, else the last
    number in the text (``None`` without one)."""
    hits = _ANSWER_RE.findall(text or "") or _INT_RE.findall(text or "")
    if not hits:
        return None
    try:
        return int(hits[-1].replace(",", ""))
    except ValueError:
        return None


def puzzle_correct(puzzle: Puzzle, text: str) -> bool:
    """Whether ``text`` gives the puzzle's answer."""
    return puzzle_answer(text) == puzzle.answer
