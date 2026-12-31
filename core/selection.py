"""Rank full episodes by reproducible fitness, with at most one retest each."""

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class Candidate:
    slot: int
    path: str
    code: str
    reasoning: str
    fitness: float
    reason: str
    trace: list
    components: dict
    screenshot: Optional[str]
    ring: object
    recording: Optional[str] = None

    @property
    def valid(self):
        return math.isfinite(self.fitness) and not (
            "load_error" in self.components or self.components.get("runtime_error")
        )


def promotion_confirmed(original_fitness, retest_fitness, bar):
    """A would-be promotion is only confirmed when the candidate beats the bar on
    BOTH the original evaluation and a retest.

    Evaluation has run-to-run variance (observed live: the same policy scoring
    54397 or 50541 depending on get_action timing under load), so a single lucky
    eval must not become the champion.
    """
    return original_fitness > bar and retest_fitness > bar


def select_candidate(candidates, bar, retest):
    """Return the best confirmed candidate or, on stagnation, the best attempt.

    A first score bounds min(first, retest) from above. Once the remaining
    bounds cannot beat a confirmed result, no further retest can help.
    Ties prefer the higher first score, then the earlier slot. The callback
    returns a Candidate with evidence from the second run, or None.
    """
    ranked = sorted(candidates, key=lambda c: (c.valid, c.fitness), reverse=True)
    winner = None
    attempts = []
    rows = []
    for first in ranked:
        second = None
        result = first
        if not first.valid:
            decision = "Policy error"
        elif first.fitness <= bar:
            decision = "Below threshold"
        elif winner is not None and first.fitness <= winner.fitness:
            decision = "Cannot beat leader"
        else:
            second = retest(first)
            if second is None:
                decision = "Retest unavailable"
            elif not second.valid:
                decision = "Retest error"
            else:
                if second.fitness < first.fitness:
                    result = second
                if not promotion_confirmed(first.fitness, second.fitness, bar):
                    decision = "Gain lost"
                else:
                    decision = "Confirmed"
                    if winner is None or result.fitness > winner.fitness:
                        winner = result
        attempts.append(result)
        rows.append(
            {
                "slot": first.slot,
                "first": first.fitness if math.isfinite(first.fitness) else None,
                "retest": second.fitness if second and math.isfinite(second.fitness) else None,
                "decision": decision,
            }
        )
    selected = winner or max(attempts, key=lambda c: (c.valid, c.fitness))
    return selected, winner is not None, rows
