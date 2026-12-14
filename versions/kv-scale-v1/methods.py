"""A fixed Qwen intervention grid. Independent strengths for residual and attention edits."""

from typing import NamedTuple


# Vary how the current and attention branches are scaled and combined. Separate screening
# and confirmation results.


class Plan(NamedTuple):
    base: str
    strength: float
    mode: str = "off"
    factor: float = 1.0
    swap: float = 2.0
    where: str = "all"
    direction: str = "selected"

    @property
    def name(self):
        return f"{self.base}:{self.strength:g}/{self.mode}:{self.factor:g}/{self.swap:g}/{self.where}/{self.direction}"

    def baseline(self):
        return Plan(self.base, self.strength)


CLEAN = Plan("none", 0.0)
VANILLA = Plan("seven", 2.0)
CONTEXTS = (
    CLEAN,
    Plan("final", 4.0),
    Plan("i", 4.0),
    Plan("ij", 4.0),
    VANILLA,
    Plan("union", 2.0),
)


def plans():
    rows = [CLEAN]
    for base in ("seven", "i", "ij", "union", "final", "j", "replace"):
        rows.extend(Plan(base, s) for s in (0.5, 1.0, 2.0, 4.0))
    for context in CONTEXTS:

        def add(mode, factor=1.0, swap=2.0, where="all", direction="selected"):
            rows.append(
                Plan(
                    context.base, context.strength, mode, factor, swap, where, direction
                )
            )

        # Scale the unmodified correction. Compare with vector-norm and delta-norm calibration.
        for gain in (1.0, 8.0, 32.0, 128.0):
            add("gain", gain)
        for mode in ("output", "residual", "transport", "matched"):
            add(mode)
        for frac in (0.03, 0.1, 0.3, 1.0):
            add("fraction", frac)
        for where in ("later", "self", "last"):
            add("fraction", 0.3, where=where)
        for s in (1.0, 4.0):
            add("transport", swap=s)
            add("gain", swap=s)
        # Same exact adjustment budget at every query. Change only the direction.
        for control in ("other_key", "random_plane", "toward"):
            add("fraction", 0.3, direction=control)
            add("transport", direction=control)
        # Use the complete attention output at a query as a reference intervention.
        add("whole")
    assert len(rows) == len({r.name for r in rows})
    return rows


def shortlist(results):
    """Choose grid leaders once, never separately for individual prompts."""
    conds = plans()

    def score(plan):
        return sum(r[plan.name]["swap_rank"] == 1 for r in results)

    def best(allowed):
        return max(
            (
                p
                for p in conds
                if p.base in allowed
                and p.direction == "selected"
                and p.mode not in ("off", "whole")
            ),
            key=score,
        )

    winners = [best(["none"]), best(["i", "ij", "final"]), best(["seven", "union"])]
    checks = [VANILLA, Plan("ij", 4.0)]
    for p in winners:
        checks.extend(
            [p.baseline(), p]
            + [p._replace(direction=d) for d in ("other_key", "random_plane", "toward")]
        )
    return winners, [p for p in dict.fromkeys(checks) if p != CLEAN]
