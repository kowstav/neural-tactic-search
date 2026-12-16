"""Retrieval-only non-neural tactic generator baseline."""

from __future__ import annotations

import math
from typing import Callable, List, Sequence, Tuple

from .retriever import ScoredPremise


class RetrievalOnlyGenerator:
    """Deterministic premise-conditioned tactic proposer for fair baseline comparison."""

    def __init__(self, count_tokens_fn: Optional[Callable[[str], int]] = None) -> None:
        self._count_tokens = count_tokens_fn or (lambda s: max(1, len(s.split())))

    def propose(
        self,
        goal_state: str,
        premises: Sequence[ScoredPremise],
        beam_width: int = 4,
    ) -> List[Tuple[str, float, int]]:
        """Return list of `(tactic, log_prob, generated_tokens)` up to `beam_width`."""
        candidates: List[Tuple[str, float]] = []
        top = list(premises[:4])

        # Premise-driven tactics prioritized by retrieval relevance
        for rank, prem in enumerate(top):
            name = prem.short_name
            decay = rank * 0.25
            candidates.append((f"rw [{name}]", math.log(0.45) - decay))
            candidates.append((f"exact {name}", math.log(0.32) - decay))
            candidates.append((f"apply {name}", math.log(0.28) - decay))
            candidates.append((f"have h := {name}", math.log(0.26) - decay))

        if "→" in goal_state or "∀" in goal_state:
            candidates.append(("intros", math.log(0.75)))
            candidates.append(("intro h", math.log(0.38)))
        if "∧" in goal_state or "↔" in goal_state:
            candidates.append(("constructor", math.log(0.34)))

        # Core decision procedures
        candidates.extend(
            [
                ("omega", math.log(0.42)),
                ("ring", math.log(0.40)),
                ("linarith", math.log(0.36)),
                ("norm_num", math.log(0.24)),
                ("rfl", math.log(0.22)),
                ("simp", math.log(0.20)),
            ]
        )

        # Deduplicate keeping highest log-prob
        best: dict[str, float] = {}
        for tac, lp in candidates:
            if tac not in best or lp > best[tac]:
                best[tac] = lp
        ordered = sorted(best.items(), key=lambda kv: -kv[1])[:beam_width]
        return [(tac, lp, int(self._count_tokens(tac))) for tac, lp in ordered]
