"""Prompt and training example formatting for premise-conditioned tactic generation."""

from __future__ import annotations

from typing import List, Sequence

from ..retrieval.retriever import HybridPremiseRetriever, ScoredPremise


def format_tactic_prompt(
    goal_state: str,
    premises: Sequence[ScoredPremise],
    include_premises: bool = True,
) -> str:
    lines = ["### Lean 4 Proof State", goal_state.strip()]
    if include_premises and premises:
        lines.append("### Permitted Premises")
        for p in premises:
            lines.append(f"- {p.short_name} : {p.statement_pp}")
    lines.append("### Next Tactic")
    return "\n".join(lines) + "\n"


def build_sft_examples(
    theorems: Sequence[dict],
    retriever: HybridPremiseRetriever,
    top_k_premises: int = 8,
    include_premises: bool = True,
) -> List[dict]:
    """Build supervised `(prompt, target_tactic)` pairs strictly from `train` theorems."""
    examples: List[dict] = []
    for thm in theorems:
        if thm["split"] != "train":
            continue
        permitted = thm["permitted_premises"]
        for step in thm["steps"]:
            goal = step["goal_before"]
            tactic = step["tactic"].strip()
            if not tactic:
                continue
            retrieved = retriever.retrieve(goal, permitted, top_k=top_k_premises) if include_premises else []
            prompt = format_tactic_prompt(goal, retrieved, include_premises=include_premises)
            examples.append(
                {
                    "full_name": thm["full_name"],
                    "prompt": prompt,
                    "target": tactic,
                    "retrieved_premises": [p.full_name for p in retrieved],
                }
            )
    return examples
