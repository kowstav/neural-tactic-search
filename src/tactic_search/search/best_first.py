"""Bounded best-first proof search engine with kernel replay & premise provenance."""

from __future__ import annotations

import heapq
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from ..lean_client import ReplProtocol
from ..retrieval.retriever import HybridPremiseRetriever, ScoredPremise
from .verifier import verify_proof_artifact


@dataclass
class SearchBudget:
    max_tokens: int = 512
    max_time_s: float = 15.0
    max_expansions: int = 48
    beam_width: int = 4
    max_depth: int = 8
    top_k_premises: int = 8


@dataclass
class SearchStepTrace:
    goal_before: str
    tactic: str
    goal_after: str
    log_prob: float
    retrieved_premises: List[str]


@dataclass
class SearchResult:
    full_name: str
    split: str
    solved: bool
    statement_correct: bool
    proof_valid: bool
    provenance_ok: bool
    fully_verified: bool
    tactics: List[str] = field(default_factory=list)
    premises_used: List[str] = field(default_factory=list)
    forbidden_used: List[str] = field(default_factory=list)
    axioms: List[str] = field(default_factory=list)
    attempts: int = 0
    expansions: int = 0
    tokens_used: int = 0
    wall_time_s: float = 0.0
    failure_mode: str = "NONE"
    trace: List[dict] = field(default_factory=list)
    last_error: Optional[str] = None


class BestFirstSearcher:
    """Priority-queue best-first tactic search bounded by tokens, time, and expansions."""

    def __init__(
        self,
        repl: ReplProtocol,
        retriever: HybridPremiseRetriever,
        propose_fn: Callable[[str, Sequence[ScoredPremise], int], List[Tuple[str, float, int]]],
        budget: SearchBudget,
    ) -> None:
        self.repl = repl
        self.retriever = retriever
        self.propose_fn = propose_fn
        self.budget = budget

    def search_theorem(self, thm: dict) -> SearchResult:
        t0 = time.perf_counter()
        stmt = thm["statement_pp"]
        imports = thm["eval_imports"]
        permitted = thm["permitted_premises"]
        forbidden = thm["forbidden_names"]
        init_goal = thm["steps"][0]["goal_before"] if thm.get("steps") else f"⊢ {stmt}"

        # Priority queue items: (-normalized_score, tie_idx, tactics_tuple, current_goal, trace_list)
        pq: List[Tuple[float, int, Tuple[str, ...], str, List[SearchStepTrace]]] = []
        tie = 0
        heapq.heappush(pq, (0.0, tie, (), init_goal, []))
        visited_goals: set[str] = {init_goal}

        attempts = 0
        expansions = 0
        tokens_used = 0
        syntax_errors = 0
        tactic_failures = 0
        provenance_hits = 0
        last_stop_reason = "TACTIC_FAILED"
        last_error: Optional[str] = None

        while pq:
            elapsed = time.perf_counter() - t0
            if elapsed >= self.budget.max_time_s:
                last_stop_reason = "TIME_BUDGET"
                break
            if expansions >= self.budget.max_expansions:
                last_stop_reason = "EXPANSION_BUDGET"
                break
            if tokens_used >= self.budget.max_tokens:
                last_stop_reason = "TOKEN_BUDGET"
                break

            neg_score, _, cur_tacs, cur_goal, cur_trace = heapq.heappop(pq)
            if len(cur_tacs) >= self.budget.max_depth:
                continue

            expansions += 1
            cum_lp = -neg_score * max(len(cur_tacs), 1)
            retrieved = self.retriever.retrieve(
                cur_goal,
                permitted_premises=permitted,
                top_k=self.budget.top_k_premises,
            )
            proposals = self.propose_fn(cur_goal, retrieved, self.budget.beam_width)

            for tac, step_lp, step_toks in proposals:
                if (time.perf_counter() - t0) >= self.budget.max_time_s:
                    last_stop_reason = "TIME_BUDGET"
                    break
                if tokens_used >= self.budget.max_tokens:
                    last_stop_reason = "TOKEN_BUDGET"
                    break
                tokens_used += max(1, int(step_toks))
                attempts += 1

                cand_tacs = list(cur_tacs) + [tac]
                sr = self.repl.step(
                    imports=imports,
                    statement=stmt,
                    tactics=cand_tacs,
                    forbidden_names=forbidden,
                )

                if not sr.provenance_ok:
                    provenance_hits += 1
                    continue

                if not sr.ok:
                    if sr.error:
                        last_error = str(sr.error)[:240]
                    if sr.error and "syntax" in sr.error.lower():
                        syntax_errors += 1
                    else:
                        tactic_failures += 1
                    continue

                step_entry = SearchStepTrace(
                    goal_before=cur_goal,
                    tactic=tac,
                    goal_after=sr.goals_pp,
                    log_prob=round(step_lp, 4),
                    retrieved_premises=[p.full_name for p in retrieved],
                )
                new_trace = cur_trace + [step_entry]

                if sr.solved:
                    rep = verify_proof_artifact(
                        repl=self.repl,
                        imports=imports,
                        target_statement=stmt,
                        candidate_statement=stmt,
                        tactics=cand_tacs,
                        forbidden_names=forbidden,
                    )
                    if rep.fully_verified:
                        return SearchResult(
                            full_name=thm["full_name"],
                            split=thm["split"],
                            solved=True,
                            statement_correct=rep.statement_correct,
                            proof_valid=rep.proof_valid,
                            provenance_ok=rep.provenance_ok,
                            fully_verified=True,
                            tactics=cand_tacs,
                            premises_used=rep.premises_used,
                            forbidden_used=rep.forbidden_used,
                            axioms=rep.axioms,
                            attempts=attempts,
                            expansions=expansions,
                            tokens_used=tokens_used,
                            wall_time_s=round(time.perf_counter() - t0, 4),
                            failure_mode="NONE",
                            trace=[asdict(x) for x in new_trace],
                        )
                    else:
                        if not rep.provenance_ok:
                            provenance_hits += 1
                        continue

                if sr.goals_pp and sr.goals_pp not in visited_goals:
                    visited_goals.add(sr.goals_pp)
                    tie += 1
                    new_lp = cum_lp + step_lp
                    norm_score = new_lp / max(len(cand_tacs), 1)
                    heapq.heappush(pq, (-norm_score, tie, tuple(cand_tacs), sr.goals_pp, new_trace))

        wall = round(time.perf_counter() - t0, 4)
        if last_stop_reason in ("NONE", "TACTIC_FAILED"):
            if tokens_used >= self.budget.max_tokens:
                last_stop_reason = "TOKEN_BUDGET"
            elif expansions >= self.budget.max_expansions:
                last_stop_reason = "EXPANSION_BUDGET"
            elif provenance_hits > 0 and tactic_failures == 0 and syntax_errors == 0:
                last_stop_reason = "PROVENANCE_VIOLATION"
            elif syntax_errors > tactic_failures:
                last_stop_reason = "SYNTAX_ERROR"
            else:
                last_stop_reason = "TACTIC_FAILED"

        return SearchResult(
            full_name=thm["full_name"],
            split=thm["split"],
            solved=False,
            statement_correct=False,
            proof_valid=False,
            provenance_ok=provenance_hits == 0,
            fully_verified=False,
            attempts=attempts,
            expansions=expansions,
            tokens_used=tokens_used,
            wall_time_s=wall,
            failure_mode=last_stop_reason,
            last_error=last_error,
        )
