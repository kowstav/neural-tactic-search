from tactic_search.lean_client import MockLeanReplClient
from tactic_search.retrieval.baseline import RetrievalOnlyGenerator
from tactic_search.retrieval.retriever import HybridPremiseRetriever
from tactic_search.search.best_first import BestFirstSearcher, SearchBudget


def test_best_first_search_solves_and_respects_budget() -> None:
    stmt_easy = "∀ (a b : Nat), True"
    stmt_hard = "∀ (xs ys : List Nat), sumList (xs ++ ys) = sumList xs + sumList ys"
    repl = MockLeanReplClient(
        gold_solutions={
            stmt_hard: [["rw [lst_sumList_append]", "omega"]],
        }
    )
    premises = [
        {
            "full_name": "TacticBench.ListTheory.lst_sumList_append",
            "short_name": "lst_sumList_append",
            "statement_pp": stmt_hard,
        }
    ]
    retriever = HybridPremiseRetriever(premises)
    gen = RetrievalOnlyGenerator()

    searcher = BestFirstSearcher(
        repl=repl,
        retriever=retriever,
        propose_fn=gen.propose,
        budget=SearchBudget(max_tokens=128, max_time_s=5.0, max_expansions=16, beam_width=4),
    )

    thm_ok = {
        "full_name": "TacticBench.OrderNumber.val_ok",
        "split": "val",
        "statement_pp": stmt_hard,
        "eval_imports": ["TacticBench.ListTheory"],
        "permitted_premises": ["TacticBench.ListTheory.lst_sumList_append"],
        "forbidden_names": ["TacticBench.OrderNumber.*"],
        "steps": [{"goal_before": f"⊢ {stmt_hard}"}],
    }
    res_ok = searcher.search_theorem(thm_ok)
    assert res_ok.solved is True
    assert res_ok.fully_verified is True
    assert res_ok.tactics == ["rw [lst_sumList_append]", "omega"]
    assert res_ok.tokens_used <= 128

    # Tight budget must cleanly halt unsolved with TOKEN_BUDGET
    tight_searcher = BestFirstSearcher(
        repl=repl,
        retriever=retriever,
        propose_fn=gen.propose,
        budget=SearchBudget(max_tokens=2, max_time_s=5.0, max_expansions=16, beam_width=4),
    )
    thm_fail = dict(thm_ok, full_name="TacticBench.OrderNumber.val_fail", statement_pp=stmt_easy + " ∧ False")
    res_fail = tight_searcher.search_theorem(thm_fail)
    assert res_fail.solved is False
    assert res_fail.failure_mode == "TOKEN_BUDGET"
