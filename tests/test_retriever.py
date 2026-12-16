from tactic_search.retrieval.retriever import HybridPremiseRetriever


def test_retriever_enforces_permitted_mask_strictly() -> None:
    premises = [
        {
            "full_name": "TacticBench.Foundations.fnd_doubleAdd_zero_right",
            "short_name": "fnd_doubleAdd_zero_right",
            "statement_pp": "∀ (a : Nat), doubleAdd a 0 = 2 * a",
        },
        {
            "full_name": "TacticBench.HeldoutFrontier.tst_future_leak",
            "short_name": "tst_future_leak",
            "statement_pp": "∀ (a : Nat), doubleAdd a 0 = 2 * a",
        },
    ]
    ret = HybridPremiseRetriever(premises)
    # Only Foundations theorem is permitted; future theorem must NEVER be returned
    res = ret.retrieve(
        goal_state="⊢ doubleAdd n 0 = 2 * n",
        permitted_premises=["TacticBench.Foundations.fnd_doubleAdd_zero_right"],
        top_k=5,
    )
    assert len(res) == 1
    assert res[0].full_name == "TacticBench.Foundations.fnd_doubleAdd_zero_right"


def test_dense_contrastive_fit_improves_or_maintains_ranking() -> None:
    premises = [
        {
            "full_name": "TacticBench.NatArith.nat_arithSum_double",
            "short_name": "nat_arithSum_double",
            "statement_pp": "∀ (n : Nat), 2 * arithSum n = n * (n + 1)",
        },
        {
            "full_name": "TacticBench.ListTheory.lst_sumList_append",
            "short_name": "lst_sumList_append",
            "statement_pp": "∀ (xs ys : List Nat), sumList (xs ++ ys) = sumList xs + sumList ys",
        },
        {
            "full_name": "TacticBench.AlgebraCore.alg_quadForm_nonneg",
            "short_name": "alg_quadForm_nonneg",
            "statement_pp": "∀ (x y : Int), 0 ≤ quadForm x y",
        },
    ]
    train_thms = [
        {
            "split": "train",
            "permitted_premises": [p["full_name"] for p in premises],
            "kernel_premises": [premises[0]["full_name"]],
            "steps": [{"goal_before": "⊢ 2 * arithSum (k + 1) = (k + 1) * (k + 2)"}],
            "statement_pp": "∀ (k : Nat), 2 * arithSum (k + 1) = (k + 1) * (k + 2)",
        },
        {
            "split": "train",
            "permitted_premises": [p["full_name"] for p in premises],
            "kernel_premises": [premises[1]["full_name"]],
            "steps": [{"goal_before": "⊢ sumList (a ++ b) = sumList a + sumList b"}],
            "statement_pp": "∀ (a b : List Nat), sumList (a ++ b) = sumList a + sumList b",
        },
    ]
    ret = HybridPremiseRetriever(premises)
    ret.fit_dense_encoder(train_thms, epochs=20)
    top = ret.retrieve("⊢ 2 * arithSum m = m * (m + 1)", [p["full_name"] for p in premises], top_k=1)
    assert top[0].full_name == "TacticBench.NatArith.nat_arithSum_double"
