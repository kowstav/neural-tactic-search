import json
from pathlib import Path

from tactic_search.dataset.builder import build_split_manifest
from tactic_search.dataset.leakage_audit import audit_manifest


def _write_synthetic_corpus(tmp_path: Path):
    corpus = tmp_path / "traced_corpus.jsonl"
    premises = tmp_path / "premise_catalog.jsonl"
    rows = [
        {
            "full_name": "TacticBench.Foundations.f1",
            "short_name": "f1",
            "module": "TacticBench.Foundations",
            "timestamp": "2025-01-10",
            "split": "train",
            "order_in_module": 0,
            "statement_pp": "∀ (n : Nat), n + 0 = n",
            "tactics": ["omega"],
            "steps": [{"step_idx": 0, "goal_before": "⊢ ∀ (n : Nat), n + 0 = n", "tactic": "omega", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
            "kernel_premises": [],
            "axioms": [],
        },
        {
            "full_name": "TacticBench.NatArith.n1",
            "short_name": "n1",
            "module": "TacticBench.NatArith",
            "timestamp": "2025-02-14",
            "split": "train",
            "order_in_module": 0,
            "statement_pp": "∀ (a b : Nat), a + b = b + a",
            "tactics": ["omega"],
            "steps": [{"step_idx": 0, "goal_before": "⊢ ∀ (a b : Nat), a + b = b + a", "tactic": "omega", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
            "kernel_premises": ["TacticBench.Foundations.f1"],
            "axioms": ["propext"],
        },
        {
            "full_name": "TacticBench.OrderNumber.v1",
            "short_name": "v1",
            "module": "TacticBench.OrderNumber",
            "timestamp": "2025-07-18",
            "split": "val",
            "order_in_module": 0,
            "statement_pp": "∀ (x y : Int), x * x + y * y ≥ 0",
            "tactics": ["nlinarith"],
            "steps": [{"step_idx": 0, "goal_before": "⊢ ∀ (x y : Int), x * x + y * y ≥ 0", "tactic": "nlinarith", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
            "kernel_premises": ["TacticBench.Foundations.f1"],
            "axioms": ["propext"],
        },
        {
            "full_name": "TacticBench.HeldoutFrontier.t1",
            "short_name": "t1",
            "module": "TacticBench.HeldoutFrontier",
            "timestamp": "2025-10-01",
            "split": "test",
            "order_in_module": 0,
            "statement_pp": "∀ (k : Nat), 2 * k + 1 ≥ 1",
            "tactics": ["omega"],
            "steps": [{"step_idx": 0, "goal_before": "⊢ ∀ (k : Nat), 2 * k + 1 ≥ 1", "tactic": "omega", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
            "kernel_premises": ["TacticBench.OrderNumber.v1"],
            "axioms": ["propext"],
        },
    ]
    corpus.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    prem_rows = [
        {
            "full_name": r["full_name"],
            "short_name": r["short_name"],
            "module": r["module"],
            "timestamp": r["timestamp"],
            "split": r["split"],
            "order_in_module": r["order_in_module"],
            "statement_pp": r["statement_pp"],
            "kind": "theorem",
        }
        for r in rows
    ]
    premises.write_text("\n".join(json.dumps(r) for r in prem_rows) + "\n", encoding="utf-8")
    return corpus, premises


def test_split_manifest_and_leakage_audit_passes(tmp_path: Path) -> None:
    corpus, premises = _write_synthetic_corpus(tmp_path)
    out = tmp_path / "split_manifest.json"
    manifest = build_split_manifest(corpus, premises, out)
    assert manifest["split_counts"] == {"train": 2, "val": 1, "test": 1}

    # Test theorem imports exclude HeldoutFrontier itself
    t1 = next(t for t in manifest["theorems"] if t["split"] == "test")
    assert "TacticBench.HeldoutFrontier" not in t1["eval_imports"]
    assert "TacticBench.HeldoutFrontier.*" in t1["forbidden_names"]
    assert "TacticBench.OrderNumber.v1" in t1["permitted_premises"]

    audit = audit_manifest(manifest)
    assert audit["audit_passed"] is True
    assert len(audit["reverse_dep_leaks"]) == 0
    assert len(audit["temporal_leaks"]) == 0
    assert len(audit["provenance_violations"]) == 0


def test_leakage_audit_detects_reverse_dependency_leak(tmp_path: Path) -> None:
    corpus, premises = _write_synthetic_corpus(tmp_path)
    manifest = build_split_manifest(corpus, premises, tmp_path / "m.json")
    # Inject a held-out test premise into a train theorem's permitted set
    manifest["theorems"][0]["permitted_premises"].append("TacticBench.HeldoutFrontier.t1")
    audit = audit_manifest(manifest)
    assert audit["audit_passed"] is False
    assert len(audit["reverse_dep_leaks"]) >= 1
    assert len(audit["temporal_leaks"]) >= 1
