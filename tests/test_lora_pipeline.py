import json
from pathlib import Path

from tactic_search.dataset.builder import build_split_manifest
from tactic_search.eval.benchmark import run_full_benchmark


def test_tiny_ci_end_to_end_lora_and_search(tmp_path: Path) -> None:
    corpus = tmp_path / "traced_corpus.jsonl"
    premises = tmp_path / "premise_catalog.jsonl"
    lean_dir = tmp_path / "lean"
    lean_dir.mkdir()

    train_rows = [
        {
            "full_name": f"TacticBench.Foundations.f_{i}",
            "short_name": f"f_{i}",
            "module": "TacticBench.Foundations",
            "timestamp": "2025-01-10",
            "split": "train",
            "order_in_module": i,
            "statement_pp": f"∀ (n : Nat), n + {i} = {i} + n",
            "tactics": ["omega"],
            "steps": [{"step_idx": 0, "goal_before": f"⊢ ∀ (n : Nat), n + {i} = {i} + n", "tactic": "omega", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
            "kernel_premises": [],
            "axioms": [],
        }
        for i in range(6)
    ]
    val_row = {
        "full_name": "TacticBench.OrderNumber.v_0",
        "short_name": "v_0",
        "module": "TacticBench.OrderNumber",
        "timestamp": "2025-07-18",
        "split": "val",
        "order_in_module": 0,
        "statement_pp": "∀ (n : Nat), n + 10 = 10 + n",
        "tactics": ["omega"],
        "steps": [{"step_idx": 0, "goal_before": "⊢ ∀ (n : Nat), n + 10 = 10 + n", "tactic": "omega", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
        "kernel_premises": ["TacticBench.Foundations.f_0"],
        "axioms": [],
    }
    test_row = {
        "full_name": "TacticBench.HeldoutFrontier.t_0",
        "short_name": "t_0",
        "module": "TacticBench.HeldoutFrontier",
        "timestamp": "2025-10-01",
        "split": "test",
        "order_in_module": 0,
        "statement_pp": "∀ (n : Nat), n + 20 = 20 + n",
        "tactics": ["omega"],
        "steps": [{"step_idx": 0, "goal_before": "⊢ ∀ (n : Nat), n + 20 = 20 + n", "tactic": "omega", "goal_after": "no goals", "goals_before_count": 1, "goals_after_count": 0}],
        "kernel_premises": ["TacticBench.Foundations.f_0"],
        "axioms": [],
    }
    all_rows = train_rows + [val_row, test_row]
    corpus.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
    prem_rows = [
        {k: r[k] for k in ("full_name", "short_name", "module", "timestamp", "split", "order_in_module", "statement_pp")}
        | {"kind": "theorem"}
        for r in all_rows
    ]
    premises.write_text("\n".join(json.dumps(r) for r in prem_rows) + "\n", encoding="utf-8")

    manifest_path = tmp_path / "split_manifest.json"
    build_split_manifest(corpus, premises, manifest_path)

    summary = run_full_benchmark(
        manifest_path=manifest_path,
        lean_dir=lean_dir,
        out_dir=tmp_path / "artifacts",
        checkpoints_dir=tmp_path / "checkpoints",
        variants=["retrieval-only", "base-zero-shot", "sft-lora", "vf-search-lora"],
        model_id="tiny-ci",
        device="cpu",
        max_tokens=128,
        max_time_s=10.0,
        max_expansions=12,
        beam_width=2,
        epochs=1,
        tiny_ci=True,
        use_mock=True,
        run_ablations=True,
    )
    assert len(summary["test_results"]) == 4
    assert (tmp_path / "checkpoints" / "sft-lora" / "adapter_config.json").exists()
    assert (tmp_path / "checkpoints" / "vf-search-lora" / "adapter_config.json").exists()
    assert summary["adversarial_audit"]["all_passed"] is True
