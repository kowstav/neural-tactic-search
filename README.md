# Proof-Conditioned Neural Tactic Search & Learning

End-to-end **Lean 4 + Mathlib** neural theorem proving system featuring LeanDojo-style proof-state/premise tracing, dependency- and time-aware split generation, hybrid BM25 + dense premise retrieval strictly masked to permitted premises $P(\tau)$, **LoRA** fine-tuning (`Qwen/Qwen2.5-Coder-0.5B`) with verifier-filtered expert iteration, and a bounded **best-first search engine** backed by a persistent Lean 4 kernel-checking REPL.

## Architecture

| Component | Path | Purpose |
|---|---|---|
| Lean 4 + Mathlib Corpus | [`lean/TacticBench/`](lean/TacticBench/) | 120 theorems across 6 dependency/time-ordered modules (`Foundations` -> `HeldoutFrontier`), zero `sorry` |
| Metaprogramming Tracer | [`lean/TracerMain.lean`](lean/TracerMain.lean) | Extracts `(goal_before, tactic, goal_after)` transitions and kernel `Expr.getUsedConstants` premises |
| Kernel-Checked REPL | [`lean/ReplMain.lean`](lean/ReplMain.lean) | Persistent JSON-RPC Lean 4 worker verifying `isDefEq` statement correctness, axiom purity, and provenance |
| Permissioned Splits & Audit | [`src/tactic_search/dataset/`](src/tactic_search/dataset/builder.py) | Builds $P(\tau)$ / $F(\tau)$ masks and audits zero reverse-dep, temporal, or near-duplicate leaks |
| Hybrid Premise Retriever | [`src/tactic_search/retrieval/`](src/tactic_search/retrieval/retriever.py) | BM25 + contrastive dense encoder masked strictly to $P(\tau)$, plus `retrieval-only` baseline |
| Bounded Best-First Search | [`src/tactic_search/search/`](src/tactic_search/search/best_first.py) | Priority-queue search with shared token/time/expansion budgets and 4 adversarial verification checks |
| LoRA SFT + Verifier-Filtered Search | [`src/tactic_search/training/`](src/tactic_search/training/lora_trainer.py) | Stage-1 SFT LoRA & Stage-2 verifier-filtered expert iteration (`sft-lora`, `vf-search-lora`) |
| Benchmark & Ablations | [`src/tactic_search/eval/benchmark.py`](src/tactic_search/eval/benchmark.py) | Evaluates all 4 variants + premise/search/token-budget ablations under identical budgets |

## Quickstart

```bash
# Build Lean 4 + Mathlib corpus, tracer, and kernel REPL
cd lean && lake exe cache get && lake build
bash scripts/audit_corpus.sh
cd ..

# Build permissioned splits & audit leakage
PYTHONPATH=src python3 -m tactic_search.dataset.builder
PYTHONPATH=src python3 -m tactic_search.dataset.leakage_audit

# Run unit tests & tiny-ci LoRA + adversarial suite
PYTHONPATH=src pytest -v tests/
```

See [`docs/EVALUATION_AND_ABLATIONS.md`](docs/EVALUATION_AND_ABLATIONS.md) and [`docs/LEAKAGE_AND_FAILURE_ANALYSIS.md`](docs/LEAKAGE_AND_FAILURE_ANALYSIS.md) for measured results, ablations, and failure taxonomy.
