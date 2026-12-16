# Proof-Conditioned Neural Tactic Search & Learning

End-to-end **Lean 4 + Mathlib** neural theorem proving system featuring LeanDojo-style proof-state/premise tracing, dependency- and time-aware split generation, hybrid BM25 + contrastive premise retrieval strictly masked to permitted premises $P(\tau)$, **LoRA** fine-tuning (`Qwen/Qwen2.5-Coder-0.5B`, Apache-2.0) with verifier-filtered expert iteration, and a bounded **best-first search engine** backed by a persistent Lean 4 kernel-checking REPL.

## Held-Out Results (`TacticBench.HeldoutFrontier`, `n = 24`, Identical `512`-Token / `15s` / `48`-Expansion Budget)

Measured end-to-end on a **Colab NVIDIA Tesla T4 GPU** with live **Lean 4.36.0** kernel verification ([`artifacts/eval_summary.json`](artifacts/eval_summary.json)):

| Variant | Test Solve Rate | Val Solve Rate (`n=18`) | Mean Attempts | Mean Tokens / Solved Proof | Train + Eval Compute (s) |
|---|---:|---:|---:|---:|---:|
| `base-zero-shot` (`Qwen2.5-Coder-0.5B`) | 0.00% (`0/24`) | 0.00% (`0/18`) | 3.00 | — | 34.94 |
| `retrieval-only` (BM25/dense templates) | 12.50% (`3/24`) | 11.11% (`2/18`) | 15.17 | 29.3 | 61.35 |
| `sft-lora` (Stage-1 supervised LoRA) | **33.33% (`8/24`)** | **22.22% (`4/18`)** | 14.92 | 150.8 | 510.25 |
| `vf-search-lora` (Stage-2 verifier-filtered LoRA) | 20.83% (`5/24`) | 16.67% (`3/18`) | 14.83 | **136.4** | 974.14 |

- **Soundness & Provenance**: `0` reverse-dependency, temporal, provenance, or statement-overlap leaks ([`artifacts/leakage_audit.json`](artifacts/leakage_audit.json)); **4 / 4** adversarial kernel checks pass (rejecting `sorryAx`, statement tampering via `Meta.isDefEq`, forbidden future premises, and unapproved `_native.native_decide.ax_1` axioms in [`artifacts/adversarial_audit.json`](artifacts/adversarial_audit.json)).
- **Released Artifacts**: [`splits/split_manifest.json`](splits/split_manifest.json), [`data/traced_corpus.jsonl`](data/traced_corpus.jsonl), [`data/premise_catalog.jsonl`](data/premise_catalog.jsonl), [`checkpoints/sft-lora/`](checkpoints/sft-lora/), [`checkpoints/vf-search-lora/`](checkpoints/vf-search-lora/), and [`artifacts/traces_*.jsonl`](artifacts/).

## Architecture

| Component | Path | Purpose |
|---|---|---|
| Lean 4 + Mathlib Corpus | [`lean/TacticBench/`](lean/TacticBench/) | 120 theorems across 6 dependency/time-ordered modules (`Foundations` -> `HeldoutFrontier`), zero `sorry` |
| Metaprogramming Tracer | [`lean/TracerMain.lean`](lean/TracerMain.lean) | Extracts `(goal_before, tactic, goal_after)` transitions and kernel constants |
| Kernel-Checked REPL | [`lean/ReplMain.lean`](lean/ReplMain.lean) | Persistent JSON-RPC Lean 4 worker verifying `isDefEq` statement correctness, axiom purity, and provenance |
| Permissioned Splits & Audit | [`src/tactic_search/dataset/`](src/tactic_search/dataset/builder.py) | Builds $P(\tau)$ / $F(\tau)$ masks and audits zero reverse-dep, temporal, or split leaks |
| Hybrid Premise Retriever | [`src/tactic_search/retrieval/`](src/tactic_search/retrieval/retriever.py) | BM25 + contrastive dense encoder masked strictly to $P(\tau)$, plus `retrieval-only` baseline |
| Bounded Best-First Search | [`src/tactic_search/search/`](src/tactic_search/search/best_first.py) | Priority-queue search with shared token/time/expansion budgets and 4 adversarial verification checks |
| LoRA SFT + Verifier-Filtered Search | [`src/tactic_search/training/`](src/tactic_search/training/lora_trainer.py) | Stage-1 SFT LoRA & Stage-2 verifier-filtered expert iteration (`sft-lora`, `vf-search-lora`) |
| Benchmark & Ablations | [`src/tactic_search/eval/benchmark.py`](src/tactic_search/eval/benchmark.py) | Evaluates all 4 variants + premise/search/token-budget ablations under identical budgets |

## Quickstart

```bash
# Build Lean 4 + Mathlib corpus, tracer, and kernel REPL
cd lean && lake exe cache get && lake build
cd .. && bash lean/scripts/audit_corpus.sh

# Build permissioned splits & audit leakage
PYTHONPATH=src python3 -m tactic_search.dataset.builder --corpus data/traced_corpus.jsonl --premises data/premise_catalog.jsonl --out splits/split_manifest.json
PYTHONPATH=src python3 -m tactic_search.dataset.leakage_audit --manifest splits/split_manifest.json --out artifacts/leakage_audit.json

# Run unit tests & tiny-ci LoRA + adversarial suite
PYTHONPATH=src pytest -v tests/
```

See [`docs/EVALUATION_AND_ABLATIONS.md`](docs/EVALUATION_AND_ABLATIONS.md) and [`docs/LEAKAGE_AND_FAILURE_ANALYSIS.md`](docs/LEAKAGE_AND_FAILURE_ANALYSIS.md) for measured results, ablations, verified proof traces, and failure-mode analysis.
