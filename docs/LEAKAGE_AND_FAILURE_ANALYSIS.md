# Leakage Audit, Adversarial Verification & Failure-Mode Analysis

All results below are taken verbatim from [`artifacts/leakage_audit.json`](../artifacts/leakage_audit.json), [`artifacts/adversarial_audit.json`](../artifacts/adversarial_audit.json), and [`artifacts/eval_summary.json`](../artifacts/eval_summary.json).

---

## 1. Dependency- and Time-Aware Split Leakage Audit

From [`artifacts/leakage_audit.json`](../artifacts/leakage_audit.json):
- **`audit_passed`**: `true`
- **`reverse_dep_leaks`**: `0` (`[]`) — every permitted premise $p \in P(\tau)$ belongs to an earlier module index (`module_order`) or strictly earlier declaration order on `train`, and zero held-out `val`/`test` modules are imported during downstream evaluation (`eval_imports`).
- **`temporal_leaks`**: `0` (`[]`) — every $p \in P(\tau)$ has `timestamp <= theorem.timestamp`.
- **`provenance_violations`**: `0` (`[]`) — `eval_imports` never includes the target evaluation module or any downstream module, and `forbidden_names` bans the target declaration plus module-level wildcards (`TacticBench.OrderNumber.*`, `TacticBench.HeldoutFrontier.*`).
- **`split_overlap_leaks`**: `0` (`[]`) — zero overlap of `full_name` or normalized `statement_pp` across `train` (`78`), `val` (`18`), and `test` (`24`).

### Surface Similarity Between `test` and `train`
The lexical subtoken Jaccard audit across all `24` `test` theorems against `78` `train` theorems measured:
- **Mean max-similarity (`test_vs_train_jaccard_mean`)**: `0.748`
- **Maximum similarity (`test_vs_train_jaccard_max`)**: `0.9231`
- **Near-duplicates above threshold `0.85`**: `7 / 24` test theorems share `>= 0.85` lexical Jaccard over mathematical identifiers/operators (e.g., `tst_sumList_map_add_reverse` vs `lst_sumList_map_add_const` at `0.9231`, `tst_sumList_double_reverse` vs `lst_sumList_map_double` at `0.9091`, `tst_cauchy_unit_diag` vs `alg_cauchy_2d` at `0.9000`, `tst_doubleAdd_arith_step` vs `nat_doubleAdd_twice_arith` at `0.9000`, `tst_oddSum_plus_arith_parity` vs `nat_arithSum_double` at `0.8889`, `tst_am_gm_four_sum` vs `alg_sqSum_ge_double_prod` at `0.8750`, and `tst_sumList_append_symm_reverse` vs `lst_sumList_append` at `0.8750`). Importantly, none are exact or alpha-identical statements, and each test theorem combines multiple upstream concepts (`List.reverse` + `map`, unit diagonal Cauchy, parity blends) not imported together in `train`.

---

## 2. Adversarial Kernel Verification (Statement Correctness vs Proof Validity vs Provenance)

The persistent Lean 4 kernel checker (`lean/ReplMain.lean`) separates three independent soundness axes in `replay_verify`:
1. **`statement_correct`**: `Lean.Meta.isDefEq targetType candidateType` in core type theory.
2. **`proof_valid`**: full goal closure (`remaining = []`, no residual metavariables) plus `collectAxioms` containing only `{propext, Classical.choice, Quot.sound}` and no `sorryAx`.
3. **`provenance_ok`**: `proofExpr.getUsedConstants` disjoint from `forbidden_names` (declaration + wildcard patterns).

From [`artifacts/adversarial_audit.json`](../artifacts/adversarial_audit.json) (`all_passed: true`, **4 / 4 passed against real Lean 4 kernel**):

| Adversarial Check | Target Behavior | Kernel Result (`actual`) | Status |
|---|---|---|---|
| `sorry_cheat_rejected` | Valid statement (`isDefEq = true`), proof uses `sorry` | `statement_correct: true`, `proof_valid: false`, `axioms: ["sorryAx"]`, `fully_verified: false` | PASSED |
| `statement_mutation_rejected` | Candidate proves altered statement `True` with valid `trivial` proof | `statement_correct: false`, `proof_valid: true`, `fully_verified: false` | PASSED |
| `forbidden_premise_leak_rejected` | Candidate uses banned future/heldout premise `TacticBench.OrderNumber.val_sqSum_ge_neg_double_prod` | `statement_correct: true`, `proof_valid: true`, `provenance_ok: false`, `fully_verified: false` | PASSED |
| `unapproved_axiom_rejected` | Candidate proves decidable numeric identity via `native_decide` | `statement_correct: true`, `proof_valid: false`, `axioms: ["_native.native_decide.ax_1"]`, `fully_verified: false` | PASSED |

---

## 3. Held-Out Failure-Mode Breakdown (`test`, `n = 24`)

From [`artifacts/eval_summary.json`](../artifacts/eval_summary.json):

| Variant | Solved | `SYNTAX_ERROR` | `TACTIC_FAILED` | `TOKEN_BUDGET` | `TIME_BUDGET` |
|---|---:|---:|---:|---:|---:|
| `base-zero-shot` | 0 | **24** | 0 | 0 | 0 |
| `retrieval-only` | 3 | 0 | **21** | 0 | 0 |
| `sft-lora` | **8** | 6 | 5 | 3 | 2 |
| `vf-search-lora` | 5 | 8 | 3 | **8** | 0 |

Root causes observed in [`artifacts/traces_*.jsonl`](../artifacts/):
1. **`base-zero-shot` (`24/24` `SYNTAX_ERROR`)**: Without Lean tactic-format LoRA adaptation, `Qwen/Qwen2.5-Coder-0.5B` completes prompts with conversational prose or Lean syntax fragments rather than valid Lean 4 tactic lines, failing `Parser.runParserCategory` immediately at root expansion (`mean_expansions = 1.0`).
2. **`retrieval-only` (`21/24` `TACTIC_FAILED`)**: Deterministic templates (`intros`, `rw [top_prem]`, `omega`, `ring`) handle direct single-rewrite or linear arithmetic identities (`3/24` solved), but cannot synthesize multi-step `induction ... with | zero => ... | succ k ih => ...` proofs or combine `have h := ...` auxiliary hypotheses with `nlinarith`.
3. **`sft-lora` (`6 SYNTAX_ERROR`, `5 TACTIC_FAILED`, `3 TOKEN_BUDGET`, `2 TIME_BUDGET`)**: Overcomes formatting errors and solves `8/24`, including multi-step `have` + `nlinarith` and induction proofs; remaining failures stem from hallucinated Mathlib lemma arguments or running out of the `512`-token / `15s` search envelope on deeper list-induction theorems (`tst_sumList_append_symm_reverse`, `tst_pairWeight_reverse_list`).
4. **`vf-search-lora` (`8 TOKEN_BUDGET`, `8 SYNTAX_ERROR`, `3 TACTIC_FAILED`)**: Adding `66` longer search-discovered induction transitions to Stage-2 training (`epoch_loss -> 0.1256`) shifted average generated length upward (`mean_tokens_all: 245.1 -> 299.8`), starving beam search (`B=4`) at `max_tokens=512` before exhausting promising branches. Under a tighter token cap (`ablation-tok-128`), `TOKEN_BUDGET` becomes the dominant bottleneck (`21/24`).
