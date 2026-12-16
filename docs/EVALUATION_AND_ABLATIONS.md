# Held-Out Evaluation & Ablations Report

All models were evaluated under **identical search budgets** (`max_tokens=512`, `max_time_s=15.0`, `max_expansions=48`, `beam_width=4`, `max_depth=8`, `top_k_premises=8`) against the real persistent Lean 4.36.0 + Mathlib kernel REPL (`lean/ReplMain.lean`), running end-to-end on a **Colab NVIDIA Tesla T4 GPU** (`15,360 MiB VRAM`, CUDA 13.0, FP32 weights/training for `Qwen/Qwen2.5-Coder-0.5B`).

Raw machine-readable results are committed in [`artifacts/eval_summary.json`](../artifacts/eval_summary.json) and per-theorem REPL traces in [`artifacts/`](../artifacts/).

---

## 1. Corpus & Split Summary

From [`splits/split_manifest.json`](../splits/split_manifest.json):
- **Total theorems**: `120` across 6 dependency- and time-ordered Lean modules (`369` traced tactic transitions)
  - `train`: `78` theorems, `224` transitions (`Foundations` `2025-01-10`, `NatArith` `2025-02-14`, `ListTheory` `2025-03-20`, `AlgebraCore` `2025-05-05`)
  - `val`: `18` theorems, `57` transitions (`OrderNumber` `2025-07-18`)
  - `test`: `24` theorems, `88` transitions (`HeldoutFrontier` `2025-10-01`)
- **Stage-1 SFT (`sft-lora`)**: `224` `(goal_state, permitted_premises) -> tactic` training pairs, `6` epochs, batch size `4`, LR `3e-4`, epoch losses `[1.3302, 0.691, 0.4007, 0.2959, 0.2255, 0.1742]`, training time `349.64s`.
- **Stage-2 Verifier-Filtered Search (`vf-search-lora`)**: searched `78` `train` theorems with Stage-1 `sft-lora` (`max_tokens=256`, `max_time_s=8.0`, `max_expansions=24`, `beam_width=4`), yielding `25` Lean-kernel-verified proofs (`66` filtered transitions), combined with the `224` SFT transitions (`290` total examples), fine-tuned for `6` epochs (LR `2e-4`), epoch losses `[1.3641, 0.5818, 0.3694, 0.2732, 0.1812, 0.1256]`, stage-2 training wall time `452.64s` (`802.28s` cumulative).

*(Note: Because Lean `.thmInfo` constants do not expose unfolded proof bodies via `cinfo.value?` during static module inspection in `TracerMain.lean`, static `kernel_premises` in the manifest were `[]` so dense contrastive loss recorded `0.0` and retrieval relied on subtoken BM25 + orthogonal-projection similarity over permitted premises `P(tau)`. Kernel `premises_used` were extracted live from elaborated `proofExpr` inside `ReplMain.lean` during search.)*

---

## 2. Main Comparison Under Identical Budgets

### Held-Out Test Split (`TacticBench.HeldoutFrontier`, `n = 24`)

| Variant | Solved | Solve Rate | Mean Attempts | Mean Expansions | Mean Tokens (All) | Mean Tokens / Solved Proof | Eval Wall (s) | Train Wall (s) | Total Compute (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base-zero-shot` | 0 / 24 | 0.00% | 3.00 | 1.00 | 96.0 | — | 34.94 | 0.00 | 34.94 |
| `retrieval-only` | 3 / 24 | 12.50% | 15.17 | 3.88 | 47.2 | 29.3 | 61.35 | 0.00 | 61.35 |
| `sft-lora` | **8 / 24** | **33.33%** | 14.92 | 4.17 | 245.1 | 150.8 | 160.62 | 349.64 | 510.25 |
| `vf-search-lora` | 5 / 24 | 20.83% | 14.83 | 4.58 | 299.8 | **136.4** | 171.86 | 802.28 | 974.14 |

### Validation Split (`TacticBench.OrderNumber`, `n = 18`)

| Variant | Solved | Solve Rate | Mean Attempts | Mean Expansions | Mean Tokens (All) | Mean Tokens / Solved Proof | Eval Wall (s) | Train Wall (s) | Total Compute (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base-zero-shot` | 0 / 18 | 0.00% | 2.28 | 1.00 | 72.9 | — | 26.05 | 0.00 | 26.05 |
| `retrieval-only` | 2 / 18 | 11.11% | 16.44 | 4.17 | 48.8 | 14.5 | 56.07 | 0.00 | 56.07 |
| `sft-lora` | **4 / 18** | **22.22%** | 21.17 | 5.67 | 304.1 | **127.0** | 138.41 | 349.64 | 488.05 |
| `vf-search-lora` | 3 / 18 | 16.67% | 18.22 | 5.33 | 371.9 | 297.3 | 135.55 | 802.28 | 937.83 |

Key observations:
- **`sft-lora` more than doubles the `retrieval-only` baseline** on held-out `test` (`33.33%` vs `12.50%`) and doubles it on `val` (`22.22%` vs `11.11%`), whereas untuned `Qwen/Qwen2.5-Coder-0.5B` (`base-zero-shot`) achieves `0.00%` because `24 / 24` root proposals fail Lean syntax parsing (`SYNTAX_ERROR`).
- **Stage-2 `vf-search-lora` lowers tokens per solved proof (`136.4` vs `150.8` on `test`)**, and uniquely solves [`tst_doubleAdd_arith_step`](../artifacts/traces_test_vf_search_lora.jsonl), which `sft-lora` missed. However, retraining for `6` more epochs on longer verifier-filtered induction trajectories drove training loss down to `0.1256` and increased token consumption per step (`mean_tokens_all` rose from `245.1` to `299.8`), pushing `TOKEN_BUDGET` exhaustions from `3` (`sft-lora`) up to `8` (`vf-search-lora`) under the fixed `512`-token cap.

---

## 3. Controlled Ablation Study (`test`, `n = 24`)

All ablations run `vf-search-lora` against the identical Lean 4 REPL, varying only one component at a time:

| Ablation | Condition Varied | Solved | Solve Rate | Mean Attempts | Mean Expansions | Mean Tokens (All) | Mean Tokens / Solved | Eval Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vf-search-lora` (full) | `B=4`, `top_k=8`, `max_tokens=512` | 5 / 24 | 20.83% | 14.83 | 4.58 | 299.8 | 136.4 | 171.86 |
| `ablation-tok-256` | Token cap `512 -> 256` | 5 / 24 | 20.83% | 9.71 | 3.42 | 210.4 | 136.4 | 132.03 |
| `ablation-tok-128` | Token cap `512 -> 128` | 3 / 24 | 12.50% | 6.17 | 2.42 | 132.2 | 113.7 | 90.63 |
| `ablation-greedy-b1` | Beam width `B=4 -> B=1` (no search) | 4 / 24 | 16.67% | 3.25 | 3.25 | 29.5 | 10.5 | 43.14 |
| `ablation-no-premises` | Premise retrieval removed (`top_k=0`) | 6 / 24 | 25.00% | 12.29 | 3.83 | 290.3 | 246.0 | 118.22 |

Takeaways from the ablations:
1. **Best-first search vs greedy (`B=4` vs `B=1`)**: Disabling search branching (`ablation-greedy-b1`) drops solved proofs (`5 -> 4`) with `19 / 24` immediate `TACTIC_FAILED` exits.
2. **Token budget sensitivity (`128` / `256` / `512`)**: Tightening `max_tokens` to `128` cuts solve rate sharply from `20.83%` to `12.50%`, with `21 / 24` theorems exhausting `TOKEN_BUDGET`.
3. **Permitted-premise conditioning tradeoff**: With `top_k=0` (`ablation-no-premises`), `TOKEN_BUDGET` failures drop from `8` to `4` (releasing search budget by skipping premise lines), solving `tst_doubleAdd_parity_sum` via `unfold doubleAdd arithSum; omega`, yet `TACTIC_FAILED` rises from `3` to `10` and `mean_tokens_per_solved_proof` jumps by `+80%` (`136.4 -> 246.0`). Premise conditioning is essential for lemma-specific algebraic inequalities solved by `sft-lora` (`tst_am_gm_four_sum` via `alg_double_sqSum_eq` + `alg_sqSum_add_quadForm`, `tst_quadForm_triangle_bound` via `alg_quadForm_eq_sq` + `alg_sqSum_nonneg`).

---

## 4. Sample Lean-Verified Held-Out Proof Traces

All proofs below passed `replay_verify` (`statement_correct = true`, `proof_valid = true`, `provenance_ok = true`, standard Lean axioms only):

- **`TacticBench.HeldoutFrontier.tst_am_gm_four_sum`** (solved autonomously by `sft-lora` with an alternative proof distinct from the corpus gold proof; axioms: `propext`, `Quot.sound`, `tokens=260`, `6.46s`):
  ```lean
  intro x y
  have h := alg_double_sqSum_eq x y
  have h := alg_sqSum_add_quadForm x y
  nlinarith
  ```
- **`TacticBench.HeldoutFrontier.tst_quadForm_triangle_bound`** (solved by `sft-lora`; `tokens=104`, `3.91s`):
  ```lean
  intro x y
  rw [alg_quadForm_eq_sq]
  have h := alg_sqSum_nonneg x y
  nlinarith
  ```
- **`TacticBench.HeldoutFrontier.tst_oddSum_double_ge_arith`** (solved by `sft-lora`; `tokens=152`, `3.95s`):
  ```lean
  intro n
  induction n with | zero => simp [arithSum] | succ k ih => simp [oddSum, arithSum, ih]; omega
  ```
- **`TacticBench.HeldoutFrontier.tst_doubleAdd_arith_step`** (solved by `vf-search-lora`; `tokens=184`, `7.31s`):
  ```lean
  intro n
  unfold doubleAdd
  induction n with | zero => simp [arithSum] | succ k ih => simp [arithSum, Nat.mul_eq_add (ih k)]; ring
  ```
