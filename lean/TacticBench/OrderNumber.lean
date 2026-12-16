-- MODULE_TIMESTAMP: 2025-07-18
-- SPLIT: val
import Mathlib.Tactic.Omega
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import TacticBench.Foundations
import TacticBench.NatArith
import TacticBench.ListTheory
import TacticBench.AlgebraCore

namespace TacticBench.OrderNumber

open TacticBench.Foundations
open TacticBench.NatArith
open TacticBench.ListTheory
open TacticBench.AlgebraCore

theorem val_sqSum_ge_neg_double_prod (x y : Int) : -(2 * x * y) ≤ sqSum x y := by
  rw [← fnd_sqSum_neg_left]
  have h := alg_sqSum_ge_double_prod (-x) y
  linarith

theorem val_sqSum_plus_arith_nonneg (x y : Int) (n : Nat) : 0 ≤ sqSum x y + (arithSum n : Int) := by
  have h := alg_sqSum_nonneg x y
  omega

theorem val_double_sqSum_ge_sq_sum (x y : Int) : (x + y) * (x + y) ≤ 2 * sqSum x y := by
  have h := alg_double_sqSum_eq x y
  nlinarith

theorem val_double_arithSum_even (n : Nat) : (2 * arithSum n) % 2 = 0 := by
  omega

theorem val_oddSum_diff_arith (n : Nat) : oddSum (n + 1) - oddSum n = 2 * n + 1 := by
  simp [oddSum]

theorem val_arithSum_succ_double (n : Nat) : 2 * arithSum (n + 1) = (n + 1) * (n + 2) := by
  exact nat_arithSum_double (n + 1)

theorem val_sumList_append_reverse (xs ys : List Nat) : sumList (xs ++ ys).reverse = sumList xs + sumList ys := by
  rw [lst_sumList_reverse, lst_sumList_append]

theorem val_sumList_map_scaleAdd_append (xs ys : List Nat) (a b : Nat) : sumList ((xs ++ ys).map (scaleAdd a b)) = a * (sumList xs + sumList ys) + b * (xs.length + ys.length) := by
  rw [lst_sumList_map_scaleAdd, lst_sumList_append, List.length_append]
  ring

theorem val_doubleAdd_sumList_append (xs ys : List Nat) (b : Nat) : doubleAdd (sumList (xs ++ ys)) b = 2 * sumList xs + 2 * sumList ys + b := by
  rw [lst_sumList_append]
  unfold doubleAdd
  omega

theorem val_pairWeight_arithSum (n w y : Nat) : 2 * pairWeight w (arithSum n) y = w * (n * (n + 1)) + 2 * y := by
  unfold pairWeight
  rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm 2 w, Nat.mul_assoc w 2 (arithSum n), nat_arithSum_double]

theorem val_quadForm_shift (x y c : Int) : quadForm (x + c) (y + c) = quadForm x y := by
  rw [alg_quadForm_eq_sq, alg_quadForm_eq_sq]
  ring

theorem val_cubeSum_nonneg_of_sum_nonneg (a b : Int) : 0 ≤ a + b → 0 ≤ cubeSum a b := by
  intro hsum
  rw [alg_cubeSum_factor]
  have hq : 0 ≤ a * a - a * b + b * b := by nlinarith [alg_quadForm_nonneg a b]
  exact mul_nonneg hsum hq

theorem val_linBlend_sqSum_zero (a b : Int) : sqSum a b = 0 → a = 0 ∧ b = 0 := by
  intro h
  unfold sqSum at h
  constructor <;> nlinarith

theorem val_sumList_range_double_plus (n b : Nat) : doubleAdd (sumList (List.range (n + 1))) b = n * (n + 1) + b := by
  rw [lst_sumList_range_eq_arithSum]
  unfold doubleAdd
  rw [nat_arithSum_double]

theorem val_arithSum_oddSum_rel (n : Nat) : oddSum n + n = 2 * arithSum n := by
  rw [nat_oddSum_eq_sq, nat_arithSum_double]
  ring

theorem val_cauchy_sq_bound (x y : Int) : (3 * x + 4 * y) * (3 * x + 4 * y) ≤ 25 * sqSum x y := by
  have h := alg_cauchy_2d 3 4 x y
  have h25 : sqSum 3 4 = 25 := by unfold sqSum; norm_num
  linarith

theorem val_scale_oddSum (n c : Nat) : pairWeight c (oddSum n) 0 = c * (n * n) := by
  unfold pairWeight
  rw [nat_oddSum_eq_sq, Nat.add_zero]

theorem val_list_len_reverse_sum (xs : List Nat) : (xs.reverse ++ xs).length = 2 * xs.length := by
  simp [List.length_append, List.length_reverse]
  omega

end TacticBench.OrderNumber
