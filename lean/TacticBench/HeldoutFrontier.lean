-- MODULE_TIMESTAMP: 2025-10-01
-- SPLIT: test
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import TacticBench.Foundations
import TacticBench.NatArith
import TacticBench.ListTheory
import TacticBench.AlgebraCore
import TacticBench.OrderNumber

namespace TacticBench.HeldoutFrontier

open TacticBench.Foundations
open TacticBench.NatArith
open TacticBench.ListTheory
open TacticBench.AlgebraCore
open TacticBench.OrderNumber

theorem tst_sqSum_abs_prod_bound (x y : Int) : 2 * x * y ≤ sqSum x y ∧ -(2 * x * y) ≤ sqSum x y := by
  exact ⟨alg_sqSum_ge_double_prod x y, val_sqSum_ge_neg_double_prod x y⟩

theorem tst_quadForm_neg_shift (x y c : Int) : quadForm (x - c) (y - c) = quadForm x y := by
  rw [alg_quadForm_eq_sq, alg_quadForm_eq_sq]
  ring

theorem tst_oddSum_plus_arith_parity (n : Nat) : oddSum n + 2 * arithSum n = n * (2 * n + 1) := by
  rw [nat_oddSum_eq_sq, nat_arithSum_double]
  ring

theorem tst_sumList_double_reverse (xs : List Nat) : sumList (xs.reverse.map (fun x => 2 * x)) = 2 * sumList xs := by
  rw [lst_sumList_map_double, lst_sumList_reverse]

theorem tst_doubleAdd_arith_step (n : Nat) : doubleAdd (arithSum (n + 1)) 0 = doubleAdd (arithSum n) 0 + 2 * (n + 1) := by
  rw [fnd_doubleAdd_zero_right, fnd_doubleAdd_zero_right, nat_arithSum_succ]
  ring

theorem tst_sumList_replicate_append (n m x : Nat) : sumList (List.replicate n x ++ List.replicate m x) = (n + m) * x := by
  rw [lst_sumList_append, lst_sumList_replicate, lst_sumList_replicate]
  ring

theorem tst_cauchy_unit_diag (a b x y : Int) : 2 * (a * x + b * y) ≤ sqSum a b + sqSum x y := by
  have h1 := alg_sqSum_ge_double_prod a x
  have h2 := alg_sqSum_ge_double_prod b y
  unfold sqSum at *
  linarith

theorem tst_am_gm_four_sum (x y : Int) : 4 * x * y ≤ 2 * sqSum x y := by
  have h1 := alg_am_gm_int x y
  have h2 := val_double_sqSum_ge_sq_sum x y
  linarith

theorem tst_cubeSum_neg_cancel (a : Int) : cubeSum a (-a) = 0 := by
  rw [alg_cubeSum_factor]
  ring

theorem tst_arithSum_square_diff (n : Nat) : arithSum (n + 1) * arithSum (n + 1) - arithSum n * arithSum n = (n + 1) * (n + 1) * (n + 1) := by
  have h1 := nat_arithSum_double (n + 1)
  have h2 := nat_arithSum_double n
  have hsq : arithSum n * arithSum n ≤ arithSum (n + 1) * arithSum (n + 1) := Nat.mul_le_mul (nat_arithSum_mono_step n) (nat_arithSum_mono_step n)
  zify [hsq] at h1 h2 ⊢
  nlinarith

theorem tst_linBlend_sum_zero (a b c : Int) : linBlend a b c + linBlend (-a) (-b) (-c) = 0 := by
  rw [← alg_linBlend_add]
  simp [alg_linBlend_zero]

theorem tst_sumList_range_oddSum_rel (n : Nat) : 2 * sumList (List.range (n + 1)) - oddSum n = n := by
  rw [lst_sumList_range_eq_arithSum]
  have h := val_arithSum_oddSum_rel n
  omega

theorem tst_pairWeight_reverse_list (xs : List Nat) (w y : Nat) : pairWeight w (sumList xs.reverse) y = pairWeight w (sumList xs) y := by
  rw [lst_sumList_reverse]

theorem tst_doubleAdd_mono_sumList (xs ys : List Nat) (b1 b2 : Nat) : b1 ≤ b2 → doubleAdd (sumList xs) b1 ≤ doubleAdd (sumList (xs ++ ys)) b2 := by
  intro hb
  apply fnd_doubleAdd_mono
  rw [lst_sumList_append]
  omega
  exact hb

theorem tst_cauchy_three_four_five (x y : Int) : (4 * x - 3 * y) * (4 * x - 3 * y) ≤ 25 * sqSum x y := by
  have h := alg_cauchy_2d 4 (-3) x y
  have h25 : sqSum 4 (-3) = 25 := by unfold sqSum; norm_num
  rw [h25] at h
  have heq : (4 * x - 3 * y) * (4 * x - 3 * y) = (4 * x + (-3) * y) * (4 * x + (-3) * y) := by ring
  rw [heq]
  exact h

theorem tst_sqSum_add_eq_zero_iff (a b : Int) : sqSum a b = 0 ↔ a = 0 ∧ b = 0 := by
  constructor
  exact val_linBlend_sqSum_zero a b
  intro h
  rcases h with ⟨ha, hb⟩
  subst ha hb
  unfold sqSum
  norm_num

theorem tst_sumList_map_add_reverse (xs : List Nat) (c : Nat) : sumList (xs.reverse.map (fun x => x + c)) = sumList xs + c * xs.length := by
  rw [lst_sumList_map_add_const, lst_sumList_reverse, List.length_reverse]

theorem tst_oddSum_double_ge_arith (n : Nat) : 2 * arithSum n ≤ oddSum n + n := by
  have h := val_arithSum_oddSum_rel n
  omega

theorem tst_quadForm_triangle_bound (x y : Int) : 0 ≤ quadForm x y + sqSum x y := by
  have hq := alg_quadForm_nonneg x y
  have hs := alg_sqSum_nonneg x y
  linarith

theorem tst_arithSum_doubleAdd_chain (n b : Nat) : doubleAdd (arithSum n) b = 2 * sumList (List.range (n + 1)) + b := by
  rw [← lst_sumList_range_eq_arithSum]
  rfl

theorem tst_linBlend_scale_neg (a b c : Int) : linBlend (-a) (-b) (-c) = -linBlend a b c := by
  have h := alg_linBlend_scale (-1) a b c
  simpa using h

theorem tst_sumList_append_symm_reverse (xs ys : List Nat) : sumList (xs ++ ys).reverse = sumList (ys ++ xs) := by
  rw [val_sumList_append_reverse, lst_sumList_append]
  omega

theorem tst_doubleAdd_parity_sum (n : Nat) : doubleAdd (n / 2) (n % 2) + arithSum n = n + arithSum n := by
  rw [nat_doubleAdd_parity_decomp]

theorem tst_pairWeight_sumList_append (xs ys : List Nat) (w y : Nat) : pairWeight w (sumList (xs ++ ys)) y = w * sumList xs + w * sumList ys + y := by
  rw [lst_sumList_append]
  unfold pairWeight
  ring

end TacticBench.HeldoutFrontier
