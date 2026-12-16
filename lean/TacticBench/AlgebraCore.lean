-- MODULE_TIMESTAMP: 2025-05-05
-- SPLIT: train
import Mathlib.Tactic.Omega
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import TacticBench.Foundations
import TacticBench.NatArith
import TacticBench.ListTheory

namespace TacticBench.AlgebraCore

open TacticBench.Foundations
open TacticBench.NatArith
open TacticBench.ListTheory

def quadForm (x y : Int) : Int := x * x - 2 * x * y + y * y
def cubeSum (a b : Int) : Int := a * a * a + b * b * b
def linBlend (a b c : Int) : Int := 2 * a + 3 * b - c

theorem alg_quadForm_eq_sq (x y : Int) : quadForm x y = (x - y) * (x - y) := by
  unfold quadForm
  ring

theorem alg_quadForm_nonneg (x y : Int) : 0 ≤ quadForm x y := by
  rw [alg_quadForm_eq_sq]
  nlinarith

theorem alg_quadForm_symm (x y : Int) : quadForm x y = quadForm y x := by
  unfold quadForm
  ring

theorem alg_sqSum_ge_double_prod (x y : Int) : 2 * x * y ≤ sqSum x y := by
  have h := alg_quadForm_nonneg x y
  unfold quadForm at h
  unfold sqSum
  linarith

theorem alg_sqSum_nonneg (x y : Int) : 0 ≤ sqSum x y := by
  unfold sqSum
  nlinarith

theorem alg_double_sqSum_eq (x y : Int) : 2 * sqSum x y = (x + y) * (x + y) + (x - y) * (x - y) := by
  unfold sqSum
  ring

theorem alg_sq_add_sub_diff (x y : Int) : (x + y) * (x + y) - (x - y) * (x - y) = 4 * x * y := by
  ring

theorem alg_cubeSum_factor (a b : Int) : cubeSum a b = (a + b) * (a * a - a * b + b * b) := by
  unfold cubeSum
  ring

theorem alg_cube_diff_factor (a b : Int) : a * a * a - b * b * b = (a - b) * (a * a + a * b + b * b) := by
  ring

theorem alg_linBlend_zero : linBlend 0 0 0 = 0 := by
  unfold linBlend
  norm_num

theorem alg_linBlend_add (a1 a2 b1 b2 c1 c2 : Int) : linBlend (a1 + a2) (b1 + b2) (c1 + c2) = linBlend a1 b1 c1 + linBlend a2 b2 c2 := by
  unfold linBlend
  ring

theorem alg_linBlend_scale (k a b c : Int) : linBlend (k * a) (k * b) (k * c) = k * linBlend a b c := by
  unfold linBlend
  ring

theorem alg_cauchy_2d (a b x y : Int) : (a * x + b * y) * (a * x + b * y) ≤ sqSum a b * sqSum x y := by
  unfold sqSum
  nlinarith [sq_nonneg (a * y - b * x)]

theorem alg_am_gm_int (x y : Int) : 4 * x * y ≤ (x + y) * (x + y) := by
  have h := alg_quadForm_nonneg x y
  unfold quadForm at h
  linarith

theorem alg_sumList_cast_double (xs : List Nat) : (sumList (xs.map (fun x => 2 * x)) : Int) = 2 * (sumList xs : Int) := by
  rw [lst_sumList_map_double]
  push_cast
  ring

theorem alg_arithSum_int_identity (n : Nat) : 2 * (arithSum n : Int) = (n : Int) * ((n : Int) + 1) := by
  have h := nat_arithSum_double n
  exact_mod_cast h

theorem alg_oddSum_int_identity (n : Nat) : (oddSum n : Int) = (n : Int) * (n : Int) := by
  have h := nat_oddSum_eq_sq n
  exact_mod_cast h

theorem alg_three_squares_nonneg (a b c : Int) : 0 ≤ sqSum a b + c * c := by
  have h := alg_sqSum_nonneg a b
  nlinarith

theorem alg_quadForm_diag (x : Int) : quadForm x x = 0 := by
  rw [alg_quadForm_eq_sq]
  ring

theorem alg_sqSum_add_quadForm (x y : Int) : sqSum x y + quadForm x y = 2 * x * x - 2 * x * y + 2 * y * y := by
  unfold sqSum quadForm
  ring

end TacticBench.AlgebraCore
