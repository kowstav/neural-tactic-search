-- MODULE_TIMESTAMP: 2025-02-14
-- SPLIT: train
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import TacticBench.Foundations

namespace TacticBench.NatArith

open TacticBench.Foundations

def arithSum : Nat → Nat
  | 0 => 0
  | n + 1 => arithSum n + (n + 1)

def oddSum : Nat → Nat
  | 0 => 0
  | n + 1 => oddSum n + (2 * n + 1)

theorem nat_arithSum_zero : arithSum 0 = 0 := by
  rfl

theorem nat_arithSum_succ (n : Nat) : arithSum (n + 1) = arithSum n + (n + 1) := by
  rfl

theorem nat_arithSum_double (n : Nat) : 2 * arithSum n = n * (n + 1) := by
  induction n with | zero => simp [arithSum] | succ k ih => simp [arithSum, Nat.mul_add, ih]; ring

theorem nat_arithSum_ge (n : Nat) : n ≤ arithSum n := by
  cases n
  simp [arithSum]
  rw [nat_arithSum_succ]
  omega

theorem nat_arithSum_mono_step (n : Nat) : arithSum n ≤ arithSum (n + 1) := by
  rw [nat_arithSum_succ]
  omega

theorem nat_oddSum_eq_sq (n : Nat) : oddSum n = n * n := by
  induction n with | zero => simp [oddSum] | succ k ih => simp [oddSum, ih]; ring

theorem nat_oddSum_mono_step (n : Nat) : oddSum n ≤ oddSum (n + 1) := by
  rw [nat_oddSum_eq_sq, nat_oddSum_eq_sq]
  nlinarith

theorem nat_doubleAdd_twice_arith (n : Nat) : doubleAdd (arithSum n) 0 = n * (n + 1) := by
  rw [fnd_doubleAdd_zero_right]
  exact nat_arithSum_double n

theorem nat_add_sq_identity (a b : Nat) : (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
  ring

theorem nat_diff_sq_identity (a b : Nat) : a ≤ b → b * b - a * a = (b - a) * (b + a) := by
  intro h
  have h2 : a * a ≤ b * b := Nat.mul_le_mul h h
  zify [h, h2]
  ring

theorem nat_mul_cancel_add (a b c : Nat) : a + b = a + c → b = c := by
  intro h
  omega

theorem nat_sub_add_cancel_ge (a b : Nat) : b ≤ a → (a - b) + b = a := by
  intro h
  omega

theorem nat_mod_two_lt (n : Nat) : n % 2 < 2 := by
  omega

theorem nat_div_two_double (n : Nat) : (2 * n) / 2 = n := by
  omega

theorem nat_even_odd_decomp (n : Nat) : 2 * (n / 2) + n % 2 = n := by
  omega

theorem nat_doubleAdd_parity_decomp (n : Nat) : doubleAdd (n / 2) (n % 2) = n := by
  unfold doubleAdd
  exact nat_even_odd_decomp n

theorem nat_pairWeight_double_eq (a b : Nat) : pairWeight 2 a b = doubleAdd a b := by
  unfold pairWeight doubleAdd
  rfl

theorem nat_sq_ge_self (n : Nat) : n ≤ n * n := by
  cases n
  simp
  nlinarith

theorem nat_cube_ge_sq (n : Nat) : n * n ≤ n * n * n := by
  cases n
  simp
  nlinarith

theorem nat_arithSum_pos_of_pos (n : Nat) : 0 < n → 0 < arithSum n := by
  intro h
  have hge := nat_arithSum_ge n
  omega

end TacticBench.NatArith
