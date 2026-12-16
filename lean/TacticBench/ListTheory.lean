-- MODULE_TIMESTAMP: 2025-03-20
-- SPLIT: train
import Mathlib.Tactic.Ring
import TacticBench.Foundations
import TacticBench.NatArith

namespace TacticBench.ListTheory

open TacticBench.Foundations
open TacticBench.NatArith

def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

def scaleAdd (a b : Nat) (x : Nat) : Nat := a * x + b

theorem lst_sumList_nil : sumList [] = 0 := by
  rfl

theorem lst_sumList_cons (x : Nat) (xs : List Nat) : sumList (x :: xs) = x + sumList xs := by
  rfl

theorem lst_sumList_singleton (x : Nat) : sumList [x] = x := by
  simp [sumList]

theorem lst_sumList_append (xs ys : List Nat) : sumList (xs ++ ys) = sumList xs + sumList ys := by
  induction xs with | nil => simp [sumList] | cons h t ih => simp [sumList, ih]; omega

theorem lst_sumList_reverse (xs : List Nat) : sumList xs.reverse = sumList xs := by
  induction xs with | nil => simp [sumList] | cons h t ih => simp [sumList, lst_sumList_append, ih]; omega

theorem lst_sumList_replicate (n x : Nat) : sumList (List.replicate n x) = n * x := by
  induction n with | zero => simp [sumList] | succ k ih => simp [List.replicate_succ, sumList, ih]; ring

theorem lst_sumList_map_double (xs : List Nat) : sumList (xs.map (fun x => 2 * x)) = 2 * sumList xs := by
  induction xs with | nil => simp [sumList] | cons h t ih => simp [sumList, ih]; ring

theorem lst_sumList_map_add_const (xs : List Nat) (c : Nat) : sumList (xs.map (fun x => x + c)) = sumList xs + c * xs.length := by
  induction xs with | nil => simp [sumList] | cons h t ih => simp [sumList, ih]; ring

theorem lst_sumList_map_scaleAdd (xs : List Nat) (a b : Nat) : sumList (xs.map (scaleAdd a b)) = a * sumList xs + b * xs.length := by
  induction xs with | nil => simp [sumList] | cons h t ih => simp [scaleAdd, sumList, ih]; ring

theorem lst_sumList_le_length_mul_max (xs : List Nat) (m : Nat) : (∀ x ∈ xs, x ≤ m) → sumList xs ≤ xs.length * m := by
  intro hmem
  induction xs with | nil => simp [sumList] | cons h t ih => have hh := hmem h (by simp); have ht := ih (fun y hy => hmem y (by simp [hy])); simp [sumList, Nat.succ_mul]; omega

theorem lst_length_append_comm (xs ys : List Nat) : (xs ++ ys).length = (ys ++ xs).length := by
  simp [List.length_append]
  omega

theorem lst_length_map_reverse (xs : List Nat) (f : Nat → Nat) : (xs.map f).reverse.length = xs.length := by
  simp [List.length_reverse, List.length_map]

theorem lst_reverse_append_reverse (xs ys : List Nat) : (xs ++ ys).reverse = ys.reverse ++ xs.reverse := by
  simp [List.reverse_append]

theorem lst_doubleAdd_sumList (xs : List Nat) (b : Nat) : doubleAdd (sumList xs) b = sumList (xs.map (fun x => 2 * x)) + b := by
  unfold doubleAdd
  rw [lst_sumList_map_double]

theorem lst_sumList_append_symm (xs ys : List Nat) : sumList (xs ++ ys) = sumList (ys ++ xs) := by
  rw [lst_sumList_append, lst_sumList_append]
  omega

theorem lst_pairWeight_sumList (xs : List Nat) (w y : Nat) : pairWeight w (sumList xs) y = sumList (xs.map (fun x => w * x)) + y := by
  unfold pairWeight
  induction xs with | nil => simp [sumList] | cons h t ih => rw [List.map_cons, sumList, sumList, Nat.mul_add, Nat.add_assoc, ih]; ring

theorem lst_sumList_range_succ (n : Nat) : sumList (List.range (n + 1)) = sumList (List.range n) + n := by
  rw [List.range_succ, lst_sumList_append, lst_sumList_singleton]

theorem lst_sumList_range_eq (n : Nat) : 2 * sumList (List.range (n + 1)) = n * (n + 1) := by
  induction n with | zero => simp [sumList] | succ k ih => rw [lst_sumList_range_succ]; nlinarith [ih]

theorem lst_sumList_range_eq_arithSum (n : Nat) : sumList (List.range (n + 1)) = arithSum n := by
  have h1 := lst_sumList_range_eq n
  have h2 := nat_arithSum_double n
  omega

theorem lst_map_scaleAdd_append (xs ys : List Nat) (a b : Nat) : (xs ++ ys).map (scaleAdd a b) = xs.map (scaleAdd a b) ++ ys.map (scaleAdd a b) := by
  simp [List.map_append]

end TacticBench.ListTheory
