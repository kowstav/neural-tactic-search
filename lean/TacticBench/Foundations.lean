-- MODULE_TIMESTAMP: 2025-01-10
-- SPLIT: train
namespace TacticBench.Foundations

def doubleAdd (a b : Nat) : Nat := 2 * a + b
def sqSum (a b : Int) : Int := a * a + b * b
def pairWeight (w x y : Nat) : Nat := w * x + y

theorem fnd_and_comm_imp (P Q : Prop) : P ∧ Q → Q ∧ P := by
  intro h
  exact ⟨h.2, h.1⟩

theorem fnd_or_comm_imp (P Q : Prop) : P ∨ Q → Q ∨ P := by
  intro h
  rcases h with hp | hq
  exact Or.inr hp
  exact Or.inl hq

theorem fnd_imp_trans (P Q R : Prop) : (P → Q) → (Q → R) → P → R := by
  intro hpq hqr hp
  exact hqr (hpq hp)

theorem fnd_doubleAdd_zero_right (a : Nat) : doubleAdd a 0 = 2 * a := by
  unfold doubleAdd
  omega

theorem fnd_doubleAdd_zero_left (b : Nat) : doubleAdd 0 b = b := by
  unfold doubleAdd
  omega

theorem fnd_doubleAdd_succ_left (a b : Nat) : doubleAdd (a + 1) b = doubleAdd a b + 2 := by
  unfold doubleAdd
  omega

theorem fnd_doubleAdd_succ_right (a b : Nat) : doubleAdd a (b + 1) = doubleAdd a b + 1 := by
  unfold doubleAdd
  omega

theorem fnd_doubleAdd_ge_left (a b : Nat) : a ≤ doubleAdd a b := by
  unfold doubleAdd
  omega

theorem fnd_doubleAdd_ge_right (a b : Nat) : b ≤ doubleAdd a b := by
  unfold doubleAdd
  omega

theorem fnd_doubleAdd_mono (a1 a2 b1 b2 : Nat) : a1 ≤ a2 → b1 ≤ b2 → doubleAdd a1 b1 ≤ doubleAdd a2 b2 := by
  intro ha hb
  unfold doubleAdd
  omega

theorem fnd_sqSum_symm (a b : Int) : sqSum a b = sqSum b a := by
  unfold sqSum
  rw [Int.add_comm]

theorem fnd_sqSum_zero_right (a : Int) : sqSum a 0 = a * a := by
  unfold sqSum
  simp

theorem fnd_sqSum_neg_left (a b : Int) : sqSum (-a) b = sqSum a b := by
  unfold sqSum
  simp [Int.neg_mul_neg]

theorem fnd_sqSum_neg_right (a b : Int) : sqSum a (-b) = sqSum a b := by
  unfold sqSum
  simp [Int.neg_mul_neg]

theorem fnd_pairWeight_zero (x y : Nat) : pairWeight 0 x y = y := by
  unfold pairWeight
  omega

theorem fnd_pairWeight_one (x y : Nat) : pairWeight 1 x y = x + y := by
  unfold pairWeight
  omega

theorem fnd_pairWeight_mono_right (w x y1 y2 : Nat) : y1 ≤ y2 → pairWeight w x y1 ≤ pairWeight w x y2 := by
  intro hy
  unfold pairWeight
  omega

theorem fnd_bool_not_not (b : Bool) : (!(!b)) = b := by
  cases b
  rfl
  rfl

end TacticBench.Foundations
