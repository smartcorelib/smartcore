module

public import Smartcore.Matmul
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.Algebra.BigOperators.Fin

@[expose] public section

/-!
`a.ab(true, a, false)` in `src/linear/lasso_optimizer.rs:34` uses the
transpose branch of `Array2::ab` in `src/linalg/basic/arrays.rs:1190-1223`.
We assume the access and allocation
conditions of `Smartcore.Matmul`. Only in-bounds values of `x` matter.
The proof uses exact real arithmetic. It does not cover floating-point
rounding, overflow, or the separate lazy normalisation algorithm.
-/

namespace Smartcore.Gram

open Matmul

theorem shape (m n : Nat) :
    let d := dims true false m n m n
    d.d1 = m ∧ d.d4 = m ∧ (d.d2, d.d3) = (n, n) :=
  ⟨rfl, rfl, rfl⟩

theorem dot_eq_sum {m : Nat} (a b : Fin m → ℝ) :
    dot a b = ∑ k, a k * b k := by
  induction m with
  | zero => simp [dot]
  | succ m ih =>
    unfold dot
    rw [List.finRange_succ_last, List.foldl_append, List.foldl_map, Fin.sum_univ_castSucc]
    exact congrArg (· + a (Fin.last m) * b (Fin.last m))
      (ih (fun k => a k.castSucc) (fun k => b k.castSucc))

variable (m n : Nat) (x : Nat → Nat → ℝ)

def input : Matrix (Fin m) (Fin n) ℝ := Matrix.of fun i j => x i.val j.val

def gram : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => cell true false m x x i.val j.val

theorem entry (i j : Fin n) :
    gram m n x i j = ∑ k : Fin m, x k.val i.val * x k.val j.val := by
  unfold gram
  rw [Matrix.of_apply, true_false_eq_dot, dot_eq_sum]

theorem eq_transpose_mul :
    gram m n x = (input m n x).transpose * input m n x := by
  ext i j
  rw [entry, Matrix.mul_apply]
  rfl

theorem symmetric : (gram m n x).transpose = gram m n x := by
  ext i j
  rw [Matrix.transpose_apply, entry, entry]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem diagonal_ordered (i : Fin n) :
    gram m n x i i = Number.orderedSum
      ((ArrayView1.iterator (fun k : Fin m => x k.val i.val)).map RealNumber.square) := by
  unfold gram
  rw [Matrix.of_apply, true_false_eq_dot, self_dot]

theorem diagonal (i : Fin n) :
    gram m n x i i = ∑ k : Fin m, x k.val i.val ^ 2 := by
  simp only [entry, pow_two]

theorem empty_rows : gram 0 n x = 0 := by
  ext i j
  rfl

theorem empty_columns : gram m 0 x = 0 := by
  ext i
  exact Fin.elim0 i

end Smartcore.Gram
