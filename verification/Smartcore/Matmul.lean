module

public import Smartcore.Arrays

@[expose] public section

/-!
Model of `Array2::matmul` and `Array2::ab` in src/linalg/basic/arrays.rs
(1164-1188 and 1190-1223). The false,false case calls `matmul`.
Assume allocation succeeds, shape and get agree, and set changes only its
target cell. Model each output cell separately. Total functions extend get
outside the matrix; `indices_valid` proves that the loops use only valid cells.
Assume zero, multiplication and += terminate and agree with Zero, Mul and Add.
No arithmetic laws or positive dimension assumptions are required.
-/

namespace Smartcore

namespace Matmul

structure Dims where
  d1 : Nat
  d2 : Nat
  d3 : Nat
  d4 : Nat

def dims (ta tb : Bool) (ar ac br bc : Nat) : Dims :=
  match ta, tb with
  | false, false => ⟨ac, ar, bc, br⟩
  | true, false => ⟨ar, ac, bc, br⟩
  | false, true => ⟨ac, ar, br, bc⟩
  | true, true => ⟨ar, ac, br, bc⟩

theorem shape (ta tb : Bool) (ar ac br bc : Nat) :
    dims ta tb ar ac br bc =
      ⟨if ta then ar else ac, if ta then ac else ar,
       if tb then br else bc, if tb then bc else br⟩ := by
  cases ta <;> cases tb <;> rfl

def reads (ta tb : Bool) (r c i : Nat) : (Nat × Nat) × (Nat × Nat) :=
  match ta, tb with
  | false, false => ((r, i), (i, c))
  | true, false => ((i, r), (i, c))
  | false, true => ((r, i), (c, i))
  | true, true => ((i, r), (c, i))

theorem indices_valid (ta tb : Bool) (ar ac br bc r c i : Nat) :
    let d := dims ta tb ar ac br bc
    let (a, b) := reads ta tb r c i
    d.d1 = d.d4 → r < d.d2 → c < d.d3 → i < d.d1 →
      a.1 < ar ∧ a.2 < ac ∧ b.1 < br ∧ b.2 < bc ∧
      r < (if ta then ac else ar) ∧ c < (if tb then br else bc) := by
  cases ta <;> cases tb <;> simp only [dims, reads, ↓reduceIte, Bool.false_eq_true] <;>
    omega

variable {α : Type} [Zero α] [Add α]

-- The accumulator after n iterations of the Rust inner loop.
def accumulate (term : Nat → α) : Nat → α
  | 0 => 0
  | n + 1 => accumulate term n + term n

theorem ascending (term : Nat → α) (n : Nat) :
    accumulate term n =
      (List.finRange n).foldl (fun s i => s + term i.val) 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [accumulate, ih, List.finRange_succ_last, List.foldl_append, List.foldl_map]
    rfl

variable [Mul α]

def cell (ta tb : Bool) (n : Nat) (a b : Nat → Nat → α) (r c : Nat) : α :=
  accumulate (fun i =>
    let (p, q) := reads ta tb r c i
    a p.1 p.2 * b q.1 q.2) n

theorem cell_eq_dot (ta tb : Bool) (n : Nat) (a b : Nat → Nat → α) (r c : Nat) :
    cell ta tb n a b r c =
      dot (fun i : Fin n => if ta then a i.val r else a r i.val)
          (fun i => if tb then b c i.val else b i.val c) := by
  unfold cell
  rw [ascending]
  cases ta <;> cases tb <;> rfl

theorem cell_eq_view_dot (ta tb : Bool) (n : Nat) (a b : Nat → Nat → α)
    (r c : Nat) (rustSum : List α → α) (h : Number.AgreesWithLoop rustSum) :
    cell ta tb n a b r c =
      ArrayView1.dot rustSum (fun i : Fin n => if ta then a i.val r else a r i.val)
          (fun i => if tb then b c i.val else b i.val c) := by
  rw [ArrayView1.dot_eq_loop rustSum h, cell_eq_dot]

theorem ab_correct (ta tb : Bool) (ar ac br bc : Nat) (a b : Nat → Nat → α) :
    let d := dims ta tb ar ac br bc
    (if ta then ar else ac) = (if tb then bc else br) →
      d.d1 = d.d4 ∧ (d.d2, d.d3) = (if ta then ac else ar, if tb then br else bc) ∧
      ∀ r : Fin d.d2, ∀ c : Fin d.d3,
        cell ta tb d.d1 a b r.val c.val =
          dot (fun i : Fin (if ta then ar else ac) =>
                 if ta then a i.val r.val else a r.val i.val)
              (fun i => if tb then b c.val i.val else b i.val c.val) := by
  rw [shape]
  intro d compatible
  exact ⟨compatible, rfl, fun r c => cell_eq_dot ta tb d.d1 a b r.val c.val⟩

theorem true_false_eq_dot (n : Nat) (a b : Nat → Nat → α) (r c : Nat) :
    cell true false n a b r c =
      dot (fun i : Fin n => a i.val r) (fun i => b i.val c) :=
  cell_eq_dot true false n a b r c

theorem empty_inner (ta tb : Bool) (a b : Nat → Nat → α) (r c : Nat) :
    cell ta tb 0 a b r c = 0 := rfl

end Matmul
end Smartcore
