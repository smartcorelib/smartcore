module

public import Smartcore.Numbers

@[expose] public section

namespace Smartcore

-- Fin n is the domain of valid get calls for an ArrayView1 of length n.
-- The list models the stream of reads, not a Rust allocation.
variable {α : Type} {n : Nat}

def ArrayView1.iterator (a : Fin n → α) : List α :=
  (List.finRange n).map a

theorem ArrayView1.iterator_length (a : Fin n → α) :
    (iterator a).length = n := by simp [iterator]

-- src/linalg/basic/arrays.rs:158-171. The shared n represents the shape check.
def ArrayView1.dot [Mul α] (rustSum : List α → α) (a b : Fin n → α) : α :=
  rustSum (((iterator a).zip (iterator b)).map (fun p => p.1 * p.2))

variable [Zero α] [Add α] [Mul α]

def dot (a b : Fin n → α) : α :=
  (List.finRange n).foldl (fun s k => s + a k * b k) 0

theorem ArrayView1.dot_eq_loop (rustSum : List α → α)
    (h : Number.AgreesWithLoop rustSum) (a b : Fin n → α) :
    ArrayView1.dot rustSum a b = Smartcore.dot a b := by
  have pairs (ks : List (Fin n)) :
      (ks.map a).zip (ks.map b) = ks.map (fun k => (a k, b k)) := by
    induction ks with
    | nil => rfl
    | cons k ks ih => simp [ih]
  unfold ArrayView1.dot iterator
  rw [h, pairs, List.map_map]
  unfold Number.orderedSum Smartcore.dot
  rw [List.foldl_map]
  rfl

theorem self_dot (a : Fin n → α) :
    dot a a = Number.orderedSum ((ArrayView1.iterator a).map RealNumber.square) := by
  unfold dot Number.orderedSum ArrayView1.iterator
  rw [List.map_map, List.foldl_map]
  rfl

-- Direct traversal reads one pair per index, with no input copies in the model.
def directDot (a b : Fin n → α) (count : Nat) (h : count ≤ n) : α :=
  match count with
  | 0 => 0
  | k + 1 =>
    let i : Fin n := ⟨k, h⟩
    directDot a b k (Nat.le_of_succ_le h) + a i * b i

theorem direct_prefix (a b : Fin n → α) (count : Nat) (h : count ≤ n) :
    directDot a b count h =
      (List.finRange count).foldl
        (fun s i => s + a (i.castLE h) * b (i.castLE h)) 0 := by
  induction count with
  | zero => rfl
  | succ k ih =>
    rw [directDot, ih, List.finRange_succ_last, List.foldl_append, List.foldl_map]
    rfl

theorem ArrayView1.dot_eq_direct (rustSum : List α → α)
    (h : Number.AgreesWithLoop rustSum) (a b : Fin n → α) :
    ArrayView1.dot rustSum a b = directDot a b n (Nat.le_refl n) := by
  rw [dot_eq_loop rustSum h, direct_prefix]
  rfl

end Smartcore
