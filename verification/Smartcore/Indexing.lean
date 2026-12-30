module

public import Std

@[expose] public section

/-!
# DenseMatrix indexing (#679)

Rust source: `src/linalg/basic/matrix.rs`, `DenseMatrix::new` (271-295)
and `Array::get` for `DenseMatrix` (512-526).

Assume the inputs represent Rust `usize` values, `len` is `values.len()`,
and the matrix retains its constructor invariants. Natural numbers model
exact arithmetic. A result below `2 ^ bits` fits in `usize`. The coordinate
hypotheses mean that execution passed the panic guard. This model does
not cover allocation, pointer arithmetic, or matrix views.
-/

namespace Smartcore

/-- `checked_mul` returns `Some(len)` and the length check succeeds. -/
def newOk (bits rows cols len : Nat) : Prop :=
  rows * cols < 2 ^ bits ∧ rows * cols = len

def getProduct (columnMajor : Bool) (rows cols row col : Nat) : Nat :=
  if columnMajor then col * rows else cols * row

def getOffset (columnMajor : Bool) (rows cols row col : Nat) : Nat :=
  let product := getProduct columnMajor rows cols row col
  if columnMajor then product + row else col + product

variable {bits rows cols len row col : Nat}

theorem columnMajor_lt (hr : row < rows) (hc : col < cols) :
    getOffset true rows cols row col < rows * cols := by
  change col * rows + row < rows * cols
  rw [Nat.mul_comm rows cols]
  have h := Nat.mul_le_mul_right rows hc
  rw [Nat.succ_mul] at h
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hr _) h

theorem rowMajor_lt (hr : row < rows) (hc : col < cols) :
    getOffset false rows cols row col < rows * cols := by
  change col + cols * row < rows * cols
  rw [Nat.add_comm, Nat.mul_comm cols row]
  have h := Nat.mul_le_mul_right cols hr
  rw [Nat.succ_mul] at h
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hc _) h

/-- Both arithmetic operations fit, and the vector access is in bounds. -/
def getSafe (bits : Nat) (layout : Bool) (rows cols len row col : Nat) : Prop :=
  getProduct layout rows cols row col < 2 ^ bits ∧
  getOffset layout rows cols row col < 2 ^ bits ∧
  getOffset layout rows cols row col < len

theorem get_safe (layout : Bool) (ok : newOk bits rows cols len)
    (hr : row < rows) (hc : col < cols) :
    getSafe bits layout rows cols len row col := by
  have bound : getOffset layout rows cols row col < rows * cols := by
    cases layout
    · exact rowMajor_lt hr hc
    · exact columnMajor_lt hr hc
  have fits := Nat.lt_trans bound ok.1
  refine ⟨?_, fits, ok.2 ▸ bound⟩
  apply Nat.lt_of_le_of_lt _ fits
  cases layout <;> simp [getOffset]

theorem get_safe_32 (layout : Bool) (ok : newOk 32 rows cols len)
    (hr : row < rows) (hc : col < cols) :
    getSafe 32 layout rows cols len row col :=
  get_safe layout ok hr hc

theorem get_safe_64 (layout : Bool) (ok : newOk 64 rows cols len)
    (hr : row < rows) (hc : col < cols) :
    getSafe 64 layout rows cols len row col :=
  get_safe layout ok hr hc

theorem empty_new_iff (empty : rows = 0 ∨ cols = 0) :
    newOk bits rows cols len ↔ len = 0 := by
  have pos : 0 < 2 ^ bits := Nat.pow_pos (by decide)
  rcases empty with h | h <;> simp [newOk, h, pos, eq_comm]

theorem empty_get_rejected (empty : rows = 0 ∨ cols = 0) :
    rows ≤ row ∨ cols ≤ col := by
  omega

end Smartcore
