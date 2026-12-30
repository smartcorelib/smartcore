module

public import Std

@[expose] public section

namespace Smartcore

/- `src/numbers/basenum.rs`: use only the operations needed by the
   current proof. Zero and Mul model zero() and *. Add models the value
   after +=, without assuming associativity or a neutral element.
   Rust's Sum is a separate operation. -/
namespace Number

variable {α : Type} [Zero α] [Add α]

def orderedSum (xs : List α) : α :=
  xs.foldl (fun acc x => acc + x) 0

def AgreesWithLoop (rustSum : List α → α) : Prop :=
  ∀ xs, rustSum xs = orderedSum xs

theorem append_step (xs : List α) (x : α) :
    orderedSum (xs ++ [x]) = orderedSum xs + x := by
  unfold orderedSum
  rw [List.foldl_append]
  rfl

end Number

-- The default square methods in realnum.rs and floatnum.rs use only Mul.
-- The two Rust traits independently extend Number.
def RealNumber.square {α : Type} [Mul α] (x : α) : α := x * x
def FloatNumber.square {α : Type} [Mul α] (x : α) : α := x * x

theorem square_agreement {α : Type} [Mul α] (x : α) :
    RealNumber.square x = FloatNumber.square x := rfl

end Smartcore
