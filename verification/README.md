# Smartcore verification

These Lean models describe the Rust sources at `v0.10.1` (`4b8ef33`).
The branch at `40ac3e0` has identical Rust sources. See issue #679.
The proofs apply to the handwritten models. The correspondence to Rust
requires human review. No extractor, compiler or machine code is verified.

## Check the proofs

Install [Elan](https://github.com/leanprover/elan). From the repository root:

```sh
shasum -a 256 -c verification/sources.sha256
cd verification
lake exe cache get Mathlib.Basic.Real.Basic Mathlib.Data.Matrix.Mul Mathlib.Algebra.BigOperators.Fin Mathlib.Analysis.Real.Sqrt Mathlib.LinearAlgebra.Matrix.NonsingularInverse Mathlib.Tactic.FieldSimp Mathlib.Tactic.LinearCombination Mathlib.Tactic.Ring
lake build
lake env bash test-audit.sh
```

Lake uses the pinned Lean toolchain and dependency manifest. The root
`Smartcore.lean` imports each proof module. Warnings are errors. The
default Lake target, `Audit.lean`, uses an ordinary import to access the
proof bodies. Adding a `module` header to the audit can hide dependencies
of imported theorems. `lake build Smartcore` alone skips the audit.
The audit checks transitive dependencies of public `Smartcore` theorems with
`Lean.collectAxioms`. Only `propext`, `Classical.choice` and `Quot.sound`
are permitted. To inspect a theorem, use `#print axioms Smartcore.get_safe`
in a Lean file that imports `Smartcore`.

The audit rejects an empty scan and reports counts by source module.
Counts include Lean-generated theorem declarations. CI also checks that
each `Smartcore/*.lean` file contributes a theorem. Keep public theorems
under the `Smartcore` namespace. `test-audit.sh` imports a temporary
module with a forbidden axiom behind a private helper and verifies the
specific failure. It also checks that an empty import list fails. Neither
test changes the tracked proof files.

CI reports whole-file hash changes as warnings and still runs Lean.
If a file changes, compare the new Rust code
with the model, adjust the proof if needed, then update the affected hash
and record the reviewed revision. A hash mismatch signals a review, even
for unrelated edits. A match alone does not prove semantic equivalence.
Keep these checks separate from normal Rust builds. `cargo package --list`
must contain no `verification/` files.

## Optional Rust check

Use Kani 0.69.0 locally or select the manual verification workflow once
it is on the default branch. Neither proof job needs to be a required
branch check. From the repository root:

```sh
cd verification/kani
cargo test
cargo install --locked kani-verifier --version 0.69.0
cargo kani setup
cargo kani --harness rectangular_get
```

The separate crate calls the production `DenseMatrix::new` and `get`.
Kani selects a symbolic layout and any valid coordinate in a fixed 2 by 3
matrix of six distinct bytes. The expected values use a nested array,
independent of the storage offset formula. The ordinary test enumerates
the same 12 cases. This check can detect an incorrect stride even after
a hash update. It does not prove arbitrary Rust shapes, connect the Rust
and Lean semantics, or check floating-point Gram products.

## Verification order

1. `Smartcore/Numbers.lean` models the operations used from `Number`.
   It also compares the default `square` methods of `RealNumber` and
   `FloatNumber`. It assumes no field laws or floating-point identities.
2. `Smartcore/Arrays.lean` models `ArrayView1::dot` for two views of
   equal length. The iterator must visit each valid index in order.
   `dot_eq_direct` relates the zipped iterator to indexed accumulation
   if the scalar's `Sum` agrees with the zero-initialised `+=` loop.
   The trait bounds alone do not imply this condition. In particular,
   check signed zero before claiming that floating-point bits agree.
3. Check matrix storage and operations against these assumptions.

## Zero-copy and performance

Rust reads borrowed views with `iterator(0)` or `get`. The Lean lists
describe the order of reads. Do not translate them into temporary Rust
vectors. Preserve iteration order, avoid clones and transposed copies,
and keep proof checks out of the production path.

For a proposed Rust optimisation, compare release builds on the same
machine with identical inputs and compiler flags. Check both storage
orders, strided views, empty dimensions and rectangular shapes. Compare
output bits, peak memory, allocation counts and median time over repeated
interleaved runs. Separate required output storage from iterator overhead
and temporary input buffers. Report regressions before merging. The Lean
proofs do not measure latency, allocations or compiler optimisations.

## Matrix scope

`Smartcore/Indexing.lean` models `DenseMatrix::new` and `get` in
`src/linalg/basic/matrix.rs`. For valid coordinates, `get_safe` bounds
the intermediate product and final sum for either layout. The proof
assumes the checked dimensions match the backing length. A matrix built
by another path, including deserialisation, needs the same invariant.
The 32-bit and 64-bit results use natural-number bounds. Empty matrices
have no valid coordinate.

`Smartcore/Matmul.lean` models `Array2::ab` and its `matmul` path in
`src/linalg/basic/arrays.rs`. For compatible shapes, `indices_valid`
checks both reads and the output coordinate. `ab_correct` proves the
shape and the ordered dot product in each cell. This includes empty inner
dimensions and all four transpose cases. The proof assumes that the
output size fits in `usize` and allocation succeeds. Compatible inputs
alone do not guarantee this: `(usize::MAX x 0) * (0 x 2)` has an
unrepresentable output size. The model assumes total scalar operations
and makes no claim about rounding errors or machine-level bit patterns.

`Smartcore/Gram.lean` uses the `true, false` case for `a.ab(true, a, false)`
in `src/linear/lasso_optimizer.rs`. `Gram.eq_transpose_mul` identifies
the full product with Mathlib's transpose product over the real numbers.
The remaining results cover the shape, individual entries, symmetry,
diagonal sums of squares and empty dimensions. They do not cover lazy
normalisation, a triangular optimisation or IEEE 754 arithmetic.

## Regression summary scope

`Smartcore/Summary.lean` models `LinearRegression::summary` in
`src/linear/linear_regression.rs` over the real numbers.
`tss_eq_ess_add_rss` proves that the total sum of squares is the explained
plus the residual sum of squares. `r2_eq_ess_div_tss` gives the same result
for R². Both theorems assume the normal equations: the residuals are
orthogonal to each feature and to the intercept column. Rust checks this
condition only up to a tolerance. The model does not include the adjusted
R² and the statistics of the intercept.

`fStatistic_eq_tStatistic_sq` proves that the F-statistic is the square of
the t-statistic for one predictor. The model defines a standard error with
the inverse of `AᵀA`, where `A = [X, 1]`. Rust calculates the same diagonal
from the centered features. No proof connects the Rust calculation, with its
SVD and column scales, to the model. For one predictor, `gram_inverse_one`
proves that the diagonal element is `1 / sxx`, where `sxx` is the sum of the
squared deviations of the predictor. The proofs do not cover rounding errors.

## Extraction assessment

Start a separate extraction experiment with the constructor and index
calculation. Check how the extractor handles `checked_mul`, `Vec` access,
closures and formatted errors. Inspect all opaque definitions before
using a translated function. `Array2` also needs generic arithmetic,
dynamic dispatch on `&dyn ArrayView2<T>`, nested loops and mutable writes.
Do not change production code to make extraction easier.

The [Aeneas revision reviewed](https://github.com/AeneasVerif/aeneas/tree/f06cd91e15348b9f52dd41a932ba96f5c3cfbb95)
pins [Charon](https://github.com/AeneasVerif/charon/blob/bea3fcc27f625ee05ffe2a1acd1d761e8d2f32b9/docs/usage.md)
and uses Lean 4.38.0-rc2. This project uses 4.36.0. Test extraction in
isolation and reconcile toolchain versions before importing generated
definitions. No extraction has been run. Each change to a modelled Rust
function needs a manual comparison until that step is automated.
