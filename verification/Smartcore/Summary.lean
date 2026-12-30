module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

@[expose] public noncomputable section

/-!
Identities of `LinearRegression::summary` in `src/linear/linear_regression.rs`.
`m` is the number of samples and `p` is the number of features.
The model uses exact real arithmetic. It does not cover rounding, overflow or the SVD.
It does not include the adjusted R² and the statistics of the intercept.
In Lean, a division by zero and the inverse of a singular matrix give 0.
Rust returns an error for these inputs.
-/

namespace Smartcore.Summary

variable {m p : Nat}

def mean (v : Fin m → ℝ) : ℝ := (∑ i, v i) / m

section Definitions

variable (x : Matrix (Fin m) (Fin p) ℝ) (y : Fin m → ℝ) (β : Fin p → ℝ) (b₀ : ℝ)

/-- The function `residuals`. -/
def residual (i : Fin m) : ℝ := y i - b₀ - ∑ j, β j * x i j

/-- One element of `X_c β`, where `X_c` contains the centered features.
`CenteredDesign::centered_fit_length` returns the length of this vector. -/
def centeredFit (i : Fin m) : ℝ := ∑ j, β j * (x i j - mean fun k => x k j)

def rss : ℝ := ∑ i, residual x y β b₀ i ^ 2

/-- `y.variance() * n_samples`. -/
def tss : ℝ := ∑ i, (y i - mean y) ^ 2

/-- The variable `explained`. -/
def ess : ℝ := ∑ i, centeredFit x β i ^ 2

/-- The residuals are orthogonal to the columns of `[X, 1]`.
Rust checks this condition with `CenteredDesign::projection_length`, up to a tolerance. -/
structure NormalEquations : Prop where
  intercept : ∑ i, residual x y β b₀ i = 0
  feature : ∀ j, ∑ i, x i j * residual x y β b₀ i = 0

/-- The subtraction of natural numbers stops at 0. Rust returns an error if `m ≤ p + 1`. -/
def sigma2 : ℝ := rss x y β b₀ / (m - p - 1 : Nat)

def r2 : ℝ := 1 - rss x y β b₀ / tss y

def fStatistic : ℝ := ess x β / (p * sigma2 x y β b₀)

/-- The matrix `[X, 1]`. The intercept is the last column. -/
def design : Matrix (Fin m) (Fin (p + 1)) ℝ :=
  Matrix.of fun i => Fin.snoc (α := fun _ => ℝ) (x i) 1

/-- The standard error of a feature, from its definition.
`CenteredDesign::inverse_gram_diagonal_sqrt` calculates the second factor from the centered
features. No proof covers this calculation. `gram_inverse_one` gives the value of the diagonal
element for one predictor. -/
def standardError (j : Fin p) : ℝ :=
  √(sigma2 x y β b₀) * √(((design x).transpose * design x)⁻¹ j.castSucc j.castSucc)

def tStatistic (j : Fin p) : ℝ := β j / standardError x y β b₀ j

end Definitions

variable {x : Matrix (Fin m) (Fin p) ℝ} {y : Fin m → ℝ} {β : Fin p → ℝ} {b₀ : ℝ}

theorem deviation (h : NormalEquations x y β b₀) (i : Fin m) :
    y i - mean y = centeredFit x β i + residual x y β b₀ i := by
  have hm : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos i).ne'
  have total : mean y = b₀ + ∑ j, β j * mean fun k => x k j := by
    have swap : ∑ k, ∑ j, β j * x k j = m * ∑ j, β j * mean fun k => x k j := by
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← Finset.mul_sum, mean]
      field_simp
    have intercept := h.intercept
    simp only [residual, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, swap] at intercept
    rw [mean, div_eq_iff hm]
    linear_combination intercept
  simp only [total, centeredFit, residual, mul_sub, Finset.sum_sub_distrib]
  ring

theorem centeredFit_orthogonal (h : NormalEquations x y β b₀) :
    ∑ i, centeredFit x β i * residual x y β b₀ i = 0 := by
  simp only [centeredFit, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun j _ => ?_
  simp only [mul_assoc, sub_mul, ← Finset.mul_sum, Finset.sum_sub_distrib,
    h.feature, h.intercept, mul_zero, sub_zero]

/-- The total sum of squares is the explained plus the residual sum of squares. -/
theorem tss_eq_ess_add_rss (h : NormalEquations x y β b₀) :
    tss y = ess x β + rss x y β b₀ := by
  simp only [tss, deviation h, add_sq, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum,
    centeredFit_orthogonal h, mul_zero, add_zero, ess, rss]

theorem r2_eq_ess_div_tss (h : NormalEquations x y β b₀) (hy : tss y ≠ 0) :
    r2 x y β b₀ = ess x β / tss y := by
  rw [r2, eq_div_iff hy, sub_mul, div_mul_cancel₀ _ hy]
  linear_combination tss_eq_ess_add_rss h

section OnePredictor

variable (x : Matrix (Fin m) (Fin 1) ℝ) (y : Fin m → ℝ) (β : Fin 1 → ℝ) (b₀ : ℝ)

/-- The sum of the squared deviations of the predictor. -/
def sxx : ℝ := ∑ i, (x i 0 - mean fun k => x k 0) ^ 2

theorem ess_one : ess x β = β 0 ^ 2 * sxx x := by
  simp [ess, centeredFit, sxx, mul_pow, Finset.mul_sum]

theorem sxx_eq : sxx x = ∑ i, x i 0 ^ 2 - (∑ i, x i 0) ^ 2 / m := by
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · simp [sxx]
  have hm : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  simp only [sxx, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
    ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mean]
  field_simp
  ring

theorem gram_inverse_one (hm : m ≠ 0) :
    ((design x).transpose * design x)⁻¹ 0 0 = (sxx x)⁻¹ := by
  have hm : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm
  have feature (i : Fin m) : design x i 0 = x i 0 := rfl
  have intercept (i : Fin m) : design x i 1 = 1 := rfl
  have det : ((design x).transpose * design x).det = m * sxx x := by
    refine (Matrix.det_fin_two _).trans ?_
    simp only [Matrix.mul_apply, Matrix.transpose_apply, feature, intercept,
      mul_one, one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      sxx_eq, ← pow_two]
    field_simp
  rw [Matrix.inv_def, det, Matrix.adjugate_fin_two, Ring.inverse_eq_inv']
  simp only [Matrix.smul_apply, Matrix.of_apply, Matrix.cons_val_zero, Matrix.mul_apply,
    Matrix.transpose_apply, intercept, mul_one, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, smul_eq_mul, mul_inv]
  field_simp

/-- With one predictor, the F-statistic is the square of the t-statistic.
The condition `m ≠ 0` is sufficient for the algebra, because a division by zero gives 0 in Lean.
The two statistics are defined only if `m > 2`, `0 < sxx x` and `0 < sigma2 x y β b₀`. -/
theorem fStatistic_eq_tStatistic_sq (hm : m ≠ 0) :
    fStatistic x y β b₀ = tStatistic x y β b₀ 0 ^ 2 := by
  have variance : 0 ≤ sigma2 x y β b₀ :=
    div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)
  have deviations : 0 ≤ (sxx x)⁻¹ := inv_nonneg.mpr (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have inverse := gram_inverse_one x hm
  rw [fStatistic, tStatistic, standardError, div_pow, mul_pow, Real.sq_sqrt variance]
  change _ = _ / (_ * √(((design x).transpose * design x)⁻¹ 0 0) ^ 2)
  rw [inverse, Real.sq_sqrt deviations, ess_one, Nat.cast_one, one_mul, div_mul_eq_div_div,
    div_inv_eq_mul, div_mul_eq_mul_div]

end OnePredictor

end Smartcore.Summary
