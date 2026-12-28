//! Coefficient of Determination (R2)
//!
//! Coefficient of determination, denoted R2 is the proportion of the variance in the dependent variable that can be explained be explanatory (independent) variable(s).
//!
//! \\[R^2(y, \hat{y}) = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y_i})^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} \\]
//!
//! where \\(\hat{y}\\) are predictions, \\(y\\) are true target values, \\(\bar{y}\\) is the mean of the observed data
//!
//! Example:
//!
//! ```
//! use smartcore::metrics::mean_absolute_error::MeanAbsoluteError;
//! use smartcore::metrics::Metrics;
//! let y_pred: Vec<f64> = vec![3., -0.5, 2., 7.];
//! let y_true: Vec<f64> = vec![2.5, 0.0, 2., 8.];
//!
//! let mse: f64 = MeanAbsoluteError::new().get_score( &y_true, &y_pred);
//! ```
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use core::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::linalg::basic::arrays::ArrayView1;
use crate::numbers::basenum::Number;

use crate::metrics::Metrics;

/// Coefficient of Determination (R2)
///
/// R2 is not defined for these inputs. The score is:
/// * If all values of `y_true` are equal (and finite): `1` if `y_pred` is equal to `y_true`, `0` if it is not.
/// * If there are fewer than two samples: `NaN`.
///
/// These are the default values of scikit-learn `r2_score`. A `NaN` in `y_true` or `y_pred`,
/// or an infinite (`inf` / `-inf`) value in `y_true`, always gives `NaN`.
///
/// Intermediate sums and squared differences are accumulated in `f64` so integer targets do not
/// truncate the mean or overflow (`i64`/`u64` values above `2^53` lose precision when converted to
/// `f64`, and `f32` scores can be slightly more accurate).
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
pub struct R2<T> {
    _phantom: PhantomData<T>,
}

impl<T: Number> Metrics<T> for R2<T> {
    /// create a typed object to call R2 functions
    fn new() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
    fn new_with(_parameter: f64) -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
    /// Computes R2 score
    /// * `y_true` - Ground truth (correct) target values.
    /// * `y_pred` - Estimated target values.
    fn get_score(&self, y_true: &dyn ArrayView1<T>, y_pred: &dyn ArrayView1<T>) -> f64 {
        if y_true.shape() != y_pred.shape() {
            panic!(
                "The vector sizes don't match: {} != {}",
                y_true.shape(),
                y_pred.shape()
            );
        }

        let n = y_true.shape();

        // R2 is not defined for fewer than two samples. Like sklearn, return NaN.
        if n < 2 {
            return f64::NAN;
        }

        // Compute the sum and check whether y_true is constant in one pass.
        // Accumulate in f64 so integer targets do not truncate the mean or overflow.
        let first = *y_true.get(0);
        let mut all_equal = true;
        let mut sum = 0.0_f64;

        for i in 0..n {
            let y_i = *y_true.get(i);
            if y_i != first {
                all_equal = false;
            }
            sum += y_i.to_f64().unwrap();
        }

        // The mean of a constant y_true can have a rounding error, for example for
        // [0.1, 0.1, 0.1]. Use the constant as the mean, so that ss_tot is exactly 0.
        let mean = if all_equal {
            first.to_f64().unwrap()
        } else {
            sum / n as f64
        };
        if !mean.is_finite() {
            return f64::NAN;
        }

        let mut ss_tot = 0.0_f64;
        let mut ss_res = 0.0_f64;

        for i in 0..n {
            let y_i = (*y_true.get(i)).to_f64().unwrap();
            let f_i = (*y_pred.get(i)).to_f64().unwrap();
            let diff_tot = y_i - mean;
            ss_tot += diff_tot * diff_tot;
            let diff_res = y_i - f_i;
            ss_res += diff_res * diff_res;
        }

        // R2 is not defined when y_true is constant. Like sklearn, return 1 for a
        // perfect prediction and 0 otherwise. A NaN prediction must not get a score.
        if ss_tot == 0.0 {
            return if ss_res.is_nan() {
                f64::NAN
            } else if ss_res == 0.0 {
                1.0
            } else {
                0.0
            };
        }

        1.0 - ss_res / ss_tot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2() {
        let y_true: Vec<f64> = vec![3., -0.5, 2., 7.];
        let y_pred: Vec<f64> = vec![2.5, 0.0, 2., 8.];

        let score1: f64 = R2::new().get_score(&y_true, &y_pred);
        let score2: f64 = R2::new().get_score(&y_true, &y_true);

        assert!((score1 - 0.948608137).abs() < 1e-8);
        assert!((score2 - 1.0).abs() < 1e-8);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_constant_target() {
        // R2 is not defined when y_true is constant. Like sklearn, the score is
        // 1 for a perfect prediction and 0 otherwise, not NaN or -inf.
        let y_true: Vec<f64> = vec![2., 2., 2.];
        let y_pred: Vec<f64> = vec![1., 2., 3.];

        let perfect: f64 = R2::new().get_score(&y_true, &y_true);
        let imperfect: f64 = R2::new().get_score(&y_true, &y_pred);

        assert_eq!(perfect, 1.0);
        assert_eq!(imperfect, 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_less_than_two_samples() {
        // Not defined either; stays NaN as in sklearn.
        let one: Vec<f64> = vec![2.];
        let empty: Vec<f64> = vec![];

        assert!(R2::new().get_score(&one, &one).is_nan());
        assert!(R2::new().get_score(&one, &vec![3.]).is_nan());
        assert!(R2::new().get_score(&empty, &empty).is_nan());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_constant_target_with_inexact_mean() {
        // The computed mean is not exactly 0.1, but y_true is constant.
        let y_true: Vec<f64> = vec![0.1, 0.1, 0.1];
        let y_pred: Vec<f64> = vec![0., 0.1, 0.2];
        assert_ne!(y_true.mean_by(), 0.1);

        assert_eq!(R2::new().get_score(&y_true, &y_true), 1.0);
        assert_eq!(R2::new().get_score(&y_true, &y_pred), 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_constant_target_f32() {
        let y_true: Vec<f32> = vec![0.1; 10];
        let mut y_pred: Vec<f32> = y_true.clone();
        y_pred[0] = 0.2;
        assert_ne!(y_true.iter().sum::<f32>() / 10.0, 0.1);

        assert_eq!(R2::new().get_score(&y_true, &y_true), 1.0);
        assert_eq!(R2::new().get_score(&y_true, &y_pred), 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_constant_target_i32() {
        let y_true: Vec<i32> = vec![2, 2, 2];
        let y_pred: Vec<i32> = vec![1, 2, 3];

        assert_eq!(R2::new().get_score(&y_true, &y_true), 1.0);
        assert_eq!(R2::new().get_score(&y_true, &y_pred), 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_non_constant_i32() {
        let y_true: Vec<i32> = vec![1, 2, 2];
        let y_pred: Vec<i32> = vec![1, 2, 3];

        assert!((R2::new().get_score(&y_true, &y_pred) - (-0.5)).abs() < 1e-12);
        assert_eq!(R2::new().get_score(&y_true, &y_true), 1.0);

        // Values whose squared differences or sum would overflow i32.
        let large_true: Vec<i32> = vec![0, 100_000, 100_000];
        let large_pred: Vec<i32> = vec![0, 100_000, 0];
        assert!((R2::new().get_score(&large_true, &large_pred) - (-0.5)).abs() < 1e-12);

        let near_max: Vec<i32> = vec![2_000_000_000, 2_000_000_001];
        assert_eq!(R2::new().get_score(&near_max, &near_max), 1.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_nan_prediction() {
        let y_pred: Vec<f64> = vec![1., f64::NAN, 3.];

        assert!(R2::new().get_score(&vec![1., 2., 3.], &y_pred).is_nan());
        assert!(R2::new().get_score(&vec![2., 2., 2.], &y_pred).is_nan());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_nan_target() {
        let y_pred: Vec<f64> = vec![1., 2., 3.];

        assert!(
            R2::new()
                .get_score(&vec![f64::NAN, 2., 3.], &y_pred)
                .is_nan()
        );
        assert!(
            R2::new()
                .get_score(&vec![f64::NAN, 2., 2.], &y_pred)
                .is_nan()
        );
        assert!(
            R2::new()
                .get_score(&vec![1., f64::NAN, 3.], &y_pred)
                .is_nan()
        );
        assert!(
            R2::new()
                .get_score(&vec![f64::NAN, f64::NAN], &vec![1., 2.])
                .is_nan()
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_infinite_target() {
        assert!(
            R2::new()
                .get_score(
                    &vec![f64::INFINITY, f64::INFINITY],
                    &vec![f64::INFINITY, f64::INFINITY],
                )
                .is_nan()
        );
        assert!(
            R2::new()
                .get_score(&vec![f64::INFINITY, f64::INFINITY], &vec![1., 2.])
                .is_nan()
        );
        assert!(
            R2::new()
                .get_score(&vec![f64::NEG_INFINITY, f64::NEG_INFINITY], &vec![1., 2.])
                .is_nan()
        );
        assert!(
            R2::new()
                .get_score(&vec![f64::INFINITY, 1., 2.], &vec![1., 1., 2.])
                .is_nan()
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn r2_non_constant_f32() {
        let f32_true: Vec<f32> = vec![1.0, 2.0, 2.0];
        let f32_pred: Vec<f32> = vec![1.0, 2.0, 3.0];
        assert!((R2::new().get_score(&f32_true, &f32_pred) - (-0.5)).abs() < 1e-6);
    }
}
