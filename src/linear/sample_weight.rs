//! # Sample weights for linear models
//!
//! Helpers for the `fit_with_weights` methods of the linear models.
//!
//! A weighted least squares fit minimizes \\(\sum_{i=1}^n w_i r_i^2\\), where \\(r_i\\) is the residual of row \\(i\\).
//! If row \\(i\\) of \\(X\\) and \\(y\\) is multiplied by \\(\sqrt{w_i}\\), the weighted problem becomes an ordinary least squares problem.
//! The means and standard deviations that are used to center and scale the data are weighted in the same way.
//! Rows with weight 0 are removed before any value is computed.
//!
//! ## References:
//!
//! * ["Applied Linear Statistical Models", Kutner M.H., Nachtsheim C.J., Neter J., Li W., 5th ed., 11.1 Weighted Least Squares](https://www.mheducation.com/)
//!
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use crate::error::Failed;
use crate::linalg::basic::arrays::Array2;
use crate::numbers::realnum::RealNumber;
use crate::tree::base_tree::validate_sample_weights;

/// The rows with a positive weight.
pub(crate) struct WeightedRows<'a> {
    weights: &'a [f64],
    rows: Vec<usize>,
    sum: f64,
}

impl<'a> WeightedRows<'a> {
    /// Checks the weights and keeps the rows with a positive weight.
    pub(crate) fn new(weights: &'a [f64], n_rows: usize) -> Result<Self, Failed> {
        validate_sample_weights(weights, n_rows)?;
        let sum: f64 = weights.iter().sum();
        if !sum.is_finite() {
            return Err(Failed::fit("Sum of sample weights must be finite"));
        }
        let rows = (0..n_rows).filter(|&i| weights[i] > 0.0).collect();
        Ok(Self { weights, rows, sum })
    }

    /// Number of rows with a positive weight.
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns the rows of `m` with a positive weight, with row `i` multiplied by \\(\sqrt{w_i}\\).
    /// With `center`, the weighted mean of each column is subtracted first.
    /// With `scale`, each column is also divided by its weighted standard deviation.
    /// Also returns the means (0 without `center`) and the standard deviations (1 without `scale`) in `f64`.
    /// The values are computed in `f64` and then converted to `T`.
    pub(crate) fn transform<T: RealNumber, M: Array2<T>, O: Array2<T>>(
        &self,
        m: &M,
        center: bool,
        scale: bool,
    ) -> Result<(O, Vec<f64>, Vec<f64>), Failed> {
        let p = m.shape().1;
        let value = |i: usize, j: usize| m.get((i, j)).to_f64().unwrap();
        // w_i / sum <= 1, so these sums cannot overflow when the data is finite
        let share = |i: usize| self.weights[i] / self.sum;

        let mut mean = vec![0f64; p];
        let mut std = vec![1f64; p];
        for j in 0..p {
            if center {
                mean[j] = self.rows.iter().map(|&i| share(i) * value(i, j)).sum();
            }
            if scale {
                let variance: f64 = self
                    .rows
                    .iter()
                    .map(|&i| share(i) * (value(i, j) - mean[j]).powi(2))
                    .sum();
                std[j] = variance.sqrt();
                if std[j] < T::epsilon().to_f64().unwrap() {
                    return Err(Failed::fit(&format!("Cannot rescale constant column {j}")));
                }
            }
        }

        let (mean_ref, std_ref) = (&mean, &std);
        let out = O::from_iterator(
            self.rows.iter().flat_map(|&i| {
                let s = self.weights[i].sqrt();
                (0..p).map(move |j| {
                    T::from_f64(s * (value(i, j) - mean_ref[j]) / std_ref[j]).unwrap()
                })
            }),
            self.rows.len(),
            p,
            0,
        );
        // a very large weight can overflow T, for example f32
        if !out.iterator(0).all(|v| v.is_finite()) {
            return Err(Failed::fit("The weighted data is not finite"));
        }

        Ok((out, mean, std))
    }
}

/// Data shared by the sample weight tests of the linear models.
#[cfg(test)]
pub(crate) mod test_data {
    use crate::linalg::basic::arrays::Array2;
    use crate::linalg::basic::matrix::DenseMatrix;

    /// 8 x 3 design. The reference values in the tests were computed with scikit-learn 1.9.1 on this data.
    pub(crate) const X: [[f64; 3]; 8] = [
        [1.0, 2.0, 0.5],
        [2.0, 0.5, 1.5],
        [3.0, 3.5, -0.5],
        [4.0, 1.0, 2.0],
        [5.0, 4.5, 0.0],
        [6.0, 2.5, 1.0],
        [7.0, 5.0, -1.0],
        [8.0, 3.0, 2.5],
    ];
    pub(crate) const Y: [f64; 8] = [0.81, 5.68, 0.57, 8.05, 1.23, 7.68, 3.65, 10.72];
    pub(crate) const WEIGHTS: [f64; 8] = [0.5, 2.0, 1.0, 3.0, 0.25, 1.5, 2.5, 1.0];

    pub(crate) fn x() -> DenseMatrix<f64> {
        DenseMatrix::from_iterator(X.iter().flatten().copied(), 8, 3, 0)
    }

    /// The data with row `i` repeated `counts[i]` times (0 removes the row).
    pub(crate) fn repeat_rows(counts: &[usize]) -> (DenseMatrix<f64>, Vec<f64>) {
        let rows: Vec<usize> = (0..8).flat_map(|i| vec![i; counts[i]]).collect();
        let x = DenseMatrix::from_iterator(rows.iter().flat_map(|&i| X[i]), rows.len(), 3, 0);
        (x, rows.iter().map(|&i| Y[i]).collect())
    }

    /// Integer weights used with `repeat_rows`, and the same with a zero weight for row 4.
    pub(crate) const COUNTS: [usize; 8] = [1, 2, 1, 3, 1, 2, 1, 1];
    pub(crate) const COUNTS_ZERO: [usize; 8] = [1, 1, 1, 1, 0, 1, 1, 1];

    pub(crate) fn as_weights(counts: &[usize]) -> Vec<f64> {
        counts.iter().map(|&c| c as f64).collect()
    }

    /// The data in `f32` with 1e7 added to `y`, and the same `y` in `f64` without the offset.
    /// At 1e7, `f32` rounds `y` to integers, so the reference is `y` after this rounding.
    pub(crate) fn f32_with_offset() -> (DenseMatrix<f32>, Vec<f32>, Vec<f64>) {
        let x = DenseMatrix::from_iterator(X.iter().flatten().map(|&v| v as f32), 8, 3, 0);
        let y: Vec<f32> = Y.iter().map(|&v| (v + 1e7) as f32).collect();
        let y_ref = y.iter().map(|&v| v as f64 - 1e7).collect();
        (x, y, y_ref)
    }

    /// Asserts that `actual` and `expected` differ by at most `tol` at each position.
    pub(crate) fn assert_close<I: Iterator<Item = f64>>(actual: I, expected: &[f64], tol: f64) {
        let actual: Vec<f64> = actual.collect();
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!(
                (a - e).abs() <= tol,
                "actual {actual:?}, expected {expected:?}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::linear::linear_regression::LinearRegression;
    use crate::linear::ridge_regression::{RidgeRegression, RidgeRegressionParameters};
    use crate::numbers::basenum::Number;

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn transform_uses_weighted_statistics() {
        let x =
            DenseMatrix::from_2d_array(&[&[1.0, 10.0], &[2.0, 10.0], &[9.0, 9.0], &[4.0, 13.0]])
                .unwrap();
        // the same statistics as the rows [1, 10], [2, 10], [2, 10], [4, 13]
        let rows = WeightedRows::new(&[1.0, 2.0, 0.0, 1.0], 4).unwrap();
        assert_eq!(rows.len(), 3);
        let (out, mean, std): (DenseMatrix<f64>, Vec<f64>, Vec<f64>) =
            rows.transform(&x, true, true).unwrap();
        assert_eq!(out.shape(), (3, 2));
        test_data::assert_close(mean.into_iter(), &[2.25, 10.75], 1e-12);
        test_data::assert_close(
            std.iter().copied(),
            &[1.1875f64.sqrt(), 1.6875f64.sqrt()],
            1e-12,
        );
        let expected_first = (1.0 - 2.25) / 1.1875f64.sqrt();
        assert!((out.get((0, 0)) - expected_first).abs() < 1e-12);
        let expected_second = 2f64.sqrt() * (2.0 - 2.25) / 1.1875f64.sqrt();
        assert!((out.get((1, 0)) - expected_second).abs() < 1e-12);

        // without centering and scaling, the rows are only multiplied by sqrt(w)
        let (out, _, _): (DenseMatrix<f64>, Vec<f64>, Vec<f64>) =
            rows.transform(&x, false, false).unwrap();
        test_data::assert_close(
            out.iterator(0).copied(),
            &[1.0, 10.0, 2f64.sqrt() * 2.0, 2f64.sqrt() * 10.0, 4.0, 13.0],
            1e-12,
        );

        // a column that is constant on the rows with a positive weight
        let rows = WeightedRows::new(&[1.0, 0.0, 0.0, 0.0], 4).unwrap();
        let result: Result<(DenseMatrix<f64>, Vec<f64>, Vec<f64>), _> =
            rows.transform(&x, true, true);
        assert_eq!(
            result.err(),
            Some(Failed::fit("Cannot rescale constant column 0"))
        );
    }

    /// A zero-weight row with the largest value of `T` has no effect. The column has a
    /// standard deviation below 1, so scaling the outlier overflows if the row is used.
    fn check_zero_weight_outlier<T: Number + RealNumber>() {
        let t = |v: f64| T::from_f64(v).unwrap();
        let x: Vec<T> = [0.1, 0.2, 0.3, 0.4, 0.5].map(t).to_vec();
        let y: Vec<T> = [2.1, 3.9, 6.2, 7.8, 10.1].map(t).to_vec();
        let full = DenseMatrix::from_iterator(
            x.iter()
                .copied()
                .chain([<T as num_traits::Float>::max_value()]),
            6,
            1,
            0,
        );
        let mut y_full = y.clone();
        y_full.push(<T as num_traits::Float>::max_value());
        let dropped = DenseMatrix::from_iterator(x.into_iter(), 5, 1, 0);
        let weights = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
        let close = |a: &T, b: &T| (*a - *b).abs() < t(1e-3);

        let weighted =
            LinearRegression::fit_with_weights(&full, &y_full, &weights, Default::default())
                .unwrap();
        let lr = LinearRegression::fit(&dropped, &y, Default::default()).unwrap();
        assert!(close(
            weighted.coefficients().get((0, 0)),
            lr.coefficients().get((0, 0))
        ));
        assert!(close(weighted.intercept(), lr.intercept()));

        for normalize in [true, false] {
            let parameters = RidgeRegressionParameters::default().with_normalize(normalize);
            let weighted =
                RidgeRegression::fit_with_weights(&full, &y_full, &weights, parameters.clone())
                    .unwrap();
            let ridge = RidgeRegression::fit(&dropped, &y, parameters).unwrap();
            assert!(close(
                weighted.coefficients().get((0, 0)),
                ridge.coefficients().get((0, 0))
            ));
            assert!(close(weighted.intercept(), ridge.intercept()));
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn zero_weight_outlier_has_no_effect() {
        check_zero_weight_outlier::<f32>();
        check_zero_weight_outlier::<f64>();
    }

    #[test]
    fn both_models_validate_weights() {
        let (x, y) = (test_data::x(), test_data::Y.to_vec());
        let wrong_length = "Number of sample weights must equal number of rows in x";
        let not_finite_or_negative = "Sample weights must be finite and non-negative";
        let mut cases = vec![
            (vec![], wrong_length),
            (vec![1.0; 7], wrong_length),
            (vec![1.0; 9], wrong_length),
            (vec![0.0; 8], "Sum of sample weights must be positive"),
            (vec![1e308; 8], "Sum of sample weights must be finite"),
        ];
        for bad in [-0.5, f64::NAN, f64::INFINITY] {
            let mut weights = vec![1.0; 8];
            weights[2] = bad;
            cases.push((weights, not_finite_or_negative));
        }
        for (weights, msg) in cases {
            let expected = Some(Failed::fit(msg));
            let lr = LinearRegression::fit_with_weights(&x, &y, &weights, Default::default());
            assert_eq!(lr.err(), expected, "weights: {weights:?}");
            let ridge = RidgeRegression::fit_with_weights(&x, &y, &weights, Default::default());
            assert_eq!(ridge.err(), expected, "weights: {weights:?}");
        }

        // sqrt(1e100) = 1e50 does not fit in f32
        let (x32, y32, _) = test_data::f32_with_offset();
        let weights = [1e100; 8];
        let expected = Some(Failed::fit("The weighted data is not finite"));
        let lr = LinearRegression::fit_with_weights(&x32, &y32, &weights, Default::default());
        assert_eq!(lr.err(), expected);
        let ridge = RidgeRegression::fit_with_weights(&x32, &y32, &weights, Default::default());
        assert_eq!(ridge.err(), expected);

        // 3 rows with a positive weight are too few for 3 features
        let weights = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lr = LinearRegression::fit_with_weights(&x, &y, &weights, Default::default());
        assert_eq!(
            lr.err(),
            Some(Failed::fit(
                "The system is underdetermined: n_samples with a positive weight = 3, \
                 n_features = 3. Need n_samples >= n_features + 1."
            ))
        );
        let ridge = RidgeRegression::fit_with_weights(&x, &y, &weights, Default::default());
        assert_eq!(
            ridge.err(),
            Some(Failed::fit(
                "Number of rows with a positive weight should be > number of columns in X"
            ))
        );
    }
}
