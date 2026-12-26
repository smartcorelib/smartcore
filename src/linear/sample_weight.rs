//! # Sample weights for linear models
//!
//! Helpers for the `fit_with_weights` methods of the linear models.
//!
//! A weighted least squares fit minimizes the sum over the rows of w_i * r_i^2, where r_i is the
//! residual of row i. If row i of X and y is multiplied by sqrt(w_i), the weighted problem becomes
//! an ordinary least squares problem. The means and standard deviations that are used to center and
//! scale the data are weighted in the same way. Rows with weight 0 are removed before any value is
//! computed.
//!
//! ## References:
//!
//! * Kutner M.H., Nachtsheim C.J., Neter J., Li W., "Applied Linear Statistical Models", 5th ed., section 11.1, Weighted Least Squares.
use core::cell::Cell;

use crate::api::validate_sample_weights;
use crate::error::Failed;
use crate::linalg::basic::arrays::Array2;
use crate::numbers::basenum::Number;
use crate::numbers::realnum::RealNumber;

/// The error when a value cannot be converted to or from `f64`.
pub(crate) fn conversion_error() -> Failed {
    Failed::fit("A value cannot be converted to or from f64")
}

/// Makes an `nrows x ncols` matrix from values that can be missing.
/// Returns an error if a value is `None`. The values go directly into the matrix,
/// without a temporary copy.
pub(crate) fn checked_from_iterator<T: Number, O: Array2<T>, I: Iterator<Item = Option<T>>>(
    values: I,
    nrows: usize,
    ncols: usize,
) -> Result<O, Failed> {
    let missing = Cell::new(false);
    let out = O::from_iterator(
        values.map(|v| {
            v.unwrap_or_else(|| {
                missing.set(true);
                T::zero()
            })
        }),
        nrows,
        ncols,
        0,
    );
    if missing.get() {
        return Err(conversion_error());
    }
    Ok(out)
}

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
        let rows = (0..n_rows).filter(|&i| weights[i] > 0.0).collect();
        Ok(Self { weights, rows, sum })
    }

    /// Number of rows with a positive weight.
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    /// Sum of the sample weights.
    pub(crate) fn sum(&self) -> f64 {
        self.sum
    }

    /// The indices of the rows with a positive weight.
    pub(crate) fn indices(&self) -> &[usize] {
        &self.rows
    }

    /// Returns the rows of `m` with a positive weight, with row `i` multiplied by `sqrt(w_i)`.
    /// With `center`, the weighted mean of each column is subtracted first.
    /// With `scale`, each column is divided by its weighted standard deviation, even when `center`
    /// is false. A column with standard deviation 0 in `T` is not scaled, and with `center` its
    /// first value is used as its mean.
    /// Also returns the means (0 without `center`) and the standard deviations (1 without `scale`) in `f64`.
    /// The values are computed in `f64` and then converted to `T`.
    ///
    /// The result is a new matrix, so the fit keeps a scaled copy of `X` and `y` in memory
    /// together with the input data.
    pub(crate) fn transform<T: RealNumber, M: Array2<T>, O: Array2<T>>(
        &self,
        m: &M,
        center: bool,
        scale: bool,
    ) -> Result<(O, Vec<f64>, Vec<f64>), Failed> {
        let p = m.shape().1;
        let value = |i: usize, j: usize| m.get((i, j)).to_f64();
        // w_i / sum <= 1, so these sums cannot overflow when the data is finite
        let share = |i: usize| self.weights[i] / self.sum;

        let mut mean = vec![0f64; p];
        let mut std = vec![1f64; p];
        for j in 0..p {
            if center {
                mean[j] = self
                    .rows
                    .iter()
                    .map(|&i| Ok(share(i) * value(i, j).ok_or_else(conversion_error)?))
                    .sum::<Result<f64, Failed>>()?;
            }
            if center || scale {
                // The deviations are taken from the first value of the column, so they are exactly 0
                // for a constant column. The computed mean can differ from that value by a rounding error.
                let first = value(self.rows[0], j).ok_or_else(conversion_error)?;
                let deviation = |i: usize| Ok(value(i, j).ok_or_else(conversion_error)? - first);
                let mean_deviation = self
                    .rows
                    .iter()
                    .map(|&i| Ok(share(i) * deviation(i)?))
                    .sum::<Result<f64, Failed>>()?;
                let variance = self
                    .rows
                    .iter()
                    .map(|&i| Ok(share(i) * (deviation(i)? - mean_deviation).powi(2)))
                    .sum::<Result<f64, Failed>>()?;
                std[j] = variance.sqrt();
                // As in `RidgeRegression::fit`: a column with standard deviation 0 in `T` is only
                // centered, with its first value as the mean, so that it becomes exactly 0
                let std_t = T::from_f64(std[j]).ok_or_else(conversion_error)?;
                if std_t.is_nan() || std_t <= T::zero() {
                    if center {
                        mean[j] = first;
                    }
                    std[j] = 1.0;
                } else if !scale {
                    std[j] = 1.0;
                }
            }
        }

        let (mean_ref, std_ref) = (&mean, &std);
        let out: O = checked_from_iterator(
            self.rows.iter().flat_map(|&i| {
                let s = self.weights[i].sqrt();
                (0..p).map(move |j| {
                    value(i, j).and_then(|v| T::from_f64(s * (v - mean_ref[j]) / std_ref[j]))
                })
            }),
            self.rows.len(),
            p,
        )?;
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

    /// Largest difference between an `f32` prediction for the data from `f32_with_offset` and the `f64` reference.
    /// `f32` values near 1e7 are 1 apart, so rounding the intercept and rounding the prediction add at most 0.5 each.
    /// The tests also check that each coefficient differs by at most 1e-4. A coefficient error goes into the
    /// prediction multiplied by x_ij minus the weighted mean of column j, which is below 4 for this data,
    /// so the 3 columns add less than 1.2e-3. The difference is at most about 1.0, and 1.5 leaves a margin.
    pub(crate) const F32_PREDICTION_TOL: f64 = 1.5;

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
        let (out, mean, std): (DenseMatrix<f64>, Vec<f64>, Vec<f64>) =
            rows.transform(&x, false, true).unwrap();
        assert_eq!(mean, vec![0.0; 2]);
        test_data::assert_close(
            std.iter().copied(),
            &[1.1875f64.sqrt(), 1.6875f64.sqrt()],
            1e-12,
        );
        test_data::assert_close(
            out.iterator(0).copied(),
            &[
                1.0 / std[0],
                10.0 / std[1],
                2f64.sqrt() * 2.0 / std[0],
                2f64.sqrt() * 10.0 / std[1],
                4.0 / std[0],
                13.0 / std[1],
            ],
            1e-12,
        );

        // columns that are constant on the rows with a positive weight are only centered
        let rows = WeightedRows::new(&[1.0, 0.0, 0.0, 0.0], 4).unwrap();
        let (out, mean, std): (DenseMatrix<f64>, Vec<f64>, Vec<f64>) =
            rows.transform(&x, true, true).unwrap();
        assert_eq!(out.shape(), (1, 2));
        assert!(out.iterator(0).all(|&v| v == 0.0));
        assert_eq!((mean, std), (vec![1.0, 10.0], vec![1.0, 1.0]));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn constant_column_has_zero_std() {
        // The weighted mean of three 7.0 values is not exactly 7.0 in f64, so a variance around the
        // computed mean is not exactly 0. Column 1 must be constant, as in `RidgeRegression::fit`:
        // the mean is 7.0, the standard deviation is 1 and the column becomes exactly 0.
        let x = DenseMatrix::from_2d_array(&[&[1.0, 7.0], &[2.0, 7.0], &[4.0, 7.0]]).unwrap();
        for weights in [[1.0, 1.0, 1.0], [0.3, 2.0, 1.7]] {
            let rows = WeightedRows::new(&weights, 3).unwrap();
            let (out, mean, std): (DenseMatrix<f64>, Vec<f64>, Vec<f64>) =
                rows.transform(&x, true, true).unwrap();
            assert_eq!((mean[1], std[1]), (7.0, 1.0), "weights {weights:?}");
            assert!(std[0] > 0.0);
            assert!(
                (0..3).all(|i| *out.get((i, 1)) == 0.0),
                "weights {weights:?}"
            );
        }
    }

    /// A zero-weight row with the largest value of `T` has no effect. The columns have a
    /// standard deviation below 1, so scaling the outlier overflows if the row is used.
    /// The first `p` columns of the data are used.
    fn check_zero_weight_outlier<T: Number + RealNumber>(p: usize) {
        let t = |v: f64| T::from_f64(v).unwrap();
        let x = [[0.1, 0.3], [0.2, 0.1], [0.3, 0.4], [0.4, 0.2], [0.5, 0.5]];
        let y: Vec<T> = [2.1, 3.9, 6.2, 7.8, 10.1].map(t).to_vec();
        let max = <T as num_traits::Float>::max_value();
        // the outlier is row 2 of the full data
        let rows: Vec<Vec<T>> = x
            .iter()
            .map(|r| r[..p].iter().map(|&v| t(v)).collect())
            .collect();
        let full_rows = [&rows[..2], &[vec![max; p]], &rows[2..]].concat();
        let full = DenseMatrix::from_iterator(full_rows.into_iter().flatten(), 6, p, 0);
        let y_full = [&y[..2], &[max], &y[2..]].concat();
        let dropped = DenseMatrix::from_iterator(rows.into_iter().flatten(), 5, p, 0);
        let weights = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let close = |a: &DenseMatrix<T>, b: &DenseMatrix<T>| {
            assert_eq!(a.shape(), (p, 1));
            assert_eq!(b.shape(), (p, 1));
            a.iterator(0)
                .zip(b.iterator(0))
                .all(|(a, b)| (*a - *b).abs() < t(1e-3))
        };

        let weighted =
            LinearRegression::fit_with_weights(&full, &y_full, &weights, Default::default())
                .unwrap();
        let lr = LinearRegression::fit(&dropped, &y, Default::default()).unwrap();
        assert!(close(weighted.coefficients(), lr.coefficients()), "p = {p}");
        assert!((*weighted.intercept() - *lr.intercept()).abs() < t(1e-3));

        for normalize in [true, false] {
            let parameters = RidgeRegressionParameters::default().with_normalize(normalize);
            let weighted =
                RidgeRegression::fit_with_weights(&full, &y_full, &weights, parameters.clone())
                    .unwrap();
            let ridge = RidgeRegression::fit(&dropped, &y, parameters).unwrap();
            assert!(
                close(weighted.coefficients(), ridge.coefficients()),
                "p = {p}"
            );
            assert!((*weighted.intercept() - *ridge.intercept()).abs() < t(1e-3));
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn zero_weight_outlier_has_no_effect() {
        for p in [1, 2] {
            check_zero_weight_outlier::<f32>(p);
            check_zero_weight_outlier::<f64>(p);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn non_finite_values_in_zero_weight_rows_are_ignored() {
        // row 4 has weight 0 and is removed: any value in it gives the same result as without the row
        let mut weights = test_data::WEIGHTS;
        weights[4] = 0.0;
        let keep: Vec<usize> = (0..8).filter(|&i| i != 4).collect();
        let x_kept =
            DenseMatrix::from_iterator(keep.iter().flat_map(|&i| test_data::X[i]), 7, 3, 0);
        let y_kept: Vec<f64> = keep.iter().map(|&i| test_data::Y[i]).collect();
        let w_kept: Vec<f64> = keep.iter().map(|&i| weights[i]).collect();
        let lr_kept =
            LinearRegression::fit_with_weights(&x_kept, &y_kept, &w_kept, Default::default())
                .unwrap();
        let ridge_kept =
            RidgeRegression::fit_with_weights(&x_kept, &y_kept, &w_kept, Default::default())
                .unwrap();
        let coefficients = |m: &DenseMatrix<f64>| m.iterator(0).copied().collect::<Vec<f64>>();

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut rows = test_data::X;
            rows[4][1] = bad;
            let x = DenseMatrix::from_iterator(rows.iter().flatten().copied(), 8, 3, 0);
            let mut y = test_data::Y.to_vec();
            for (x, y) in [
                (&x, &y.clone()),
                (&test_data::x(), &{
                    y[4] = bad;
                    y.clone()
                }),
            ] {
                let lr =
                    LinearRegression::fit_with_weights(x, y, &weights, Default::default()).unwrap();
                test_data::assert_close(
                    lr.coefficients().iterator(0).copied(),
                    &coefficients(lr_kept.coefficients()),
                    0.0,
                );
                assert_eq!(lr.intercept(), lr_kept.intercept());
                let ridge =
                    RidgeRegression::fit_with_weights(x, y, &weights, Default::default()).unwrap();
                test_data::assert_close(
                    ridge.coefficients().iterator(0).copied(),
                    &coefficients(ridge_kept.coefficients()),
                    0.0,
                );
                assert_eq!(ridge.intercept(), ridge_kept.intercept());
            }

            // in a row with a positive weight, Ridge returns the error of `fit`. LinearRegression
            // returns its error for data that is not finite after weighting (`fit` has no check).
            let lr = LinearRegression::fit_with_weights(
                &x,
                &test_data::Y.to_vec(),
                &test_data::WEIGHTS,
                Default::default(),
            );
            assert_eq!(
                lr.err(),
                Some(Failed::fit("The weighted data is not finite"))
            );
            let ridge = RidgeRegression::fit_with_weights(
                &x,
                &test_data::Y.to_vec(),
                &test_data::WEIGHTS,
                Default::default(),
            );
            assert_eq!(
                ridge.err(),
                Some(Failed::fit("X and y should only contain finite values"))
            );
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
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

        // y has a different number of rows than x
        let lr =
            LinearRegression::fit_with_weights(&x, &y[..7].to_vec(), &[1.0; 8], Default::default());
        assert_eq!(
            lr.err(),
            Some(Failed::fit(
                "Number of rows of X doesn't match number of rows of Y"
            ))
        );
        let ridge =
            RidgeRegression::fit_with_weights(&x, &y[..7].to_vec(), &[1.0; 8], Default::default());
        assert_eq!(
            ridge.err(),
            Some(Failed::fit("Number of rows in X should = len(y)"))
        );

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
        // Ridge allows this with alpha > 0, as `fit` does
        assert!(RidgeRegression::fit_with_weights(&x, &y, &weights, Default::default()).is_ok());
        let alpha_zero = RidgeRegressionParameters::default().with_alpha(0.0);
        let ridge = RidgeRegression::fit_with_weights(&x, &y, &weights, alpha_zero);
        assert_eq!(
            ridge.err(),
            Some(Failed::fit(
                "The system is underdetermined: n_samples = 3, n_features = 3. \
                 Need n_samples >= n_features + 1 when alpha = 0."
            ))
        );
    }
}
