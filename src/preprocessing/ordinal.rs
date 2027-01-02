//! # Ordinal Encoding For [RealNumber](../../math/num/trait.RealNumber.html) Matricies
//! Transform a data [Matrix](../../linalg/trait.BaseMatrix.html) by replacing every categorical variable
//! with its ordinal index (the position of the value among the sorted unique values of its column).
//!
//! ### Limitations
//! Categorical values must be whole numbers in `0..=65535`, because the crate's
//! `Categorizable` trait stores categories as `u16`. `fit` and `transform`
//! reject fractions, negative values, `NaN`, infinities and values above
//! `u16::MAX` instead of rounding or saturating them. This restriction is
//! tracked in [#59](https://github.com/smartcorelib/smartcore/issues/59).
//!
//! ### Usage Example
//! ```
//! use smartcore::linalg::basic::arrays::Array;
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::preprocessing::ordinal::{OrdinalEncoder, OrdinalEncoderParams};
//!
//! let data = DenseMatrix::from_2d_array(&[
//!     &[1.5, 2.0, 7.0],
//!     &[1.5, 1.0, 8.0],
//!     &[1.5, 2.0, 9.0],
//! ]).unwrap();
//! let encoder = OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[1, 2])).unwrap();
//! let encoded = encoder.transform(&data).unwrap();
//! // Column 1 holds 1.0 and 2.0, so 1.0 -> 0 and 2.0 -> 1; column 2 is already ordered.
//! assert_eq!(*encoded.get((0, 1)), 1.0);
//! assert_eq!(*encoded.get((1, 1)), 0.0);
//! ```
use std::iter::repeat_n;

use crate::error::Failed;
use crate::linalg::basic::arrays::Array2;

use crate::preprocessing::traits::{CategoricalFloat, Categorizable};

/// Check that a value is a whole number in `0..=u16::MAX`, so that the cast to
/// `CategoricalFloat` (`u16`) preserves it exactly.
fn is_representable<T: Categorizable>(value: T) -> bool {
    let Some(raw) = value.to_f64() else {
        return false;
    };
    raw.is_finite() && raw >= 0.0 && raw <= f64::from(u16::MAX) && raw.fract() == 0.0
}

/// Reject values that would collide or change once cast to `CategoricalFloat`
/// (`u16`): fractions truncate, negatives and large values saturate, and NaN
/// becomes zero.
fn check_representable<T: Categorizable>(values: &[T], column: usize) -> Result<(), String> {
    if values.iter().copied().all(is_representable) {
        return Ok(());
    }
    Err(format!(
        "Column {column} contains values that cannot be represented as u16 categories (whole numbers in 0..=65535 only)"
    ))
}

/// OrdinalEncoder Parameters
///
/// Construct parameters with [`OrdinalEncoderParams::from_cat_idx`], then
/// adjust them with the `with_*` setters.
///
/// Categorical values must be whole numbers in `0..=65535`: categories are
/// stored as `u16` (`CategoricalFloat`), the current restriction of the
/// `Categorizable` trait tracked in
/// [#59](https://github.com/smartcorelib/smartcore/issues/59). `fit` and
/// `transform` reject other real values.
#[derive(Debug, Clone)]
#[must_use]
#[non_exhaustive]
pub struct OrdinalEncoderParams {
    /// Column numbers that contain a categorical variable
    pub col_idx_categorical: Option<Vec<usize>>,
}

impl OrdinalEncoderParams {
    /// Generate parameters from categorical variable column numbers.
    ///
    /// This is the constructor path for `OrdinalEncoderParams`.
    pub fn from_cat_idx(categorical_params: &[usize]) -> Self {
        Self {
            col_idx_categorical: Some(categorical_params.to_vec()),
        }
    }

    /// Set the column numbers that contain a categorical variable.
    ///
    /// Columns are sorted and duplicate indices are ignored during `fit`.
    pub fn with_col_idx_categorical(mut self, categorical_params: &[usize]) -> Self {
        self.col_idx_categorical = Some(categorical_params.to_vec());
        self
    }
}

/// Encode categorical variables of a data matrix as their ordinal index.
///
/// Each selected column keeps its position, and every value is replaced by
/// the index of that value among the column's sorted unique values - the same
/// mapping scikit-learn's `OrdinalEncoder` produces through `categories_`.
#[derive(Debug, Clone)]
pub struct OrdinalEncoder {
    /// Sorted unique categories of every encoded column, in `col_idx_categorical` order.
    categories: Vec<Vec<CategoricalFloat>>,
    col_idx_categorical: Vec<usize>,
}

impl OrdinalEncoder {
    /// Create an encoder with the categories inferred from `data`.
    pub fn fit<T, M>(data: &M, params: OrdinalEncoderParams) -> Result<OrdinalEncoder, Failed>
    where
        T: Categorizable,
        M: Array2<T>,
    {
        let Some(mut idxs) = params.col_idx_categorical else {
            return Err(Failed::fit(
                "Must pass categorical series ids, inference is not implemented",
            ));
        };
        // keep categories in the same order as the data columns
        idxs.sort_unstable();
        idxs.dedup();

        let (nrows, ncols) = data.shape();
        if let Some(&last) = idxs.last() {
            if last >= ncols {
                return Err(Failed::fit("Categorical column index out of bounds"));
            }
        }

        let mut col_buf: Vec<T> = repeat_n(T::zero(), nrows).collect();
        let mut categories: Vec<Vec<CategoricalFloat>> = Vec::with_capacity(idxs.len());

        for &idx in &idxs {
            data.copy_col_as_vec(idx, &mut col_buf);
            check_representable(&col_buf, idx).map_err(|msg| Failed::fit(&msg))?;
            let mut column: Vec<CategoricalFloat> =
                col_buf.iter().map(|v| v.to_category()).collect();
            column.sort_unstable();
            column.dedup();
            categories.push(column);
        }

        Ok(Self {
            categories,
            col_idx_categorical: idxs,
        })
    }

    /// Replace every categorical value with its ordinal index, returning a new matrix.
    pub fn transform<T, M>(&self, x: &M) -> Result<M, Failed>
    where
        T: Categorizable,
        M: Array2<T>,
    {
        let (nrows, ncols) = x.shape();
        if let Some(&last) = self.col_idx_categorical.last() {
            if last >= ncols {
                return Err(Failed::transform("Categorical column index out of bounds"));
            }
        }

        let mut res = M::zeros(nrows, ncols);
        // copy the untouched columns
        for col in 0..ncols {
            if self.col_idx_categorical.contains(&col) {
                continue;
            }
            for row in 0..nrows {
                res.set((row, col), *x.get((row, col)));
            }
        }

        for (mapper_idx, &col) in self.col_idx_categorical.iter().enumerate() {
            let categories = &self.categories[mapper_idx];
            for row in 0..nrows {
                let raw = *x.get((row, col));
                check_representable(&[raw], col).map_err(|msg| Failed::transform(&msg))?;
                let value = raw.to_category();
                let Ok(code) = categories.binary_search(&value) else {
                    let msg = format!(
                        "At least one value in column {col} does not conform to the category definition"
                    );
                    return Err(Failed::transform(&msg[..]));
                };
                let encoded = T::from_usize(code)
                    .ok_or_else(|| Failed::transform("Ordinal code does not fit the data type"))?;
                res.set((row, col), encoded);
            }
        }

        Ok(res)
    }

    /// Sorted unique categories of every encoded column, in column order.
    #[must_use]
    pub fn categories(&self) -> &[Vec<CategoricalFloat>] {
        &self.categories
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;

    #[test]
    fn encodes_each_column_by_its_sorted_categories() {
        let data =
            DenseMatrix::from_2d_array(&[&[1.5, 2.0, 30.0], &[2.5, 1.0, 10.0], &[3.5, 2.0, 20.0]])
                .unwrap();

        let encoder =
            OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[1, 2])).unwrap();
        let encoded = encoder.transform(&data).unwrap();

        // untouched column
        assert_eq!(*encoded.get((0, 0)), 1.5);
        // column 1: 1.0 < 2.0
        assert_eq!(*encoded.get((0, 1)), 1.0);
        assert_eq!(*encoded.get((1, 1)), 0.0);
        // column 2: 10 < 20 < 30
        assert_eq!(*encoded.get((0, 2)), 2.0);
        assert_eq!(*encoded.get((1, 2)), 0.0);
        assert_eq!(*encoded.get((2, 2)), 1.0);
        assert_eq!(encoder.categories()[0], vec![1_u16, 2]);
    }

    #[test]
    fn rejects_a_value_outside_the_fitted_categories() {
        let data = DenseMatrix::from_2d_array(&[&[1.0, 5.0], &[2.0, 6.0]]).unwrap();
        let encoder = OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[1])).unwrap();

        let unseen = DenseMatrix::from_2d_array(&[&[1.0, 7.0]]).unwrap();
        assert!(encoder.transform(&unseen).is_err());
    }

    #[test]
    fn rejects_values_that_would_collide_after_a_u16_cast() {
        // 1.2 and 1.4 both cast to 1: fitting must not silently merge them.
        let data = DenseMatrix::from_2d_array(&[&[1.2], &[1.4]]).unwrap();
        assert!(OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[0])).is_err());
    }

    #[test]
    fn rejects_negative_nan_and_oversized_values() {
        for value in [-1.0, f64::NAN, 70_000.0, f64::INFINITY] {
            let data = DenseMatrix::from_2d_array(&[&[value]]).unwrap();
            assert!(
                OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[0])).is_err(),
                "{value} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_values_close_to_a_category_at_fit_and_transform() {
        // The Categorizable tolerance accepted these and mapped them to 1 and 0.
        for value in [1.0005, -0.0005] {
            let data = DenseMatrix::from_2d_array(&[&[value]]).unwrap();
            assert!(
                OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[0])).is_err(),
                "{value} must be rejected at fit"
            );
        }

        let data = DenseMatrix::from_2d_array(&[&[0.0], &[1.0]]).unwrap();
        let encoder = OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[0])).unwrap();
        for value in [1.0005, -0.0005] {
            let input = DenseMatrix::from_2d_array(&[&[value]]).unwrap();
            assert!(
                encoder.transform(&input).is_err(),
                "{value} must be rejected at transform"
            );
        }
    }

    #[test]
    fn accepts_both_valid_endpoints_at_fit_and_transform() {
        let data = DenseMatrix::from_2d_array(&[&[0.0], &[65535.0]]).unwrap();
        let encoder = OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[0])).unwrap();
        assert_eq!(encoder.categories()[0], vec![0_u16, 65535]);
        let encoded = encoder.transform(&data).unwrap();
        assert_eq!(*encoded.get((0, 0)), 0.0);
        assert_eq!(*encoded.get((1, 0)), 1.0);

        let endpoints = DenseMatrix::from_2d_array(&[&[65535.0], &[0.0]]).unwrap();
        let encoded = encoder.transform(&endpoints).unwrap();
        assert_eq!(*encoded.get((0, 0)), 1.0);
        assert_eq!(*encoded.get((1, 0)), 0.0);
    }

    #[test]
    fn with_col_idx_categorical_sets_the_categorical_columns() {
        let data = DenseMatrix::from_2d_array(&[&[1.0, 5.0], &[2.0, 6.0]]).unwrap();
        let params = OrdinalEncoderParams::from_cat_idx(&[0]).with_col_idx_categorical(&[1]);
        let encoder = OrdinalEncoder::fit(&data, params).unwrap();
        let encoded = encoder.transform(&data).unwrap();
        assert_eq!(*encoded.get((0, 0)), 1.0);
        assert_eq!(*encoded.get((1, 0)), 2.0);
        assert_eq!(*encoded.get((0, 1)), 0.0);
        assert_eq!(*encoded.get((1, 1)), 1.0);
    }

    #[test]
    fn rejects_unrepresentable_values_at_transform() {
        let data = DenseMatrix::from_2d_array(&[&[1.0], &[2.0]]).unwrap();
        let encoder = OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[0])).unwrap();
        let unseen = DenseMatrix::from_2d_array(&[&[1.5]]).unwrap();
        assert!(encoder.transform(&unseen).is_err());
    }

    #[test]
    fn rejects_a_column_index_out_of_bounds() {
        let data = DenseMatrix::from_2d_array(&[&[1.0, 2.0]]).unwrap();
        assert!(OrdinalEncoder::fit(&data, OrdinalEncoderParams::from_cat_idx(&[5])).is_err());
    }
}
