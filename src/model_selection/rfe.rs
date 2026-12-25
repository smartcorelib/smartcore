//! # Recursive Feature Elimination
//!
//! Recursive Feature Elimination (RFE) repeatedly fits an estimator, ranks its
//! input features and drops the weakest ones until the requested number remains.
//! It is the behaviour of scikit-learn's `RFE`.
//!
//! ```
//! use smartcore::api::SupervisedEstimator;
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::linear_regression::{LinearRegression, LinearRegressionParameters};
//! use smartcore::model_selection::rfe::{RFE, RFEParameters};
//!
//! let x = DenseMatrix::from_2d_array(&[
//!     &[1.0, 0.0, 0.0, 0.0],
//!     &[0.0, 1.0, 0.0, 0.0],
//!     &[0.0, 0.0, 1.0, 0.0],
//!     &[0.0, 0.0, 0.0, 1.0],
//!     &[-1.0, 0.0, 0.0, 0.0],
//!     &[0.0, -1.0, 0.0, 0.0],
//!     &[0.0, 0.0, -1.0, 0.0],
//!     &[0.0, 0.0, 0.0, -1.0],
//! ]).unwrap();
//! let y: Vec<f64> = vec![3.0, 0.0, 2.0, 0.0, -3.0, 0.0, -2.0, 0.0];
//!
//! let rfe = RFE::fit(
//!     &x,
//!     &y,
//!     LinearRegression::new(),
//!     LinearRegressionParameters::default(),
//!     RFEParameters::default().with_n_features_to_select(Some(2)),
//! ).unwrap();
//!
//! assert_eq!(rfe.support(), &[true, false, true, false]);
//! let y_hat = rfe.predict(&x).unwrap();
//! assert!(y_hat.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-8));
//! ```
//!
//! ## References:
//!
//! * ["Gene selection for cancer classification using support vector machines", Guyon I., Weston J., Barnhill S., Vapnik V., Machine Learning 46, 2002](https://doi.org/10.1023/A:1012487302797)
//! * ["Feature selection", scikit-learn user guide](https://scikit-learn.org/stable/modules/feature_selection.html#recursive-feature-elimination)

use std::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{Predictor, SupervisedEstimator};
use crate::error::Failed;
use crate::linalg::basic::arrays::{Array1, Array2};
use crate::linalg::traits::cholesky::CholeskyDecomposable;
use crate::linalg::traits::qr::QRDecomposable;
use crate::linalg::traits::svd::SVDDecomposable;
use crate::linear::elastic_net::ElasticNet;
use crate::linear::huber_regression::HuberRegressor;
use crate::linear::lasso::Lasso;
use crate::linear::linear_regression::LinearRegression;
use crate::linear::logistic_regression::LogisticRegression;
use crate::linear::ridge_regression::RidgeRegression;
use crate::numbers::basenum::Number;
use crate::numbers::floatnum::FloatNumber;
use crate::numbers::realnum::RealNumber;

/// A fitted estimator that ranks its input features, as RFE needs.
pub trait FeatureWeights {
    /// One weight per input feature; a larger weight means a more important feature.
    fn feature_weights(&self) -> Vec<f64>;
}

/// RFE parameters, matching scikit-learn's names.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct RFEParameters {
    /// How many features to keep. `None` keeps half of the features, rounded
    /// down, and at least one. Defaults to `None`.
    pub n_features_to_select: Option<usize>,
    /// How many features to drop per round. Every round drops at least one.
    /// Defaults to 1.
    pub step: usize,
}

impl RFEParameters {
    /// Set how many features to keep. `None` keeps half of the features,
    /// rounded down, and at least one.
    pub fn with_n_features_to_select(mut self, n_features_to_select: Option<usize>) -> Self {
        self.n_features_to_select = n_features_to_select;
        self
    }

    /// Set how many features to drop per round. Every round drops at least one.
    pub fn with_step(mut self, step: usize) -> Self {
        self.step = step;
        self
    }
}

impl Default for RFEParameters {
    fn default() -> Self {
        Self {
            n_features_to_select: None,
            step: 1,
        }
    }
}

/// Recursive Feature Elimination.
///
/// The estimator is refit on the selected features after elimination, and that
/// fitted estimator is kept.
#[derive(Debug, Clone)]
pub struct RFE<TX, TY, X, Y, E, P>
where
    TX: Number,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    E: SupervisedEstimator<X, Y, P> + FeatureWeights,
{
    estimator: E,
    support: Vec<bool>,
    ranking: Vec<usize>,
    n_features: usize,
    phantom: PhantomData<(TX, TY, X, Y, P)>,
}

fn subset_columns<T: Number, M: Array2<T>>(x: &M, columns: &[usize]) -> M {
    let (n_rows, _) = x.shape();
    let mut out = M::zeros(n_rows, columns.len());
    for (out_col, &col) in columns.iter().enumerate() {
        for row in 0..n_rows {
            out.set((row, out_col), *x.get((row, col)));
        }
    }
    out
}

/// Sort positions by ascending weight, breaking ties by position so the
/// elimination order is deterministic. NaN weights compare after every
/// non-NaN weight, regardless of their sign bit, so a NaN weight does not
/// cause a panic.
fn weakest_first(weights: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| {
        weights[a]
            .is_nan()
            .cmp(&weights[b].is_nan())
            .then_with(|| weights[a].total_cmp(&weights[b]))
            .then(a.cmp(&b))
    });
    order
}

/// L2 norm of each row of a coefficient matrix with one row per feature.
fn feature_norms_by_row<T: Number, M: Array2<T>>(coefficients: &M) -> Vec<f64> {
    let (n_features, n_targets) = coefficients.shape();
    (0..n_features)
        .map(|feature| {
            let mut norm = 0.0_f64;
            for target in 0..n_targets {
                let value = (*coefficients.get((feature, target)))
                    .to_f64()
                    .unwrap_or(f64::NAN);
                norm += value * value;
            }
            norm.sqrt()
        })
        .collect()
}

/// L2 norm of each column of a coefficient matrix with one column per feature.
fn feature_norms_by_column<T: Number, M: Array2<T>>(coefficients: &M) -> Vec<f64> {
    let (n_outputs, n_features) = coefficients.shape();
    (0..n_features)
        .map(|feature| {
            let mut norm = 0.0_f64;
            for output in 0..n_outputs {
                let value = (*coefficients.get((output, feature)))
                    .to_f64()
                    .unwrap_or(f64::NAN);
                norm += value * value;
            }
            norm.sqrt()
        })
        .collect()
}

// The intercept is stored in a separate field in these models. Their
// `coefficients()` matrix has one row per input feature and one column per
// target. The feature weight is the absolute coefficient, or the L2 norm over
// the targets for multi-output models, as in scikit-learn's RFE.
impl<TX, TY, X, Y> FeatureWeights for LinearRegression<TX, TY, X, Y>
where
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
{
    fn feature_weights(&self) -> Vec<f64> {
        feature_norms_by_row(self.coefficients())
    }
}

impl<TX, TY, X, Y> FeatureWeights for RidgeRegression<TX, TY, X, Y>
where
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + CholeskyDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
{
    fn feature_weights(&self) -> Vec<f64> {
        feature_norms_by_row(self.coefficients())
    }
}

impl<TX, TY, X, Y> FeatureWeights for Lasso<TX, TY, X, Y>
where
    TX: FloatNumber + RealNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    fn feature_weights(&self) -> Vec<f64> {
        feature_norms_by_row(self.coefficients())
    }
}

impl<TX, TY, X, Y> FeatureWeights for ElasticNet<TX, TY, X, Y>
where
    TX: FloatNumber + RealNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    fn feature_weights(&self) -> Vec<f64> {
        feature_norms_by_row(self.coefficients())
    }
}

impl<TX, TY, X, Y> FeatureWeights for HuberRegressor<TX, TY, X, Y>
where
    TX: FloatNumber + RealNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    fn feature_weights(&self) -> Vec<f64> {
        feature_norms_by_row(self.coefficients())
    }
}

// `LogisticRegression::coefficients()` has one row per class and one column
// per input feature, so the feature weights are column norms.
impl<TX, TY, X, Y> FeatureWeights for LogisticRegression<TX, TY, X, Y>
where
    TX: Number + FloatNumber + RealNumber,
    TY: Number + Ord,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    fn feature_weights(&self) -> Vec<f64> {
        feature_norms_by_column(self.coefficients())
    }
}

impl<TX, TY, X, Y, E, P> RFE<TX, TY, X, Y, E, P>
where
    TX: Number,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    E: SupervisedEstimator<X, Y, P> + FeatureWeights,
{
    /// Whether each input feature was kept.
    pub fn support(&self) -> &[bool] {
        &self.support
    }

    /// Elimination rank per input feature: 1 for kept features, a higher
    /// number for features dropped earlier.
    pub fn ranking(&self) -> &[usize] {
        &self.ranking
    }

    /// Number of input features the last fit saw.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Fitted estimator, refit on the selected features.
    pub fn estimator(&self) -> &E {
        &self.estimator
    }

    /// Keep only the selected columns of a matrix.
    ///
    /// Returns an error if `x` does not have the number of columns seen
    /// during [`RFE::fit`].
    pub fn transform<T: Number, M: Array2<T>>(&self, x: &M) -> Result<M, Failed> {
        let (_, n_features) = x.shape();
        if n_features != self.n_features {
            return Err(Failed::transform(&format!(
                "Expected {} columns, but got {} columns instead.",
                self.n_features, n_features
            )));
        }
        let columns: Vec<usize> = self
            .support
            .iter()
            .enumerate()
            .filter_map(|(idx, kept)| kept.then_some(idx))
            .collect();
        Ok(subset_columns(x, &columns))
    }
}

impl<TX, TY, X, Y, E, P> RFE<TX, TY, X, Y, E, P>
where
    TX: Number,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    E: SupervisedEstimator<X, Y, P> + FeatureWeights,
    P: Clone,
{
    /// Fit the elimination loop: each round trains the estimator, ranks the
    /// remaining features by their weights and drops the weakest `step` of them.
    /// The estimator is then refit on the selected features.
    ///
    /// `_estimator` is a placeholder that selects the estimator type, as in
    /// [`cross_validate`](crate::model_selection::cross_validate). The fitted
    /// estimator is stored in the returned value and is available from
    /// [`RFE::estimator`].
    pub fn fit(
        x: &X,
        y: &Y,
        _estimator: E, // placeholder to select the estimator type
        estimator_parameters: P,
        parameters: RFEParameters,
    ) -> Result<Self, Failed> {
        let (_, n_features) = x.shape();
        let target = match parameters.n_features_to_select {
            Some(target) => target,
            None => (n_features / 2).max(1),
        };
        if target == 0 || target > n_features {
            return Err(Failed::fit(
                "n_features_to_select must be between 1 and the number of features",
            ));
        }
        let step = parameters.step.max(1);
        let mut support = vec![true; n_features];
        let mut ranking = vec![1_usize; n_features];

        loop {
            let selected: Vec<usize> = support
                .iter()
                .enumerate()
                .filter_map(|(idx, kept)| kept.then_some(idx))
                .collect();
            if selected.len() <= target {
                break;
            }
            let subset = subset_columns(x, &selected);
            let fitted = E::fit(&subset, y, estimator_parameters.clone())?;
            let weights = fitted.feature_weights();
            if weights.len() != selected.len() {
                return Err(Failed::fit(
                    "the estimator must report one weight per input feature",
                ));
            }
            let removable = (selected.len() - target).min(step);
            for &pos in weakest_first(&weights).iter().take(removable) {
                support[selected[pos]] = false;
            }
            for (rank, &kept) in ranking.iter_mut().zip(&support) {
                if !kept {
                    *rank += 1;
                }
            }
        }

        let selected: Vec<usize> = support
            .iter()
            .enumerate()
            .filter_map(|(idx, kept)| kept.then_some(idx))
            .collect();
        let reduced = subset_columns(x, &selected);
        let estimator = E::fit(&reduced, y, estimator_parameters)?;

        Ok(Self {
            estimator,
            support,
            ranking,
            n_features,
            phantom: PhantomData,
        })
    }
}

impl<TX, TY, X, Y, E, P> RFE<TX, TY, X, Y, E, P>
where
    TX: Number,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    E: SupervisedEstimator<X, Y, P> + FeatureWeights + Predictor<X, Y>,
{
    /// Predict target values for `x`.
    ///
    /// The selected features are taken from `x`, as in [`RFE::transform`], and
    /// passed to the fitted estimator.
    pub fn predict(&self, x: &X) -> Result<Y, Failed> {
        let reduced = self.transform(x)?;
        self.estimator.predict(&reduced)
    }
}

impl<TX, TY, X, Y, E, P> Predictor<X, Y> for RFE<TX, TY, X, Y, E, P>
where
    TX: Number,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    E: SupervisedEstimator<X, Y, P> + FeatureWeights + Predictor<X, Y>,
{
    fn predict(&self, x: &X) -> Result<Y, Failed> {
        let reduced = self.transform(x)?;
        self.estimator.predict(&reduced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FailedError;
    use crate::linalg::basic::arrays::{Array, MutArray};
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::linear::elastic_net::ElasticNetParameters;
    use crate::linear::huber_regression::HuberRegressorParameters;
    use crate::linear::lasso::LassoParameters;
    use crate::linear::linear_regression::LinearRegressionParameters;
    use crate::linear::logistic_regression::LogisticRegressionParameters;
    use crate::linear::ridge_regression::RidgeRegressionParameters;

    type DenseF64 = DenseMatrix<f64>;
    type VectorF64 = Vec<f64>;

    /// A stand-in estimator: it "fits" by recording the columns it saw, and
    /// ranks a feature by its column index, so elimination is predictable.
    #[derive(Debug, Clone)]
    struct IndexEstimator {
        seen: Vec<usize>,
    }

    #[derive(Clone)]
    struct IndexParameters;

    impl SupervisedEstimator<DenseF64, VectorF64, IndexParameters> for IndexEstimator {
        fn fit(x: &DenseF64, _y: &VectorF64, _parameters: IndexParameters) -> Result<Self, Failed> {
            let (_, n_cols) = x.shape();
            Ok(Self {
                seen: (0..n_cols).collect(),
            })
        }

        fn new() -> Self {
            Self { seen: Vec::new() }
        }
    }

    impl Predictor<DenseF64, VectorF64> for IndexEstimator {
        fn predict(&self, x: &DenseF64) -> Result<VectorF64, Failed> {
            Ok(vec![0.0; x.shape().0])
        }
    }

    impl FeatureWeights for IndexEstimator {
        fn feature_weights(&self) -> Vec<f64> {
            self.seen.iter().map(|&idx| idx as f64).collect()
        }
    }

    /// An estimator whose feature weights are the values in the first row of the
    /// matrix passed to `fit`.
    #[derive(Debug, Clone)]
    struct FirstRowWeightsEstimator {
        weights: Vec<f64>,
    }

    impl SupervisedEstimator<DenseF64, VectorF64, IndexParameters> for FirstRowWeightsEstimator {
        fn fit(x: &DenseF64, _y: &VectorF64, _parameters: IndexParameters) -> Result<Self, Failed> {
            let (_, n_cols) = x.shape();
            Ok(Self {
                weights: (0..n_cols).map(|col| *x.get((0, col))).collect(),
            })
        }

        fn new() -> Self {
            Self {
                weights: Vec::new(),
            }
        }
    }

    impl Predictor<DenseF64, VectorF64> for FirstRowWeightsEstimator {
        fn predict(&self, x: &DenseF64) -> Result<VectorF64, Failed> {
            Ok(vec![0.0; x.shape().0])
        }
    }

    impl FeatureWeights for FirstRowWeightsEstimator {
        fn feature_weights(&self) -> Vec<f64> {
            self.weights.clone()
        }
    }

    #[test]
    fn eliminates_the_weakest_features_round_by_round() {
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
        ])
        .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 3.0];
        let rfe: RFE<f64, f64, DenseF64, VectorF64, _, _> = RFE::fit(
            &x,
            &y,
            IndexEstimator { seen: Vec::new() },
            IndexParameters,
            RFEParameters {
                n_features_to_select: Some(2),
                step: 1,
            },
        )
        .unwrap();

        assert_eq!(rfe.support(), &[false, false, true, true]);
        assert_eq!(rfe.ranking(), &[3, 2, 1, 1]);
        let reduced = rfe.transform(&x).unwrap();
        assert_eq!(reduced.shape(), (3, 2));
    }

    #[test]
    fn ranking_matches_scikit_learn_example() {
        // Weights [0, 1, 2, 3], keep 2, step 1: scikit-learn ranks [3, 2, 1, 1].
        let x =
            DenseMatrix::from_2d_array(&[&[0.0, 1.0, 2.0, 3.0], &[0.0, 0.0, 0.0, 0.0]]).unwrap();
        let y: Vec<f64> = vec![1.0, 2.0];
        let rfe: RFE<f64, f64, DenseF64, VectorF64, _, _> = RFE::fit(
            &x,
            &y,
            FirstRowWeightsEstimator::new(),
            IndexParameters,
            RFEParameters::default().with_n_features_to_select(Some(2)),
        )
        .unwrap();

        assert_eq!(rfe.support(), &[false, false, true, true]);
        assert_eq!(rfe.ranking(), &[3, 2, 1, 1]);
    }

    #[test]
    fn nan_weights_do_not_panic() {
        let mut weights: Vec<f64> = (0..40).map(|i| i as f64).collect();
        weights[5] = -f64::NAN;
        weights[25] = f64::NAN;

        let order = weakest_first(&weights);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..40).collect::<Vec<_>>());
        let expected_finite: Vec<usize> = (0..40).filter(|&i| i != 5 && i != 25).collect();
        assert_eq!(&order[..38], expected_finite.as_slice());
        let mut last_two = order[38..].to_vec();
        last_two.sort_unstable();
        assert_eq!(last_two, vec![5, 25]);

        let mut x = DenseF64::zeros(2, 40);
        for (col, &weight) in weights.iter().enumerate() {
            x.set((0, col), weight);
        }
        let y: Vec<f64> = vec![1.0, 2.0];
        let rfe: RFE<f64, f64, DenseF64, VectorF64, _, _> = RFE::fit(
            &x,
            &y,
            FirstRowWeightsEstimator::new(),
            IndexParameters,
            RFEParameters::default().with_n_features_to_select(Some(38)),
        )
        .unwrap();
        assert_eq!(rfe.support().iter().filter(|&&kept| kept).count(), 38);
        assert!(!rfe.support()[0]);
        assert!(!rfe.support()[1]);
        assert!(rfe.support()[5]);
        assert!(rfe.support()[25]);
    }

    #[test]
    fn default_keeps_half_of_the_features() {
        let x = DenseF64::zeros(3, 8);
        let y: Vec<f64> = vec![1.0, 2.0, 3.0];
        let rfe: RFE<f64, f64, DenseF64, VectorF64, _, _> = RFE::fit(
            &x,
            &y,
            IndexEstimator { seen: Vec::new() },
            IndexParameters,
            RFEParameters::default(),
        )
        .unwrap();

        assert_eq!(rfe.support().iter().filter(|&&kept| kept).count(), 4);
        assert_eq!(
            rfe.support(),
            &[false, false, false, false, true, true, true, true]
        );
        assert_eq!(rfe.ranking(), &[5, 4, 3, 2, 1, 1, 1, 1]);
    }

    #[test]
    fn rejects_a_target_larger_than_the_input() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0]]).unwrap();
        let y: Vec<f64> = vec![1.0];
        let result = RFE::<f64, f64, DenseF64, VectorF64, IndexEstimator, IndexParameters>::fit(
            &x,
            &y,
            IndexEstimator { seen: Vec::new() },
            IndexParameters,
            RFEParameters {
                n_features_to_select: Some(5),
                step: 1,
            },
        );
        assert!(result.is_err());
    }

    #[test]
    fn rejects_transform_and_predict_with_wrong_column_count() {
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
        ])
        .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let rfe: RFE<f64, f64, DenseF64, VectorF64, _, _> = RFE::fit(
            &x,
            &y,
            IndexEstimator { seen: Vec::new() },
            IndexParameters,
            RFEParameters::default().with_n_features_to_select(Some(2)),
        )
        .unwrap();

        for n_cols in [3, 5] {
            let wrong = DenseF64::zeros(4, n_cols);
            let err = rfe.transform(&wrong).unwrap_err();
            assert_eq!(err.error(), FailedError::TransformFailed);
            assert!(err.to_string().contains(&format!(
                "Expected 4 columns, but got {n_cols} columns instead."
            )));
            let err = rfe.predict(&wrong).unwrap_err();
            assert_eq!(err.error(), FailedError::TransformFailed);
            let err = Predictor::predict(&rfe, &wrong).unwrap_err();
            assert_eq!(err.error(), FailedError::TransformFailed);
        }
    }

    #[test]
    fn fits_and_predicts_with_linear_regression() {
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
            &[-1.0, 0.0, 0.0, 0.0],
            &[0.0, -1.0, 0.0, 0.0],
            &[0.0, 0.0, -1.0, 0.0],
            &[0.0, 0.0, 0.0, -1.0],
        ])
        .unwrap();
        let y: Vec<f64> = vec![3.0, 0.0, 2.0, 0.0, -3.0, 0.0, -2.0, 0.0];
        let rfe: RFE<f64, f64, DenseF64, VectorF64, _, _> = RFE::fit(
            &x,
            &y,
            LinearRegression::new(),
            LinearRegressionParameters::default(),
            RFEParameters::default().with_n_features_to_select(Some(2)),
        )
        .unwrap();

        assert_eq!(rfe.support(), &[true, false, true, false]);
        assert_eq!(rfe.estimator().coefficients().shape(), (2, 1));
        assert!((*rfe.estimator().coefficients().get((0, 0)) - 3.0).abs() < 1e-8);
        assert!((*rfe.estimator().coefficients().get((1, 0)) - 2.0).abs() < 1e-8);
        let y_hat = rfe.predict(&x).unwrap();
        assert!(y_hat.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-8));
        let reduced = rfe.transform(&x).unwrap();
        let y_hat: Vec<f64> = Predictor::predict(&rfe, &x).unwrap();
        assert_eq!(reduced.shape(), (8, 2));
        assert!(y_hat.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-8));
    }

    #[test]
    fn linear_models_report_feature_weights() {
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
            &[-1.0, 0.0, 0.0, 0.0],
            &[0.0, -1.0, 0.0, 0.0],
            &[0.0, 0.0, -1.0, 0.0],
            &[0.0, 0.0, 0.0, -1.0],
        ])
        .unwrap();
        let y: Vec<f64> = vec![3.0, 0.0, 2.0, 0.0, -3.0, 0.0, -2.0, 0.0];

        let lr = LinearRegression::<f64, f64, DenseF64, VectorF64>::fit(
            &x,
            &y,
            LinearRegressionParameters::default(),
        )
        .unwrap();
        let weights = lr.feature_weights();
        assert_eq!(weights.len(), 4);
        assert!((weights[0] - 3.0).abs() < 1e-8);
        assert!((weights[2] - 2.0).abs() < 1e-8);
        assert!(weights[1] < 1e-8 && weights[3] < 1e-8);

        let ridge = RidgeRegression::<f64, f64, DenseF64, VectorF64>::fit(
            &x,
            &y,
            RidgeRegressionParameters::default().with_normalize(false),
        )
        .unwrap();
        assert_stronger_features(&ridge.feature_weights());

        let lasso = Lasso::<f64, f64, DenseF64, VectorF64>::fit(
            &x,
            &y,
            LassoParameters::default().with_alpha(0.01),
        )
        .unwrap();
        assert_stronger_features(&lasso.feature_weights());

        let elastic = ElasticNet::<f64, f64, DenseF64, VectorF64>::fit(
            &x,
            &y,
            ElasticNetParameters::default().with_alpha(0.01),
        )
        .unwrap();
        assert_stronger_features(&elastic.feature_weights());

        let huber = HuberRegressor::<f64, f64, DenseF64, VectorF64>::fit(
            &x,
            &y,
            HuberRegressorParameters::default(),
        )
        .unwrap();
        assert_stronger_features(&huber.feature_weights());

        let binary_labels: Vec<i32> = vec![1, 0, 0, 0, 1, 0, 0, 0];
        let logistic = LogisticRegression::<f64, i32, DenseF64, Vec<i32>>::fit(
            &x,
            &binary_labels,
            LogisticRegressionParameters::default().with_alpha(0.1),
        )
        .unwrap();
        let weights = logistic.feature_weights();
        assert_eq!(weights.len(), 4);
        assert!(weights.iter().all(|weight| weight.is_finite()));

        let class_labels: Vec<i32> = vec![0, 1, 2, 0, 0, 1, 2, 0];
        let logistic = LogisticRegression::<f64, i32, DenseF64, Vec<i32>>::fit(
            &x,
            &class_labels,
            LogisticRegressionParameters::default().with_alpha(0.1),
        )
        .unwrap();
        let weights = logistic.feature_weights();
        assert_eq!(weights.len(), 4);
        assert!(weights.iter().all(|weight| weight.is_finite()));
    }

    fn assert_stronger_features(weights: &[f64]) {
        assert_eq!(weights.len(), 4);
        assert!(weights[0] > weights[2], "{weights:?}");
        assert!(weights[2] > 1e-6, "{weights:?}");
        assert!(weights[1] < 1e-6, "{weights:?}");
        assert!(weights[3] < 1e-6, "{weights:?}");
    }
}
