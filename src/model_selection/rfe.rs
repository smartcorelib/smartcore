//! # Recursive Feature Elimination
//! Repeatedly fit an estimator, rank its features and drop the weakest ones until
//! the requested number remains - the behaviour of scikit-learn's `RFE`.
use std::cmp::Ordering;
use std::marker::PhantomData;

use crate::api::SupervisedEstimator;
use crate::error::Failed;
use crate::linalg::basic::arrays::{Array1, Array2};
use crate::numbers::basenum::Number;

/// A fitted estimator that ranks its input features, as RFE needs.
pub trait FeatureWeights {
    /// One weight per input feature; a larger weight means a more important feature.
    fn feature_weights(&self) -> Vec<f64>;
}

/// RFE parameters, matching scikit-learn's names.
#[derive(Debug, Clone)]
pub struct RFEParameters {
    /// How many features to keep. Defaults to one.
    pub n_features_to_select: Option<usize>,
    /// How many features to drop per round; every round drops at least one.
    pub step: usize,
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
#[derive(Debug, Clone)]
pub struct RFE<X, Y, E, P>
where
    E: SupervisedEstimator<X, Y, P> + FeatureWeights,
{
    estimator: E,
    support: Vec<bool>,
    ranking: Vec<usize>,
    n_features: usize,
    phantom: PhantomData<(X, Y, P)>,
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
/// elimination order is deterministic.
fn weakest_first(weights: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| {
        weights[a]
            .partial_cmp(&weights[b])
            .unwrap_or(Ordering::Equal)
            .then(a.cmp(&b))
    });
    order
}

impl<X, Y, E, P> RFE<X, Y, E, P>
where
    X: Array2<f64>,
    Y: Array1<f64>,
    E: SupervisedEstimator<X, Y, P> + FeatureWeights,
    P: Clone,
{
    /// Fit the elimination loop: each round trains `estimator`, ranks the
    /// remaining features by their weights and drops the weakest `step` of them.
    pub fn fit(
        x: &X,
        y: &Y,
        estimator: E,
        estimator_parameters: P,
        parameters: RFEParameters,
    ) -> Result<Self, Failed> {
        let (_, n_features) = x.shape();
        let target = parameters.n_features_to_select.unwrap_or(1);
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
            let round = ranking.iter().max().copied().unwrap_or(1) + 1;
            for &pos in weakest_first(&weights).iter().take(removable) {
                support[selected[pos]] = false;
                ranking[selected[pos]] = round;
            }
        }

        Ok(Self {
            estimator,
            support,
            ranking,
            n_features,
            phantom: PhantomData,
        })
    }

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

    /// Estimator handed in, for inspection.
    pub fn estimator(&self) -> &E {
        &self.estimator
    }

    /// Keep only the selected columns of a matrix.
    pub fn transform<M: Array2<f64>>(&self, x: &M) -> M {
        let columns: Vec<usize> = self
            .support
            .iter()
            .enumerate()
            .filter_map(|(idx, kept)| kept.then_some(idx))
            .collect();
        subset_columns(x, &columns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Predictor;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;

    /// A stand-in estimator: it "fits" by recording the columns it saw, and
    /// ranks a feature by its column index, so elimination is predictable.
    #[derive(Debug, Clone)]
    struct IndexEstimator {
        seen: Vec<usize>,
    }

    #[derive(Clone)]
    struct IndexParameters;

    impl SupervisedEstimator<DenseMatrix<f64>, Vec<f64>, IndexParameters> for IndexEstimator {
        fn fit(
            x: &DenseMatrix<f64>,
            _y: &Vec<f64>,
            _parameters: IndexParameters,
        ) -> Result<Self, Failed> {
            let (_, n_cols) = x.shape();
            Ok(Self {
                seen: (0..n_cols).collect(),
            })
        }

        fn new() -> Self {
            Self { seen: Vec::new() }
        }
    }

    impl Predictor<DenseMatrix<f64>, Vec<f64>> for IndexEstimator {
        fn predict(&self, x: &DenseMatrix<f64>) -> Result<Vec<f64>, Failed> {
            Ok(vec![0.0; x.shape().0])
        }
    }

    impl FeatureWeights for IndexEstimator {
        fn feature_weights(&self) -> Vec<f64> {
            self.seen.iter().map(|&idx| idx as f64).collect()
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
        let rfe: RFE<_, _, _, _> = RFE::fit(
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
        assert_eq!(rfe.ranking(), &[2, 3, 1, 1]);
        let reduced = rfe.transform(&x);
        assert_eq!(reduced.shape(), (3, 2));
    }

    #[test]
    fn rejects_a_target_larger_than_the_input() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0]]).unwrap();
        let y: Vec<f64> = vec![1.0];
        let result = RFE::fit(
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
}
