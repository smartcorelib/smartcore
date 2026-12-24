use core::fmt::Debug;
use rand::RngExt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::ensemble::max_features::MaxFeatures;
use crate::error::{Failed, FailedError};
use crate::linalg::basic::arrays::{Array1, Array2, ArrayView1, ArrayView2};
use crate::linalg::basic::matrix::DenseMatrix;
use crate::numbers::basenum::Number;
use crate::numbers::floatnum::FloatNumber;

use crate::rand_custom::get_rng_impl;
use crate::tree::base_tree::{BaseTree, BaseTreeParameters, Splitter, argsort_column_nan_last};
use crate::tree::criterion::{ClassificationOutput, Criterion, LeafOutput};

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
/// Parameters of a base forest.
/// Some parameters here are passed directly into base estimator.
#[must_use]
pub struct BaseForestParameters {
    #[cfg_attr(feature = "serde", serde(default))]
    /// Tree max depth. See [Decision Tree Regressor](../../tree/decision_tree_regressor/index.html)
    pub max_depth: Option<u16>,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The minimum number of samples required to be at a leaf node. See [Decision Tree Regressor](../../tree/decision_tree_regressor/index.html)
    pub min_samples_leaf: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The minimum number of samples required to split an internal node. See [Decision Tree Regressor](../../tree/decision_tree_regressor/index.html)
    pub min_samples_split: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The number of trees in the forest.
    pub n_trees: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    /// Number of features to test at each split. See [`MaxFeatures`].
    pub m: MaxFeatures,
    #[cfg_attr(feature = "serde", serde(default))]
    /// Whether to keep the out-of-bag (OOB) predictions of the training data. Needs `bootstrap = true`.
    pub oob_score: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    /// Seed used for bootstrap sampling and feature selection for each tree.
    pub seed: Option<u64>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub bootstrap: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    pub splitter: Splitter,
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, PartialEq)]
pub(crate) struct OobAggregate {
    sums: Vec<f64>,   // n_rows * width, row-major
    counts: Vec<u32>, // number of OOB trees for each row
    width: usize,     // 1 for regressors, n_classes for classifiers
}

impl OobAggregate {
    fn new(n_rows: usize, width: usize) -> Self {
        Self {
            sums: vec![0.0; n_rows * width],
            counts: vec![0; n_rows],
            width,
        }
    }
}

impl<
    TX: Number + FloatNumber + PartialOrd,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    Out: LeafOutput,
> PartialEq for BaseForest<TX, TY, X, Y, Out>
{
    fn eq(&self, other: &Self) -> bool {
        if self.trees.as_ref().unwrap().len() != other.trees.as_ref().unwrap().len() {
            false
        } else {
            self.trees
                .iter()
                .zip(other.trees.iter())
                .all(|(a, b)| a == b)
        }
    }
}

/// Base forest of decision trees. Out is the type of the leaf values. The criterion is passed to fit.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(serialize = "Out: Serialize", deserialize = "Out: Deserialize<'de>"))
)]
#[derive(Debug)]
pub struct BaseForest<
    TX: Number + FloatNumber + PartialOrd,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    Out: LeafOutput,
> {
    trees: Option<Vec<BaseTree<TX, TY, X, Y, Out>>>,
    num_features: Option<usize>,
    oob_scores: Option<OobAggregate>,
}

impl<
    TX: Number + FloatNumber + PartialOrd,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
    Out: LeafOutput,
> BaseForest<TX, TY, X, Y, Out>
{
    /// The trees of the forest. Call only after `fit`.
    pub(crate) fn trees(&self) -> &[BaseTree<TX, TY, X, Y, Out>] {
        self.trees.as_ref().unwrap()
    }

    /// Number of trees for which each training row was out of bag.
    /// `None` if the forest was not fitted with `oob_score = true`.
    #[cfg(test)]
    pub(crate) fn oob_counts(&self) -> Option<&[u32]> {
        self.oob_scores.as_ref().map(|o| o.counts.as_slice())
    }

    /// Build a forest of trees from the training set.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - the target class values
    /// * `sample_weights`: optional sample_weights to use during fitting
    pub fn fit<C: Criterion<Output = Out>>(
        x: &X,
        y: &Y,
        sample_weights: Option<&[f64]>,
        criterion: &C,
        parameters: BaseForestParameters,
    ) -> Result<BaseForest<TX, TY, X, Y, Out>, Failed> {
        if parameters.n_trees == 0 {
            return Err(Failed::because(
                FailedError::ParametersError,
                "n_trees must be at least 1",
            ));
        }

        let (n_rows, num_attributes) = x.shape();

        if n_rows != y.shape() {
            return Err(Failed::fit("Number of rows in X should = len(y)"));
        }
        if n_rows == 0 || num_attributes == 0 {
            return Err(Failed::because(
                FailedError::ParametersError,
                "Training data must contain at least one sample and one feature.",
            ));
        }

        if parameters.oob_score && !parameters.bootstrap {
            return Err(Failed::because(
                FailedError::ParametersError,
                "oob_score = true needs bootstrap = true",
            ));
        }

        let mtry = parameters.m.resolve(num_attributes)?;

        let mut rng = get_rng_impl(parameters.seed);
        let n_trees = parameters.n_trees;
        let mut trees: Vec<BaseTree<TX, TY, X, Y, Out>> = Vec::with_capacity(n_trees);

        let mut maybe_oob_scores = None;
        if parameters.oob_score {
            maybe_oob_scores = Some(OobAggregate::new(n_rows, criterion.n_outputs()));
        }

        let mut samples: Vec<usize> = (0..n_rows).map(|_| 1).collect();

        let dist = sample_weights
            .map(|weights| {
                rand::distr::weighted::WeightedIndex::new(weights)
                    .map_err(|e| Failed::fit(&e.to_string()))
            })
            .transpose()?;

        // Compute the order of each attribute once
        let order = match parameters.splitter {
            Splitter::Best => {
                let mut the_order: Vec<Vec<usize>> = Vec::with_capacity(num_attributes);

                for i in 0..num_attributes {
                    let col_i: Vec<TX> = x.get_col(i).iterator(0).copied().collect();
                    the_order.push(argsort_column_nan_last(&col_i));
                }
                Some(the_order)
            }
            Splitter::Random => None,
        };

        // Draw all seeds for the trees beforehand. No interleaving with bootstrapping.
        let tree_seeds: Vec<u64> = (0..n_trees).map(|_| rng.random()).collect();
        for &seed_for_tree in &tree_seeds {
            if parameters.bootstrap {
                samples = BaseForest::<TX, TY, X, Y, Out>::sample_with_replacement(
                    n_rows,
                    &mut rng,
                    dist.as_ref(),
                );
            }

            let params = BaseTreeParameters {
                max_depth: parameters.max_depth,
                min_samples_leaf: parameters.min_samples_leaf,
                min_samples_split: parameters.min_samples_split,
                seed: Some(seed_for_tree), // each tree gets its own seed from the forest RNG
                splitter: parameters.splitter,
            };
            // Only use sample weights on base tree if not already applied during bootstrapping
            let sample_weights_for_base_tree = if parameters.bootstrap {
                None
            } else {
                sample_weights
            };
            let tree = BaseTree::fit_weak_learner(
                x,
                y,
                sample_weights_for_base_tree,
                samples.clone(),
                mtry,
                order.as_deref(),
                criterion,
                params,
            )?;

            if let Some(oob_scores) = &mut maybe_oob_scores {
                let width = oob_scores.width;
                for (row, _sample) in samples.iter().enumerate().filter(|&(_i, s)| *s == 0) {
                    tree.add_leaf_value_for_row(
                        x,
                        row,
                        &mut oob_scores.sums[width * row..(row + 1) * width],
                    );
                    oob_scores.counts[row] += 1;
                }
            }

            trees.push(tree);
        }

        Ok(BaseForest {
            trees: Some(trees),
            num_features: Some(x.shape().1),
            oob_scores: maybe_oob_scores,
        })
    }

    fn sample_with_replacement(
        nrows: usize,
        rng: &mut impl rand::Rng,
        distribution: Option<&rand::distr::weighted::WeightedIndex<f64>>,
    ) -> Vec<usize> {
        let mut samples = vec![0; nrows];
        for _ in 0..nrows {
            let xi = match distribution {
                Some(dist) => rng.sample(dist),
                None => rng.random_range(0..nrows),
            };
            samples[xi] += 1;
        }

        samples
    }

    /// Mean of the normalized tree importances, normalized again.
    pub fn compute_feature_importances(&self) -> Result<Vec<f64>, Failed> {
        match (&self.trees, self.num_features) {
            (Some(trees), Some(num_features)) => {
                let mut importances = vec![0.0f64; num_features];
                let mut scratch = vec![0.0f64; num_features];

                for tree in trees {
                    tree.compute_feature_importances(true, &mut scratch);
                    for (i, s) in importances.iter_mut().zip(scratch.iter()) {
                        *i += s;
                    }
                }

                // compute the mean of each feature importance
                let num_trees = trees.len() as f64;
                for i in importances.iter_mut() {
                    *i /= num_trees;
                }

                // normalize once more
                let sum: f64 = importances.iter().sum();
                if sum > 0.0 {
                    for i in importances.iter_mut() {
                        *i /= sum;
                    }
                }

                Ok(importances)
            }
            _ => Err(Failed::predict(
                "'fit' should be called before calling 'compute_feature_importances'",
            )),
        }
    }
}

/// Adds `value` to the compensated sum pair (`sum`, `correction`) (Neumaier).
fn add_compensated(sum: &mut f64, correction: &mut f64, value: f64) {
    let total = *sum + value;
    *correction += if sum.abs() >= value.abs() {
        (*sum - total) + value
    } else {
        (value - total) + *sum
    };
    *sum = total;
}

/// Mean of the tree predictions for each row of `x`, accumulated in `f64` and
/// converted once to `TY`.
pub(crate) fn predict_mean<TX, TY, X, Y>(
    forest: &BaseForest<TX, TY, X, Y, f64>,
    x: &X,
) -> Result<Y, Failed>
where
    TX: Number + FloatNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    let (n, _) = x.shape();
    let num_trees = forest.trees().len() as f64;
    let mut sums = vec![0.0_f64; n];
    let mut corrections = vec![0.0_f64; n];

    // Neumaier compensated summation: a plain running sum drops the low bits
    // when tree outputs differ in magnitude, so an exact integer mean such as
    // 15 can land on 14.999999999999998 and truncate to 14 for integer targets.
    for tree in forest.trees() {
        for row in 0..n {
            let value = *tree.leaf_output_for_row(x, row);
            add_compensated(&mut sums[row], &mut corrections[row], value);
        }
    }

    let mut result = Y::zeros(n);
    for row in 0..n {
        let value = TY::from_f64((sums[row] + corrections[row]) / num_trees)
            .ok_or_else(|| Failed::predict("the prediction does not fit the target type"))?;
        result.set(row, value);
    }
    Ok(result)
}

/// Mean of the out-of-bag (OOB) tree predictions for each row of the training data.
/// `None` if the row is in-bag for all trees, or if `TY` cannot hold the mean.
pub(crate) fn predict_mean_oob<TX, TY, X, Y>(
    forest: &BaseForest<TX, TY, X, Y, f64>,
) -> Result<Vec<Option<TY>>, Failed>
where
    TX: Number + FloatNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    let oob_scores = match &forest.oob_scores {
        Some(oob) => oob,
        None => {
            return Err(Failed::because(
                FailedError::PredictFailed,
                "oob_score was not set",
            ));
        }
    };

    let result: Vec<Option<TY>> = oob_scores
        .sums
        .chunks_exact(oob_scores.width)
        .zip(&oob_scores.counts)
        .map(|(total, &count)| {
            if count > 0 {
                TY::from_f64(total[0] / count as f64)
            } else {
                None
            }
        })
        .collect();

    Ok(result)
}

/// Class prediction for each row of `x`. The predicted class for a row is the one with the highest mean probability.
pub(crate) fn predict_class<TX, TY, X, Y>(
    forest: &BaseForest<TX, TY, X, Y, ClassificationOutput>,
    x: &X,
    num_classes: usize,
) -> Result<Vec<usize>, Failed>
where
    TX: Number + FloatNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    let predicted_probas = predict_proba(forest, x, num_classes)?;
    Ok(predicted_probas.argmax(1))
}

/// Class with the highest summed out-of-bag (OOB) leaf probability for each training row.
/// `None` if the row is in-bag for all trees.
pub(crate) fn predict_class_oob<TX, TY, X, Y>(
    forest: &BaseForest<TX, TY, X, Y, ClassificationOutput>,
) -> Result<Vec<Option<usize>>, Failed>
where
    TX: Number + FloatNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    let oob_scores = match &forest.oob_scores {
        Some(oob) => oob,
        None => {
            return Err(Failed::because(
                FailedError::PredictFailed,
                "oob_score was not set",
            ));
        }
    };

    let result: Vec<Option<usize>> = oob_scores
        .sums
        .chunks_exact(oob_scores.width)
        .zip(&oob_scores.counts)
        .map(|(totals, &count)| (count > 0).then(|| totals.argmax()))
        .collect();

    Ok(result)
}

/// Mean of the leaf distribution predictions for each row of `x`.
pub(crate) fn predict_proba<TX, TY, X, Y>(
    forest: &BaseForest<TX, TY, X, Y, ClassificationOutput>,
    x: &X,
    num_classes: usize,
) -> Result<DenseMatrix<f64>, Failed>
where
    TX: Number + FloatNumber,
    TY: Number,
    X: Array2<TX>,
    Y: Array1<TY>,
{
    let (n, _) = x.shape();
    let mut probs = vec![0f64; n * num_classes];

    for tree in forest.trees() {
        for (row, row_probs) in probs.chunks_exact_mut(num_classes).enumerate() {
            let proba_for_row = tree.leaf_distribution_for_row(x, row, num_classes);
            for (prev_prob, new_prob) in row_probs.iter_mut().zip(proba_for_row) {
                *prev_prob += *new_prob as f64;
            }
        }
    }

    let normalising_factor = 1.0 / (forest.trees().len() as f64);
    for p in probs.iter_mut() {
        *p *= normalising_factor;
    }

    DenseMatrix::new(n, num_classes, probs, false)
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::tree::criterion::{GiniCriterion, MSECriterion};

    #[test]
    fn test_base_forest_oob_scores() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]]).unwrap();
        let y = vec![1.0, 2.0, 3.0];
        let params = BaseForestParameters {
            max_depth: None,
            min_samples_leaf: 1,
            min_samples_split: 2,
            n_trees: 5,
            m: MaxFeatures::Sqrt,
            oob_score: true,
            seed: Some(42),
            bootstrap: true,
            splitter: crate::tree::base_tree::Splitter::Best,
        };
        let regressor = BaseForest::fit(&x, &y, None, &MSECriterion, params).unwrap();
        assert_eq!(regressor.trees.unwrap().len(), 5);
        assert!(regressor.oob_scores.is_some());
    }

    /// Three OOB leaves with P(class 0) = 0.6, 0.6 and 0.1.
    /// Hard voting gives class 0 (2 votes against 1). Soft voting must give class 1,
    /// because the summed probabilities are 1.3 for class 0 and 1.7 for class 1.
    #[test]
    fn oob_soft_voting_differs_from_hard_voting() {
        let leaf_probabilities: Vec<f32> = vec![0.6, 0.4, 0.6, 0.4, 0.1, 0.9];
        let leaves = [
            ClassificationOutput {
                class_index: 0,
                slot: 0,
            },
            ClassificationOutput {
                class_index: 0,
                slot: 1,
            },
            ClassificationOutput {
                class_index: 1,
                slot: 2,
            },
        ];

        // Row 0 is OOB for the three leaves. Row 1 is OOB for no tree.
        let mut oob = OobAggregate::new(2, 2);
        for leaf in &leaves {
            leaf.add_to(&leaf_probabilities, &mut oob.sums[0..2]);
            oob.counts[0] += 1;
        }

        // Make sure that the hard vote really disagrees with the soft vote.
        let class_0_votes = leaves.iter().filter(|l| l.class_index == 0).count();
        assert!(class_0_votes > leaves.len() - class_0_votes);

        let forest: BaseForest<f64, u32, DenseMatrix<f64>, Vec<u32>, ClassificationOutput> =
            BaseForest {
                trees: Some(vec![]),
                num_features: Some(1),
                oob_scores: Some(oob),
            };

        assert_eq!(predict_class_oob(&forest).unwrap(), vec![Some(1), None]);
    }

    /// Two OOB leaves with values 0.9 and 1.9. The mean 1.4 is computed in f64 and then
    /// converted to i32, which gives 1. A conversion of each leaf before the mean
    /// (0 + 1, integer division by 2) would give 0.
    #[test]
    fn oob_mean_for_integer_target_is_converted_after_averaging() {
        let oob = OobAggregate {
            sums: vec![0.9 + 1.9, 0.0],
            counts: vec![2, 0],
            width: 1,
        };
        let forest: BaseForest<f64, i32, DenseMatrix<f64>, Vec<i32>, f64> = BaseForest {
            trees: Some(vec![]),
            num_features: Some(1),
            oob_scores: Some(oob),
        };

        assert_eq!(predict_mean_oob(&forest).unwrap(), vec![Some(1), None]);
    }

    /// A row with OOB trees gets `None` when its mean does not fit in the target type.
    #[test]
    fn oob_mean_that_does_not_fit_target_type_is_none() {
        // Means: 300, -2 and 5. Only 5 fits in u8.
        let oob = OobAggregate {
            sums: vec![600.0, -4.0, 10.0],
            counts: vec![2, 2, 2],
            width: 1,
        };
        let forest: BaseForest<f64, u8, DenseMatrix<f64>, Vec<u8>, f64> = BaseForest {
            trees: Some(vec![]),
            num_features: Some(1),
            oob_scores: Some(oob),
        };

        assert_eq!(
            predict_mean_oob(&forest).unwrap(),
            vec![None, None, Some(5)]
        );
    }

    #[test]
    fn test_fit_on_empty_data_returns_error() {
        // 2 rows x 2 features — values are arbitrary; only the empty-row case is under test
        let full = DenseMatrix::from_2d_vec(&vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let empty = full.take(&[] as &[usize], 0);
        assert_eq!(empty.shape(), (0, 2));

        let y: Vec<f64> = vec![];
        let result = BaseForest::fit(
            &empty,
            &y,
            None,
            &MSECriterion,
            BaseForestParameters {
                max_depth: None,
                min_samples_leaf: 1,
                min_samples_split: 2,
                n_trees: 5,
                m: MaxFeatures::Sqrt,
                oob_score: false,
                seed: Some(0),
                bootstrap: true,
                splitter: crate::tree::base_tree::Splitter::Best,
            },
        );
        assert!(result.is_err());
        assert_eq!(result.err().unwrap().error(), FailedError::ParametersError);
    }

    #[test]
    fn test_fit_on_zero_features_returns_error() {
        // 2 rows x 2 features — values are arbitrary; only the zero-feature case is under test
        let full = DenseMatrix::from_2d_vec(&vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let no_features = full.take(&[] as &[usize], 1);
        assert_eq!(no_features.shape(), (2, 0));

        let y: Vec<f64> = vec![1.0, 2.0];
        let result = BaseForest::fit(
            &no_features,
            &y,
            None,
            &MSECriterion,
            BaseForestParameters {
                max_depth: None,
                min_samples_leaf: 1,
                min_samples_split: 2,
                n_trees: 5,
                m: MaxFeatures::Sqrt,
                oob_score: false,
                seed: Some(0),
                bootstrap: true,
                splitter: crate::tree::base_tree::Splitter::Best,
            },
        );
        assert!(result.is_err());
        assert_eq!(result.err().unwrap().error(), FailedError::ParametersError);
    }

    #[test]
    fn balance_property() {
        // Test the balance property on a random dataset
        // Fit random forest with bootstrapping = False.
        // The (weighted) average of predictions on the training data should equal the
        // weighted average of the actual targets of the training data
        let x: DenseMatrix<f64> = DenseMatrix::rand(1000, 10);
        let model_parameters = (0..=9).map(|x| x as f64).collect::<Vec<_>>();
        let y: Vec<f64> = model_parameters.xa(true, &x);

        let forest_parameters = BaseForestParameters {
            max_depth: None,
            min_samples_leaf: 1,
            min_samples_split: 2,
            n_trees: 5,
            m: MaxFeatures::Sqrt,
            oob_score: false,
            seed: Some(42),
            bootstrap: false,
            splitter: crate::tree::base_tree::Splitter::Best,
        };

        let forest = BaseForest::fit(&x, &y, None, &MSECriterion, forest_parameters.clone())
            .expect("Fit should work");
        let y_hat = predict_mean(&forest, &x).expect("Predict should work");
        assert!((y_hat.iter().sum::<f64>() - y.iter().sum::<f64>()).abs() < 1e-9);

        // Seeded RNG: the test gives the same result on each run
        let mut rng = get_rng_impl(Some(42));

        // Positive weights in [0.5, 2.0)
        let sample_weights: Vec<f64> = (0..1000).map(|_| rng.random_range(0.5..2.0)).collect();
        let forest = BaseForest::fit(
            &x,
            &y,
            Some(&sample_weights),
            &MSECriterion,
            forest_parameters.clone(),
        )
        .expect("Fit should work");
        let y_hat = predict_mean(&forest, &x).expect("Predict should work");

        let s: f64 = sample_weights.iter().sum();
        let normalized_weights = sample_weights.iter().map(|w| *w / s).collect::<Vec<_>>();

        let expected = y
            .iter()
            .zip(normalized_weights.iter())
            .map(|(&yi, &w)| yi * w)
            .sum::<f64>();
        let actual = y_hat
            .iter()
            .zip(normalized_weights.iter())
            .map(|(&yi, &w)| yi * w)
            .sum::<f64>();

        assert!((expected - actual).abs() < 1e-9);
    }

    #[test]
    fn bootstrap_samples_differ_between_trees() {
        // The data values are not important.
        let n_rows = 100;
        let x: DenseMatrix<f64> =
            DenseMatrix::from_iterator((0..2 * n_rows).map(|k| k as f64), n_rows, 2, 0);
        let y: Vec<f64> = (0..n_rows).map(|i| i as f64).collect();
        let sample_weights: Vec<f64> = (0..n_rows).map(|i| 1.0 + (i % 4) as f64).collect();

        for weights in [None, Some(sample_weights.as_slice())] {
            let params = BaseForestParameters {
                max_depth: Some(1),
                min_samples_leaf: 1,
                min_samples_split: 2,
                n_trees: 10,
                m: MaxFeatures::Sqrt,
                oob_score: true, // keep the OOB counts, so we can examine the bootstrap samples
                seed: Some(42),
                bootstrap: true,
                splitter: crate::tree::base_tree::Splitter::Best,
            };
            let n_trees = params.n_trees as u32;
            let regressor = BaseForest::fit(&x, &y, weights, &MSECriterion, params).unwrap();
            let counts = regressor.oob_counts().unwrap();
            assert_eq!(counts.len(), n_rows);

            // At least one tree has out-of-bag rows.
            assert!(
                counts.iter().any(|&c| c > 0),
                "no tree has out-of-bag rows (weights: {weights:?})"
            );
            // If all trees had the same bootstrap sample, each row would be out of bag
            // in 0 or in all trees.
            assert!(
                counts.iter().any(|&c| 0 < c && c < n_trees),
                "all trees have the same bootstrap sample (weights: {weights:?})"
            );
        }
    }

    #[test]
    fn successive_bootstrap_samples_are_different() {
        // `fit` draws the samples for all trees from one RNG. Each draw must be different.
        let n_rows = 100;
        let n_trees = 10;
        let sample_weights: Vec<f64> = (0..n_rows).map(|i| 1.0 + (i % 4) as f64).collect();
        let weighted = rand::distr::weighted::WeightedIndex::new(&sample_weights).unwrap();

        for dist in [None, Some(&weighted)] {
            let mut rng = get_rng_impl(Some(42));
            let samples: Vec<Vec<usize>> = (0..n_trees)
                .map(|_| {
                    BaseForest::<f64, f64, DenseMatrix<f64>, Vec<f64>, f64>::sample_with_replacement(
                        n_rows, &mut rng, dist,
                    )
                })
                .collect();

            for (t, in_bag) in samples.iter().enumerate() {
                assert_eq!(in_bag.iter().sum::<usize>(), n_rows);
                assert!(
                    in_bag.contains(&0),
                    "tree {t} has no out-of-bag rows (weighted: {})",
                    dist.is_some()
                );
                for (u, other) in samples.iter().enumerate().skip(t + 1) {
                    assert_ne!(
                        in_bag,
                        other,
                        "trees {t} and {u} have the same bootstrap sample (weighted: {})",
                        dist.is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn each_tree_gets_different_feature_sample() {
        // Without bootstrap, all trees get the same rows. With m = 1, each node uses one
        // random feature, thus the trees must be different. If all trees use the same seed,
        // all trees are equal. The Random splitter also uses this rng for the thresholds.

        // Create some data
        let n_rows = 30;
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(
            (0..4 * n_rows).map(|k| ((k * 7919) % 101) as f64),
            n_rows,
            4,
            0,
        );
        let y: Vec<f64> = (0..n_rows).map(|i| ((i * 31) % 17) as f64).collect();

        for splitter in [Splitter::Best, Splitter::Random] {
            let params = BaseForestParameters {
                max_depth: None,
                min_samples_leaf: 1,
                min_samples_split: 2,
                n_trees: 10,
                m: MaxFeatures::Count(1),
                oob_score: false,
                seed: Some(42),
                bootstrap: false,
                splitter,
            };
            let forest = BaseForest::fit(&x, &y, None, &MSECriterion, params).unwrap();
            let trees = forest.trees.unwrap();
            assert!(
                trees.iter().any(|tree| tree != &trees[0]),
                "all trees are equal (splitter: {splitter:?})"
            );
        }
    }

    #[test]
    fn fit_with_weights_predicts_approx_weighted_mean() {
        // 20 rows, 1 feature. Stumps (max_depth = 0): each tree predicts the
        // weighted mean of y over its bootstrap sample (which is also weighted)
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator((0..20).map(|i| i as f64), 20, 1, 0);
        let y: Vec<f64> = (0..20).map(|i| if i < 10 { 0.0 } else { 10.0 }).collect();
        // Rows with y = 10 have weight 9, rows with y = 0 have weight 1.
        let sample_weights: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 9.0 }).collect();

        let parameters = BaseForestParameters {
            max_depth: Some(0),
            min_samples_leaf: 1,
            min_samples_split: 2,
            n_trees: 10,
            m: MaxFeatures::Sqrt,
            oob_score: false,
            seed: Some(42),
            bootstrap: false, // No bootstrapping
            splitter: crate::tree::base_tree::Splitter::Best,
        };

        let forest = BaseForest::fit(
            &x,
            &y,
            Some(&sample_weights),
            &MSECriterion,
            parameters.clone(),
        )
        .expect("Fit should work");
        let y_hat = predict_mean(&forest, &x).expect("Predict should work");

        // weighted mean is (10.0 * 0 + 90*10) / 100 = 9
        for p in y_hat.iter() {
            assert!(
                (p - 9.0f64).abs() < 1e-9,
                "expected value very close to 9, got {p}"
            );
        }

        // Without weights, the predicted value should be close to 5
        let forest =
            BaseForest::fit(&x, &y, None, &MSECriterion, parameters).expect("Fit should work");
        let y_hat = predict_mean(&forest, &x).expect("Predict should work");

        for p in y_hat.iter() {
            assert!(
                (p - 5.0).abs() < 1e-9,
                "expected value very close to 5, got {p}"
            );
        }

        // Use bootstrapping
        let parameters = BaseForestParameters {
            max_depth: Some(0), // Match sibling test on RandomForestRegressor
            min_samples_leaf: 1,
            min_samples_split: 2,
            n_trees: 500, // Use more trees than before to smooth out randomness
            m: MaxFeatures::Sqrt,
            oob_score: false,
            seed: Some(42),
            bootstrap: true, // Use bootstrapping
            splitter: crate::tree::base_tree::Splitter::Best,
        };

        let forest = BaseForest::fit(
            &x,
            &y,
            Some(&sample_weights),
            &MSECriterion,
            parameters.clone(),
        )
        .expect("Fit should work");
        let y_hat = predict_mean(&forest, &x).expect("Predict should work");

        // with bootstrapping the weight should be close to 9, but not extremely close
        for p in y_hat.iter() {
            assert!(
                (p - 9.0).abs() < 0.1,
                "expected value reasonably close to 9, got {p}"
            );
        }

        // Without weights, the predicted value should be reasonably close to 5
        let forest =
            BaseForest::fit(&x, &y, None, &MSECriterion, parameters).expect("Fit should work");
        let y_hat = predict_mean(&forest, &x).expect("Predict should work");

        // The bootstrapping makes that we will not be very close to 5
        for p in y_hat.iter() {
            assert!(
                (p - 5.0).abs() < 0.1,
                "expected value reasonably close to 5, got {p}"
            );
        }
    }

    #[test]
    fn fit_twice_with_same_seed_gives_identical_forest() {
        // With bootstrap, m = 1 and the Random splitter, each random path is used:
        // bootstrap sample, feature selection and random thresholds.
        let n_rows = 30;
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(
            (0..4 * n_rows).map(|k| ((k * 7919) % 101) as f64),
            n_rows,
            4,
            0,
        );
        let y: Vec<f64> = (0..n_rows).map(|i| ((i * 31) % 17) as f64).collect();
        let sample_weights: Vec<f64> = (0..n_rows).map(|i| 1.0 + (i % 4) as f64).collect();

        for splitter in [Splitter::Best, Splitter::Random] {
            for weights in [None, Some(sample_weights.as_slice())] {
                let params = BaseForestParameters {
                    max_depth: None,
                    min_samples_leaf: 1,
                    min_samples_split: 2,
                    n_trees: 10,
                    m: MaxFeatures::Count(1),
                    oob_score: true,
                    seed: Some(42),
                    bootstrap: true,
                    splitter,
                };

                let forest_a = BaseForest::fit(&x, &y, weights, &MSECriterion, params.clone())
                    .expect("Fit should work");
                let forest_b = BaseForest::fit(&x, &y, weights, &MSECriterion, params.clone())
                    .expect("Fit should work");

                assert_eq!(
                    forest_a, forest_b,
                    "forests differ (splitter: {splitter:?}, weights: {weights:?})"
                );
                assert_eq!(
                    forest_a.oob_scores, forest_b.oob_scores,
                    "bootstrap samples differ (splitter: {splitter:?}, weights: {weights:?})"
                );
                assert_eq!(
                    predict_mean(&forest_a, &x).unwrap(),
                    predict_mean(&forest_b, &x).unwrap(),
                    "predictions differ (splitter: {splitter:?}, weights: {weights:?})"
                );

                // A different seed must give a different forest, else the check above is trivial
                let forest_c = BaseForest::fit(
                    &x,
                    &y,
                    weights,
                    &MSECriterion,
                    BaseForestParameters {
                        seed: Some(43),
                        ..params
                    },
                )
                .expect("Fit should work");
                assert_ne!(
                    forest_a, forest_c,
                    "seeds 42 and 43 give the same forest (splitter: {splitter:?}, weights: {weights:?})"
                );
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn nearby_seeds_do_not_share_tree_seeds() {
        let (x, y) = seed_test_data();

        for bootstrap in [false, true] {
            let params = BaseForestParameters {
                max_depth: None,
                min_samples_leaf: 1,
                min_samples_split: 2,
                n_trees: 10,
                m: MaxFeatures::Count(1),
                oob_score: false,
                seed: Some(42),
                bootstrap,
                splitter: Splitter::Random,
            };
            let fit = |seed: u64| {
                BaseForest::fit(
                    &x,
                    &y,
                    None,
                    &MSECriterion,
                    BaseForestParameters {
                        seed: Some(seed),
                        ..params.clone()
                    },
                )
                .expect("Fit should work")
            };

            let forest_42 = fit(42);
            let forest_42_again = fit(42);
            assert_eq!(forest_42, forest_42_again, "bootstrap: {bootstrap}");
            assert_eq!(
                predict_mean(&forest_42, &x).unwrap(),
                predict_mean(&forest_42_again, &x).unwrap(),
                "bootstrap: {bootstrap}"
            );

            let forest_43 = fit(43);
            for (i, tree_42) in forest_42.trees().iter().enumerate() {
                for (j, tree_43) in forest_43.trees().iter().enumerate() {
                    assert!(
                        tree_42 != tree_43,
                        "tree {i} (seed 42) is equal to tree {j} (seed 43), bootstrap: {bootstrap}"
                    );
                }
            }

            let trees = forest_42.trees();
            for i in 0..trees.len() {
                for j in (i + 1)..trees.len() {
                    assert!(
                        trees[i] != trees[j],
                        "trees {i} and {j} are equal, bootstrap: {bootstrap}"
                    );
                }
            }
        }
    }

    fn seed_test_data() -> (DenseMatrix<f64>, Vec<f64>) {
        let n_rows = 30;
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(
            (0..4 * n_rows).map(|k| ((k * 7919) % 101) as f64),
            n_rows,
            4,
            0,
        );
        let y: Vec<f64> = (0..n_rows).map(|i| ((i * 31) % 17) as f64).collect();
        (x, y)
    }

    fn fit_with_seed(
        x: &DenseMatrix<f64>,
        y: &Vec<f64>,
        seed: Option<u64>,
    ) -> BaseForest<f64, f64, DenseMatrix<f64>, Vec<f64>, f64> {
        let params = BaseForestParameters {
            max_depth: None,
            min_samples_leaf: 1,
            min_samples_split: 2,
            n_trees: 10,
            m: MaxFeatures::Count(1),
            oob_score: false,
            seed,
            bootstrap: true,
            splitter: Splitter::Random,
        };
        BaseForest::fit(x, y, None, &MSECriterion, params).expect("Fit should work")
    }

    /// Without std_rand (and without js), `None` uses the fixed fallback seed of
    /// `get_rng_impl`. Two fits must give the same forest, equal to the forest for `Some(0)`.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(not(any(feature = "std_rand", feature = "js")))]
    fn seed_none_is_deterministic_without_std_rand() {
        let (x, y) = seed_test_data();

        let first = fit_with_seed(&x, &y, None);
        let second = fit_with_seed(&x, &y, None);
        assert_eq!(first, second);
        assert_eq!(
            predict_mean(&first, &x).unwrap(),
            predict_mean(&second, &x).unwrap()
        );

        let with_seed_0 = fit_with_seed(&x, &y, Some(0));
        assert_eq!(first, with_seed_0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "std_rand")]
    fn seed_none_differs_between_fits_with_std_rand() {
        let (x, y) = seed_test_data();

        let first = fit_with_seed(&x, &y, None);
        let second = fit_with_seed(&x, &y, None);
        // Two random 64-bit seeds are equal with probability 2^-64, and two
        // different seeds give different forests (see nearby_seeds_do_not_share_tree_seeds).
        assert!(
            first != second,
            "two fits with seed None give the same forest"
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_returns_error_for_invalid_max_features() {
        let n_rows = 10;
        let n_features = 4;
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(
            (0..n_features * n_rows).map(|k| ((k * 7919) % 101) as f64),
            n_rows,
            n_features,
            0,
        );
        let y: Vec<f64> = (0..n_rows).map(|i| i as f64).collect();

        let invalid = [
            MaxFeatures::Count(0),
            MaxFeatures::Count(n_features + 1),
            MaxFeatures::Fraction(0.0),
            MaxFeatures::Fraction(-0.5),
            MaxFeatures::Fraction(1.5),
            MaxFeatures::Fraction(f64::NAN),
            MaxFeatures::Fraction(f64::INFINITY),
        ];

        for splitter in [Splitter::Best, Splitter::Random] {
            for m in invalid {
                let params = BaseForestParameters {
                    max_depth: None,
                    min_samples_leaf: 1,
                    min_samples_split: 2,
                    n_trees: 3,
                    m,
                    oob_score: false,
                    seed: Some(42),
                    bootstrap: true,
                    splitter,
                };
                let result = BaseForest::fit(&x, &y, None, &MSECriterion, params);
                let err = result.err().unwrap_or_else(|| {
                    panic!("fit must fail for m = {m:?} (splitter: {splitter:?})")
                });
                assert_eq!(
                    err.error(),
                    FailedError::ParametersError,
                    "m = {m:?} (splitter: {splitter:?})"
                );
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_accepts_boundary_max_features() {
        let n_rows = 10;
        let n_features = 4;
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(
            (0..n_features * n_rows).map(|k| ((k * 7919) % 101) as f64),
            n_rows,
            n_features,
            0,
        );
        let y: Vec<f64> = (0..n_rows).map(|i| i as f64).collect();

        let valid = [
            MaxFeatures::Sqrt,
            MaxFeatures::All,
            MaxFeatures::Count(1),
            MaxFeatures::Count(n_features),
            MaxFeatures::Fraction(1.0),
            MaxFeatures::Fraction(0.01),
        ];

        for m in valid {
            let params = BaseForestParameters {
                max_depth: None,
                min_samples_leaf: 1,
                min_samples_split: 2,
                n_trees: 3,
                m,
                oob_score: false,
                seed: Some(42),
                bootstrap: true,
                splitter: Splitter::Best,
            };
            let forest = BaseForest::fit(&x, &y, None, &MSECriterion, params)
                .unwrap_or_else(|e| panic!("fit must succeed for m = {m:?}: {e}"));
            assert_eq!(forest.trees.unwrap().len(), 3, "m = {m:?}");
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn equivalent_max_features_give_same_forest() {
        let n_rows = 10;
        let n_features = 4;
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(
            (0..n_features * n_rows).map(|k| ((k * 7919) % 101) as f64),
            n_rows,
            n_features,
            0,
        );
        let y: Vec<f64> = (0..n_rows).map(|i| i as f64).collect();
        let mut params = BaseForestParameters {
            max_depth: None,
            min_samples_leaf: 1,
            min_samples_split: 2,
            n_trees: 3,
            m: MaxFeatures::All,
            oob_score: false,
            seed: Some(42),
            bootstrap: true,
            splitter: Splitter::Best,
        };

        let forest_all =
            BaseForest::fit(&x, &y, None, &MSECriterion, params.clone()).expect("Fit should work");

        params.m = MaxFeatures::Fraction(1.0);

        let forest_fraction =
            BaseForest::fit(&x, &y, None, &MSECriterion, params.clone()).expect("Fit should work");

        params.m = MaxFeatures::Count(4);

        let forest_count =
            BaseForest::fit(&x, &y, None, &MSECriterion, params.clone()).expect("Fit should work");

        assert_eq!(
            forest_all, forest_count,
            "Forest fit by 'all' and 'count' is different"
        );
        assert_eq!(
            forest_all, forest_fraction,
            "Forest fit by 'all' and 'fraction' is different"
        );

        params.m = MaxFeatures::Sqrt;

        let forest_sqrt =
            BaseForest::fit(&x, &y, None, &MSECriterion, params.clone()).expect("Fit should work");

        params.m = MaxFeatures::Count(2);

        let forest_count_sqrt =
            BaseForest::fit(&x, &y, None, &MSECriterion, params.clone()).expect("Fit should work");

        assert_eq!(
            forest_sqrt, forest_count_sqrt,
            "Forest fit by 'sqrt' and 'count' is different"
        );
    }

    /// A tree with one leaf whose class distribution is `[p, 1 - p]`.
    /// One constant feature makes a split impossible; the weights set the class fractions.
    fn one_leaf_tree(
        p: f64,
    ) -> BaseTree<f64, usize, DenseMatrix<f64>, Vec<usize>, ClassificationOutput> {
        let x = DenseMatrix::from_2d_array(&[&[0.0], &[0.0]]).unwrap();
        let y: Vec<usize> = vec![0, 1];
        let params = BaseTreeParameters {
            max_depth: None,
            min_samples_leaf: 1,
            min_samples_split: 2,
            seed: Some(0),
            splitter: Splitter::Best,
        };
        BaseTree::fit_inner(&x, &y, Some(&[p, 1.0 - p]), &GiniCriterion::new(2), params).unwrap()
    }

    #[test]
    fn predict_class_uses_soft_voting() {
        // P(class 0) for each tree: 0.6, 0.6, 0.1.
        let forest = BaseForest {
            trees: Some(vec![
                one_leaf_tree(0.6),
                one_leaf_tree(0.6),
                one_leaf_tree(0.1),
            ]),
            num_features: Some(1),
            oob_scores: None,
        };
        let x = DenseMatrix::from_2d_array(&[&[0.0]]).unwrap();

        // Hard voting would give class 0: two of the three trees prefer it.
        let hard_votes_for_0 = forest
            .trees()
            .iter()
            .filter(|t| t.leaf_distribution_for_row(&x, 0, 2)[0] > 0.5)
            .count();
        assert_eq!(hard_votes_for_0, 2);

        // Soft voting: mean P(class 0) = 1.3 / 3 < 0.5, so class 1.
        let proba = predict_proba(&forest, &x, 2).unwrap();
        assert!((*proba.get((0, 0)) - 1.3 / 3.0).abs() < 1e-6);
        assert_eq!(predict_class(&forest, &x, 2).unwrap(), vec![1]);
    }
}

#[cfg(test)]
mod compensated_tests {
    use super::add_compensated;

    #[test]
    fn compensated_sum_keeps_the_low_bits() {
        let values = [1e16, 1.0, -1e16, 2.0];
        let naive: f64 = values.iter().sum();
        let mut sum = 0.0;
        let mut correction = 0.0;
        for value in values {
            add_compensated(&mut sum, &mut correction, value);
        }
        // The plain sum drops the 1.0 next to 1e16; the compensation keeps it.
        assert_eq!(naive, 2.0);
        assert_eq!(sum + correction, 3.0);
    }
}
