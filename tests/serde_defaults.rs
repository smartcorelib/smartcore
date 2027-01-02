//! Integration test: a parameter struct deserialized from `{}` equals `Default::default()` (#175).

#![cfg(feature = "serde")]

use serde::{Serialize, de::DeserializeOwned};

use smartcore::cluster::kmeans::{KMeansParameters, KMeansSearchParameters};
use smartcore::decomposition::lda::{LDAParameters, LDASearchParameters};
use smartcore::decomposition::pca::{PCAParameters, PCASearchParameters};
use smartcore::decomposition::svd::{SVDParameters, SVDSearchParameters};
use smartcore::ensemble::extra_trees_classifier::ExtraTreesClassifierParameters;
use smartcore::ensemble::extra_trees_regressor::ExtraTreesRegressorParameters;
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifierParameters, RandomForestClassifierSearchParameters,
};
use smartcore::ensemble::random_forest_regressor::{
    RandomForestRegressorParameters, RandomForestRegressorSearchParameters,
};
use smartcore::linear::elastic_net::{ElasticNetParameters, ElasticNetSearchParameters};
use smartcore::linear::huber_regression::HuberRegressorParameters;
use smartcore::linear::lasso::{LassoParameters, LassoSearchParameters};
use smartcore::linear::linear_regression::{
    LinearRegressionParameters, LinearRegressionSearchParameters,
};
use smartcore::linear::logistic_regression::{
    LogisticRegressionParameters, LogisticRegressionSearchParameters,
};
use smartcore::linear::ridge_regression::{
    RidgeRegressionParameters, RidgeRegressionSearchParameters,
};
use smartcore::naive_bayes::bernoulli::{BernoulliNBParameters, BernoulliNBSearchParameters};
use smartcore::naive_bayes::categorical::{CategoricalNBParameters, CategoricalNBSearchParameters};
use smartcore::naive_bayes::gaussian::{GaussianNBParameters, GaussianNBSearchParameters};
use smartcore::naive_bayes::multinomial::{MultinomialNBParameters, MultinomialNBSearchParameters};
use smartcore::preprocessing::numerical::StandardScalerParameters;
use smartcore::tree::decision_tree_classifier::{
    DecisionTreeClassifierParameters, DecisionTreeClassifierSearchParameters,
};
use smartcore::tree::decision_tree_regressor::{
    DecisionTreeRegressorParameters, DecisionTreeRegressorSearchParameters,
};
use smartcore::xgboost::xgb_regressor::XGRegressorParameters;

/// `{}` deserializes to the same value as `P::default()`, compared through JSON
/// because the parameter structs do not implement `PartialEq`.
fn assert_empty_is_default<P: Default + Serialize + DeserializeOwned>(name: &str) {
    let parsed: P =
        serde_json::from_str("{}").unwrap_or_else(|e| panic!("{name}: reading `{{}}` failed: {e}"));
    assert_eq!(
        serde_json::to_value(parsed).unwrap(),
        serde_json::to_value(P::default()).unwrap(),
        "{name}"
    );
}

#[cfg_attr(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[test]
fn empty_json_gives_default_parameters() {
    assert_empty_is_default::<KMeansParameters>("KMeansParameters");
    assert_empty_is_default::<KMeansSearchParameters>("KMeansSearchParameters");
    assert_empty_is_default::<LDAParameters>("LDAParameters");
    assert_empty_is_default::<LDASearchParameters>("LDASearchParameters");
    assert_empty_is_default::<PCAParameters>("PCAParameters");
    assert_empty_is_default::<PCASearchParameters>("PCASearchParameters");
    assert_empty_is_default::<SVDParameters>("SVDParameters");
    assert_empty_is_default::<SVDSearchParameters>("SVDSearchParameters");
    assert_empty_is_default::<ExtraTreesClassifierParameters>("ExtraTreesClassifierParameters");
    assert_empty_is_default::<ExtraTreesRegressorParameters>("ExtraTreesRegressorParameters");
    assert_empty_is_default::<RandomForestClassifierParameters>("RandomForestClassifierParameters");
    assert_empty_is_default::<RandomForestClassifierSearchParameters>(
        "RandomForestClassifierSearchParameters",
    );
    assert_empty_is_default::<RandomForestRegressorParameters>("RandomForestRegressorParameters");
    assert_empty_is_default::<RandomForestRegressorSearchParameters>(
        "RandomForestRegressorSearchParameters",
    );
    assert_empty_is_default::<ElasticNetParameters>("ElasticNetParameters");
    assert_empty_is_default::<ElasticNetSearchParameters>("ElasticNetSearchParameters");
    assert_empty_is_default::<LassoParameters>("LassoParameters");
    assert_empty_is_default::<LassoSearchParameters>("LassoSearchParameters");
    assert_empty_is_default::<LinearRegressionParameters>("LinearRegressionParameters");
    assert_empty_is_default::<LinearRegressionSearchParameters>("LinearRegressionSearchParameters");
    assert_empty_is_default::<HuberRegressorParameters<f64>>("HuberRegressorParameters");
    assert_empty_is_default::<LogisticRegressionParameters<f64>>("LogisticRegressionParameters");
    assert_empty_is_default::<LogisticRegressionSearchParameters<f64>>(
        "LogisticRegressionSearchParameters",
    );
    assert_empty_is_default::<RidgeRegressionParameters<f64>>("RidgeRegressionParameters");
    assert_empty_is_default::<RidgeRegressionSearchParameters<f64>>(
        "RidgeRegressionSearchParameters",
    );
    assert_empty_is_default::<BernoulliNBParameters<f64>>("BernoulliNBParameters");
    assert_empty_is_default::<BernoulliNBSearchParameters<f64>>("BernoulliNBSearchParameters");
    assert_empty_is_default::<CategoricalNBParameters>("CategoricalNBParameters");
    assert_empty_is_default::<CategoricalNBSearchParameters>("CategoricalNBSearchParameters");
    assert_empty_is_default::<GaussianNBParameters>("GaussianNBParameters");
    assert_empty_is_default::<GaussianNBSearchParameters>("GaussianNBSearchParameters");
    assert_empty_is_default::<MultinomialNBParameters>("MultinomialNBParameters");
    assert_empty_is_default::<MultinomialNBSearchParameters>("MultinomialNBSearchParameters");
    assert_empty_is_default::<DecisionTreeClassifierParameters>("DecisionTreeClassifierParameters");
    assert_empty_is_default::<DecisionTreeClassifierSearchParameters>(
        "DecisionTreeClassifierSearchParameters",
    );
    assert_empty_is_default::<DecisionTreeRegressorParameters>("DecisionTreeRegressorParameters");
    assert_empty_is_default::<DecisionTreeRegressorSearchParameters>(
        "DecisionTreeRegressorSearchParameters",
    );
    assert_empty_is_default::<StandardScalerParameters>("StandardScalerParameters");
    assert_empty_is_default::<XGRegressorParameters>("XGRegressorParameters");
}

/// The grid search defaults stay a one-element grid of the single-value
/// defaults, and `{}` still reads for a target type that is not a float.
#[cfg_attr(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[test]
fn logistic_search_defaults_mirror_the_single_defaults() {
    let single = LogisticRegressionParameters::<f64>::default();
    let search = LogisticRegressionSearchParameters::<f64>::default();
    assert_eq!(search.solver, vec![single.solver]);
    assert_eq!(search.alpha, vec![single.alpha]);

    let from_empty: LogisticRegressionSearchParameters<i32> = serde_json::from_str("{}").unwrap();
    assert_eq!(from_empty.alpha, vec![0]);
}

#[cfg_attr(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[test]
fn partial_json_keeps_given_fields() {
    let params: KMeansParameters = serde_json::from_str(r#"{"k": 5}"#).unwrap();
    assert_eq!(params.k, 5);
    assert_eq!(params.max_iter, KMeansParameters::default().max_iter);
}

/// A partial object keeps the field it gives and takes every other field from
/// `Default`, which is what struct-level `serde(default)` buys over per-field defaults.
#[cfg_attr(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[test]
fn partial_json_keeps_the_remaining_defaults() {
    let default = BernoulliNBParameters::<f64>::default();
    assert_eq!(default.alpha, 1.0);
    assert_eq!(default.priors, None);
    assert_eq!(default.binarize, Some(0.0));

    let params: BernoulliNBParameters<f64> = serde_json::from_str(r#"{"alpha": 2.0}"#).unwrap();
    assert_eq!(params.alpha, 2.0);
    assert_eq!(params.priors, default.priors);
    assert_eq!(params.binarize, default.binarize);
}

/// The loosened `Default` bounds reach a target type that is not a float, for the
/// single-value struct and the grid struct alike.
#[cfg_attr(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[test]
fn bernoulli_defaults_read_for_a_non_float_target() {
    let params: BernoulliNBParameters<i32> = serde_json::from_str("{}").unwrap();
    assert_eq!(params.alpha, 1.0);
    assert_eq!(params.priors, None);
    assert_eq!(params.binarize, Some(0));

    let search: BernoulliNBSearchParameters<i32> = serde_json::from_str("{}").unwrap();
    assert_eq!(search.alpha, vec![1.0]);
    assert_eq!(search.priors, vec![None]);
    assert_eq!(search.binarize, vec![Some(0)]);
}

/// Ridge fits an unpenalized intercept by default, which the removed
/// `serde(default = "default_fit_intercept")` used to spell out field by field.
#[cfg_attr(
    all(target_arch = "wasm32", not(target_os = "wasi")),
    wasm_bindgen_test::wasm_bindgen_test
)]
#[test]
fn ridge_fits_an_intercept_by_default() {
    assert!(RidgeRegressionParameters::<f64>::default().fit_intercept);

    let empty: RidgeRegressionParameters<f64> = serde_json::from_str("{}").unwrap();
    assert!(empty.fit_intercept);

    let partial: RidgeRegressionParameters<f64> =
        serde_json::from_str(r#"{"alpha": 2.0}"#).unwrap();
    assert_eq!(partial.alpha, 2.0);
    assert!(partial.fit_intercept);
}
