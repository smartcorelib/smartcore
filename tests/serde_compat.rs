#![cfg(feature = "serde")]
//! Compatibility tests for models serialized with smartcore 0.9.
//!
//! Each fixture under `tests/fixtures/serde_v0_9/` was produced by fitting the
//! model with smartcore 0.9.1 and serializing it with `serde_json`. Loading
//! these fixtures in CI catches unintentional serialization layout breaks.

use smartcore::api::Transformer;
use smartcore::cluster::kmeans::KMeans;
use smartcore::ensemble::random_forest_classifier::RandomForestClassifier;
use smartcore::linalg::basic::arrays::Array;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::linear::linear_regression::LinearRegression;
use smartcore::linear::logistic_regression::LogisticRegression;
use smartcore::linear::ridge_regression::RidgeRegression;
use smartcore::naive_bayes::gaussian::GaussianNB;
use smartcore::preprocessing::numerical::StandardScaler;
use smartcore::svm::svc::SVC;
use smartcore::svm::svr::SVR;
use smartcore::tree::decision_tree_classifier::DecisionTreeClassifier;
use smartcore::tree::decision_tree_regressor::DecisionTreeRegressor;

fn regression_x() -> DenseMatrix<f64> {
    DenseMatrix::from_2d_array(&[
        &[1.0, 2.0],
        &[2.0, 1.0],
        &[3.0, 4.0],
        &[4.0, 3.0],
        &[5.0, 6.0],
        &[6.0, 5.0],
    ])
    .unwrap()
}

fn classification_x() -> DenseMatrix<f64> {
    DenseMatrix::from_2d_array(&[
        &[0.0, 0.2],
        &[0.1, 0.0],
        &[0.2, 0.1],
        &[5.0, 5.2],
        &[5.1, 5.0],
        &[5.2, 5.1],
    ])
    .unwrap()
}

#[test]
fn load_v0_9_linear_regression() {
    let model: LinearRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/linear_regression.json")).unwrap();
    let preds = model.predict(&regression_x()).unwrap();
    let expected = [8.0, 7.0, 18.0, 17.0, 28.0, 27.0];
    for (actual, exp) in preds.iter().zip(expected.iter()) {
        assert!((actual - exp).abs() < 1e-6, "expected {exp}, got {actual}");
    }
}

#[test]
fn load_v0_9_ridge_regression() {
    let model: RidgeRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/ridge_regression.json")).unwrap();
    let preds = model.predict(&regression_x()).unwrap();
    let expected = [
        8.588_843_322_464_62,
        8.081_801_068_943_495,
        17.753_521_126_760_56,
        17.246_478_873_239_44,
        26.918_198_931_056_505,
        26.411_156_677_535_38,
    ];
    for (actual, exp) in preds.iter().zip(expected.iter()) {
        assert!((actual - exp).abs() < 1e-6, "expected {exp}, got {actual}");
    }
}

#[test]
fn load_v0_9_logistic_regression() {
    let model: LogisticRegression<f64, i32, DenseMatrix<f64>, Vec<i32>> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/logistic_regression.json")).unwrap();
    let preds = model.predict(&classification_x()).unwrap();
    assert_eq!(preds, vec![0, 0, 0, 1, 1, 1]);
}

#[test]
fn load_v0_9_decision_tree_classifier() {
    let model: DecisionTreeClassifier<f64, i32, DenseMatrix<f64>, Vec<i32>> = serde_json::from_str(
        include_str!("fixtures/serde_v0_9/decision_tree_classifier.json"),
    )
    .unwrap();
    let preds = model.predict(&classification_x()).unwrap();
    assert_eq!(preds, vec![0, 0, 0, 1, 1, 1]);
}

#[test]
fn load_v0_9_decision_tree_regressor() {
    let model: DecisionTreeRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>> = serde_json::from_str(
        include_str!("fixtures/serde_v0_9/decision_tree_regressor.json"),
    )
    .unwrap();
    let preds = model.predict(&regression_x()).unwrap();
    let expected = [8.0, 7.0, 18.0, 17.0, 28.0, 27.0];
    for (actual, exp) in preds.iter().zip(expected.iter()) {
        assert!((actual - exp).abs() < 1e-6, "expected {exp}, got {actual}");
    }
}

#[test]
fn load_v0_9_random_forest_classifier() {
    let model: RandomForestClassifier<f64, i32, DenseMatrix<f64>, Vec<i32>> = serde_json::from_str(
        include_str!("fixtures/serde_v0_9/random_forest_classifier.json"),
    )
    .unwrap();
    let preds = model.predict(&classification_x()).unwrap();
    assert_eq!(preds, vec![0, 0, 0, 1, 1, 1]);
}

#[test]
fn load_v0_9_gaussian_nb() {
    let model: GaussianNB<f64, u32, DenseMatrix<f64>, Vec<u32>> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/gaussian_nb.json")).unwrap();
    let preds = model.predict(&classification_x()).unwrap();
    assert_eq!(preds, vec![0u32, 0, 0, 1, 1, 1]);
}

#[test]
fn load_v0_9_standard_scaler() {
    let scaler: StandardScaler<f64> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/standard_scaler.json")).unwrap();
    let scaled = scaler.transform(&regression_x()).unwrap();
    assert_eq!(scaled.shape(), (6, 2));
    let expected = [
        [-1.4638501094227998, -0.8783100656536799],
        [-0.8783100656536799, -1.4638501094227998],
        [-0.29277002188455997, 0.29277002188455997],
        [0.29277002188455997, -0.29277002188455997],
        [0.8783100656536799, 1.4638501094227998],
        [1.4638501094227998, 0.8783100656536799],
    ];
    for (r, row) in expected.iter().enumerate() {
        for (c, want) in row.iter().enumerate() {
            let got = *scaled.get((r, c));
            assert!(
                (got - want).abs() < 1e-6,
                "scaled[{r}][{c}]: expected {want}, got {got}"
            );
        }
    }
}

#[test]
fn load_v0_9_kmeans() {
    let model: KMeans<f64, i32, DenseMatrix<f64>, Vec<i32>> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/kmeans.json")).unwrap();
    let labels = model.predict(&classification_x()).unwrap();
    assert_eq!(labels, vec![1, 1, 1, 0, 0, 0]);
}

#[test]
fn load_v0_9_svr() {
    let model: SVR<'_, f64, DenseMatrix<f64>, Vec<f64>> =
        serde_json::from_str(include_str!("fixtures/serde_v0_9/svr.json")).unwrap();
    let x = regression_x();
    let preds = model.predict(&x).unwrap();
    let expected = [8.09976, 7.10024, 17.93151, 17.06830, 27.89976, 26.89985];
    for (actual, exp) in preds.iter().zip(expected.iter()) {
        assert!((actual - exp).abs() < 1e-4, "expected {exp}, got {actual}");
    }
}

#[test]
fn v0_9_svc_was_saved_without_its_kernel() {
    let json = r#"{"classes":[0,1],"instances":[[1.0,2.0]],"w":[1.0],"b":0.0,"phantomdata":null}"#;
    let model: SVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>> = serde_json::from_str(json).unwrap();
    assert!(model.predict(&regression_x()).is_err());

    let fields = (
        Some((0, 1)),
        Some(vec![vec![1.0, 2.0]]),
        Some(vec![1.0]),
        Some(0.0),
    );
    let bytes = postcard::to_allocvec(&fields).unwrap();
    let model: Result<SVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>>, _> =
        postcard::from_bytes(&bytes);
    assert!(model.is_err());
}
