use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::linear::sgd_classifier::{SGDClassifier, SGDClassifierParameters, SGDLoss};

fn iris_binary() -> (DenseMatrix<f64>, Vec<i32>) {
    let x = DenseMatrix::from_2d_array(&[
        &[5.1, 3.5, 1.4, 0.2],
        &[4.9, 3.0, 1.4, 0.2],
        &[4.7, 3.2, 1.3, 0.2],
        &[4.6, 3.1, 1.5, 0.2],
        &[5.0, 3.6, 1.4, 0.2],
        &[5.4, 3.9, 1.7, 0.4],
        &[4.6, 3.4, 1.4, 0.3],
        &[5.0, 3.4, 1.5, 0.2],
        &[4.4, 2.9, 1.4, 0.2],
        &[4.9, 3.1, 1.5, 0.1],
        &[7.0, 3.2, 4.7, 1.4],
        &[6.4, 3.2, 4.5, 1.5],
        &[6.9, 3.1, 4.9, 1.5],
        &[5.5, 2.3, 4.0, 1.3],
        &[6.5, 2.8, 4.6, 1.5],
        &[5.7, 2.8, 4.5, 1.3],
        &[6.3, 3.3, 4.7, 1.6],
        &[4.9, 2.4, 3.3, 1.0],
        &[6.6, 2.9, 4.6, 1.3],
        &[5.2, 2.7, 3.9, 1.4],
    ])
    .unwrap();
    let y = vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    (x, y)
}

#[test]
fn sgd_classifier_binary_logloss() {
    let (x, y) = iris_binary();
    let clf = SGDClassifier::fit(
        &x,
        &y,
        SGDClassifierParameters::default()
            .with_loss(SGDLoss::LogLoss)
            .with_alpha(0.001)
            .with_learning_rate(0.05)
            .with_max_iter(300)
            .with_seed(42),
    )
    .unwrap();

    let y_hat = clf.predict(&x).unwrap();
    let correct = y.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
    assert!(
        correct as f64 / y.len() as f64 >= 0.95,
        "expected high accuracy, got {correct}/{}",
        y.len()
    );
}

#[test]
fn sgd_classifier_binary_hinge() {
    let (x, y) = iris_binary();
    let clf = SGDClassifier::fit(
        &x,
        &y,
        SGDClassifierParameters::default()
            .with_loss(SGDLoss::Hinge)
            .with_alpha(0.001)
            .with_learning_rate(0.01)
            .with_max_iter(500)
            .with_seed(7),
    )
    .unwrap();

    let y_hat = clf.predict(&x).unwrap();
    let correct = y.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
    assert!(
        correct as f64 / y.len() as f64 >= 0.9,
        "expected good accuracy, got {correct}/{}",
        y.len()
    );
}

#[test]
fn sgd_classifier_multiclass_logloss() {
    let x = DenseMatrix::from_2d_array(&[
        &[0.0, 0.0],
        &[0.2, 0.1],
        &[0.1, 0.2],
        &[0.0, 0.2],
        &[0.2, 0.0],
        &[5.0, 5.0],
        &[5.1, 4.9],
        &[4.9, 5.1],
        &[5.2, 5.0],
        &[5.0, 5.2],
        &[0.0, 5.0],
        &[0.1, 5.1],
        &[0.2, 4.9],
        &[0.0, 5.2],
        &[0.1, 4.8],
    ])
    .unwrap();
    let y: Vec<i32> = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2];

    let clf = SGDClassifier::fit(
        &x,
        &y,
        SGDClassifierParameters::default()
            .with_loss(SGDLoss::LogLoss)
            .with_alpha(0.0001)
            .with_learning_rate(0.05)
            .with_max_iter(500)
            .with_seed(13),
    )
    .unwrap();

    let y_hat = clf.predict(&x).unwrap();
    let correct = y.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
    assert!(
        correct == y.len(),
        "expected perfect accuracy on separable data, got {correct}/{}; y_hat={:?}",
        y.len(),
        y_hat
    );
}

#[test]
fn sgd_classifier_multiclass_hinge() {
    let x = DenseMatrix::from_2d_array(&[
        &[0.0, 0.0],
        &[0.2, 0.1],
        &[0.1, 0.2],
        &[0.0, 0.2],
        &[0.2, 0.0],
        &[5.0, 5.0],
        &[5.1, 4.9],
        &[4.9, 5.1],
        &[5.2, 5.0],
        &[5.0, 5.2],
        &[0.0, 5.0],
        &[0.1, 5.1],
        &[0.2, 4.9],
        &[0.0, 5.2],
        &[0.1, 4.8],
    ])
    .unwrap();
    let y: Vec<i32> = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2];

    let clf = SGDClassifier::fit(
        &x,
        &y,
        SGDClassifierParameters::default()
            .with_loss(SGDLoss::Hinge)
            .with_alpha(0.0001)
            .with_learning_rate(0.01)
            .with_max_iter(500)
            .with_seed(13),
    )
    .unwrap();

    let y_hat = clf.predict(&x).unwrap();
    let correct = y.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
    assert!(
        correct >= 13,
        "expected good accuracy on separable data, got {correct}/{}; y_hat={:?}",
        y.len(),
        y_hat
    );
}

#[test]
fn sgd_classifier_partial_fit() {
    let (x, y) = iris_binary();
    // split into two batches
    let x1 = DenseMatrix::from_2d_array(&[
        &[5.1, 3.5, 1.4, 0.2],
        &[4.9, 3.0, 1.4, 0.2],
        &[4.7, 3.2, 1.3, 0.2],
        &[4.6, 3.1, 1.5, 0.2],
        &[5.0, 3.6, 1.4, 0.2],
        &[7.0, 3.2, 4.7, 1.4],
        &[6.4, 3.2, 4.5, 1.5],
        &[6.9, 3.1, 4.9, 1.5],
        &[5.5, 2.3, 4.0, 1.3],
        &[6.5, 2.8, 4.6, 1.5],
    ])
    .unwrap();
    let y1 = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    let x2 = DenseMatrix::from_2d_array(&[
        &[5.4, 3.9, 1.7, 0.4],
        &[4.6, 3.4, 1.4, 0.3],
        &[5.0, 3.4, 1.5, 0.2],
        &[4.4, 2.9, 1.4, 0.2],
        &[4.9, 3.1, 1.5, 0.1],
        &[5.7, 2.8, 4.5, 1.3],
        &[6.3, 3.3, 4.7, 1.6],
        &[4.9, 2.4, 3.3, 1.0],
        &[6.6, 2.9, 4.6, 1.3],
        &[5.2, 2.7, 3.9, 1.4],
    ])
    .unwrap();
    let y2 = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    let params = SGDClassifierParameters::default()
        .with_loss(SGDLoss::LogLoss)
        .with_alpha(0.001)
        .with_learning_rate(0.05)
        .with_max_iter(200)
        .with_seed(42);

    let mut clf = SGDClassifier::fit(&x1, &y1, params.clone()).unwrap();
    clf.partial_fit(&x2, &y2, params).unwrap();

    let y_hat = clf.predict(&x).unwrap();
    let correct = y.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
    assert!(
        correct as f64 / y.len() as f64 >= 0.9,
        "expected good accuracy after partial_fit, got {correct}/{}",
        y.len()
    );
}

#[test]
fn sgd_classifier_seed_is_deterministic() {
    let (x, y) = iris_binary();
    let params = SGDClassifierParameters::default()
        .with_loss(SGDLoss::LogLoss)
        .with_alpha(0.001)
        .with_learning_rate(0.05)
        .with_max_iter(100)
        .with_seed(123);

    let a = SGDClassifier::fit(&x, &y, params.clone()).unwrap();
    let b = SGDClassifier::fit(&x, &y, params).unwrap();
    assert_eq!(a.predict(&x).unwrap(), b.predict(&x).unwrap());
}

#[test]
fn sgd_classifier_shape_mismatch() {
    let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
    let y = vec![0];
    let err = SGDClassifier::fit(&x, &y, Default::default())
        .err()
        .unwrap();
    assert!(err.to_string().contains("doesn't match"));
}

#[test]
fn sgd_classifier_partial_fit_from_new() {
    use smartcore::api::SupervisedEstimator;

    let x1 = DenseMatrix::from_2d_array(&[
        &[5.1, 3.5, 1.4, 0.2],
        &[4.9, 3.0, 1.4, 0.2],
        &[4.7, 3.2, 1.3, 0.2],
        &[4.6, 3.1, 1.5, 0.2],
        &[5.0, 3.6, 1.4, 0.2],
        &[7.0, 3.2, 4.7, 1.4],
        &[6.4, 3.2, 4.5, 1.5],
        &[6.9, 3.1, 4.9, 1.5],
        &[5.5, 2.3, 4.0, 1.3],
        &[6.5, 2.8, 4.6, 1.5],
    ])
    .unwrap();
    let y1 = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    let x2 = DenseMatrix::from_2d_array(&[
        &[5.4, 3.9, 1.7, 0.4],
        &[4.6, 3.4, 1.4, 0.3],
        &[5.0, 3.4, 1.5, 0.2],
        &[4.4, 2.9, 1.4, 0.2],
        &[4.9, 3.1, 1.5, 0.1],
        &[5.7, 2.8, 4.5, 1.3],
        &[6.3, 3.3, 4.7, 1.6],
        &[4.9, 2.4, 3.3, 1.0],
        &[6.6, 2.9, 4.6, 1.3],
        &[5.2, 2.7, 3.9, 1.4],
    ])
    .unwrap();
    let y2 = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    let params = SGDClassifierParameters::default()
        .with_loss(SGDLoss::LogLoss)
        .with_alpha(0.001)
        .with_learning_rate(0.05)
        .with_max_iter(200)
        .with_seed(42);

    let mut clf: SGDClassifier<f64, i32, DenseMatrix<f64>, Vec<i32>> = SGDClassifier::new();
    clf.partial_fit(&x1, &y1, params.clone()).unwrap();
    clf.partial_fit(&x2, &y2, params.clone()).unwrap();

    let y_hat = clf.predict(&x1).unwrap();
    let correct = y1.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
    assert!(
        correct as f64 / y1.len() as f64 >= 0.8,
        "expected good accuracy after partial_fit from new, got {correct}/{}",
        y1.len()
    );

    let bad_features = DenseMatrix::from_2d_array(&[&[1.0, 2.0, 3.0]]).unwrap();
    let err = clf
        .partial_fit(&bad_features, &vec![0], params.clone())
        .err()
        .unwrap();
    assert!(err.to_string().contains("doesn't match"));

    let unknown_label = DenseMatrix::from_2d_array(&[&[5.0, 3.4, 1.5, 0.2]]).unwrap();
    let err = clf
        .partial_fit(&unknown_label, &vec![2], params)
        .err()
        .unwrap();
    assert!(err.to_string().contains("unknown class label"));
}

#[cfg(feature = "serde")]
#[test]
fn sgd_classifier_serde_roundtrip() {
    let (x, y) = iris_binary();
    let clf = SGDClassifier::fit(
        &x,
        &y,
        SGDClassifierParameters::default()
            .with_loss(SGDLoss::LogLoss)
            .with_alpha(0.001)
            .with_learning_rate(0.05)
            .with_max_iter(100)
            .with_seed(42),
    )
    .unwrap();

    let json = serde_json::to_string(&clf).unwrap();
    let restored: SGDClassifier<f64, i32, DenseMatrix<f64>, Vec<i32>> =
        serde_json::from_str(&json).unwrap();
    assert_eq!(clf.classes(), restored.classes());
    assert_eq!(clf.predict(&x).unwrap(), restored.predict(&x).unwrap());
}

#[test]
fn sgd_classifier_failed_partial_fit_leaves_unfitted() {
    use smartcore::api::SupervisedEstimator;

    let x = DenseMatrix::from_2d_array(&[
        &[5.1, 3.5, 1.4, 0.2],
        &[4.9, 3.0, 1.4, 0.2],
        &[7.0, 3.2, 4.7, 1.4],
        &[6.4, 3.2, 4.5, 1.5],
    ])
    .unwrap();
    let y = vec![0, 0, 1, 1];

    let mut clf: SGDClassifier<f64, i32, DenseMatrix<f64>, Vec<i32>> = SGDClassifier::new();
    let params = SGDClassifierParameters::default()
        .with_learning_rate(1e200)
        .with_max_iter(1);

    let result = clf.partial_fit(&x, &y, params);
    assert!(result.is_err(), "expected training to fail");

    let prediction = clf.predict(&x);
    assert!(
        prediction.is_err(),
        "a failed fit must not leave the model fitted"
    );
    assert!(
        prediction.unwrap_err().to_string().contains("fit"),
        "predict should report that fit is required"
    );
}
