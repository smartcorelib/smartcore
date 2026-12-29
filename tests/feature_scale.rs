use smartcore::ensemble::random_forest_regressor::*;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::linear::{elastic_net::*, lasso::*, linear_regression::*};
use smartcore::numbers::{floatnum::FloatNumber, realnum::RealNumber};
use smartcore::tree::decision_tree_regressor::*;

fn check<T: FloatNumber + RealNumber>(
    name: &str,
    scales: &[f64],
    tolerance: f64,
    predict: impl Fn(&DenseMatrix<T>, &Vec<T>) -> Vec<T>,
) {
    // Avoid rows on split midpoints when a bootstrap sample omits a row.
    let rows = [
        -10.2, -8.1, -6.4, -4.3, -2.6, -1.2, 1.1, 2.3, 4.8, 6.7, 8.2, 10.9,
    ];
    let y = rows
        .iter()
        .enumerate()
        .map(|(i, x)| T::from_f64(x + (i % 3) as f64).unwrap())
        .collect();
    let run = |scale: f64| {
        let data = rows
            .iter()
            .enumerate()
            .map(|(i, x)| {
                vec![
                    T::from_f64(x * scale).unwrap(),
                    T::from_usize(i % 3).unwrap(),
                ]
            })
            .collect();
        predict(&DenseMatrix::from_2d_vec(&data).unwrap(), &y)
    };
    let reference = run(1.);
    assert_eq!(reference.len(), rows.len());
    for &scale in scales {
        let actual = run(scale);
        assert_eq!(actual.len(), reference.len());
        for (a, b) in actual.iter().zip(&reference) {
            assert!(
                (a.to_f64().unwrap() - b.to_f64().unwrap()).abs() <= tolerance,
                "{name} at {scale}: {a} vs {b}"
            );
        }
    }
}

fn regressors<T: FloatNumber + RealNumber>(tol: f64) {
    let scales = &[1e-8, 1e8];
    check::<T>("tree", scales, 0., |x, y| {
        DecisionTreeRegressor::fit(
            x,
            y,
            DecisionTreeRegressorParameters::default().with_seed(42),
        )
        .unwrap()
        .predict(x)
        .unwrap()
    });
    check::<T>("forest", scales, 0., |x, y| {
        RandomForestRegressor::fit(
            x,
            y,
            RandomForestRegressorParameters::default().with_seed(42),
        )
        .unwrap()
        .predict(x)
        .unwrap()
    });
    check::<T>("linear", scales, tol, |x, y| {
        LinearRegression::fit(
            x,
            y,
            LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR),
        )
        .unwrap()
        .predict(x)
        .unwrap()
    });
}

fn penalised<T: FloatNumber + RealNumber>(scales: &[f64], tol: f64) {
    let lasso = LassoParameters::default().with_normalize(true);
    let net = ElasticNetParameters::default().with_normalize(true);
    check::<T>("ElasticNet", scales, tol, |x, y| {
        ElasticNet::fit(x, y, net.clone())
            .unwrap()
            .predict(x)
            .unwrap()
    });
    check::<T>("Lasso", scales, tol, |x, y| {
        Lasso::fit(x, y, lasso.clone()).unwrap().predict(x).unwrap()
    });
    #[cfg(feature = "lazy-normalization")]
    {
        check::<T>("lazy Lasso", scales, tol, |x, y| {
            Lasso::fit(x, y, lasso.clone().with_lazy_normalization(true))
                .unwrap()
                .predict(x)
                .unwrap()
        });
        check::<T>("lazy ElasticNet", scales, tol, |x, y| {
            ElasticNet::fit(x, y, net.clone().with_lazy_normalization(true))
                .unwrap()
                .predict(x)
                .unwrap()
        });
    }
}

#[test]
fn reject_roundoff_only_variation() {
    let a = 0.1 + 0.2;
    let first = [0.3, a, 0.3, 0.3, a, a, 0.3, 0.3, a, 0.3, 0.3, 0.3];
    let rows: Vec<_> = first
        .iter()
        .enumerate()
        .map(|(i, &v)| vec![v, i as f64])
        .collect();
    let x = DenseMatrix::from_2d_vec(&rows).unwrap();
    let y: Vec<_> = (0..12).map(|i| (2 * i + i % 3) as f64).collect();
    let check = |lasso: LassoParameters, net: ElasticNetParameters| {
        for intercept in [true, false] {
            let err = Lasso::fit(&x, &y, lasso.clone().with_fit_intercept(intercept)).unwrap_err();
            assert!(err.to_string().contains("Cannot rescale constant column 0"));
        }
        let err = ElasticNet::fit(&x, &y, net).unwrap_err();
        assert!(err.to_string().contains("Cannot rescale constant column 0"));
    };
    check(Default::default(), Default::default());
    #[cfg(feature = "lazy-normalization")]
    check(
        LassoParameters::default().with_lazy_normalization(true),
        ElasticNetParameters::default().with_lazy_normalization(true),
    );
}

#[test]
fn scale_f32() {
    regressors::<f32>(1e-4);
}
#[test]
fn scale_f64() {
    regressors::<f64>(1e-10);
}
#[test]
fn normalised_f32() {
    penalised::<f32>(&[1e-8, 1e8], 1e-4);
}
#[test]
fn normalised_f64() {
    penalised::<f64>(&[1e-8, 1e8, 1e-18], 1e-10);
}
