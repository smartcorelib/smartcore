//! # Huber Regression
//!
//! [Linear regression](../linear_regression/index.html) and [ridge regression](../ridge_regression/index.html) minimize the squared error.
//! A small number of outliers in \\(y\\) can have a large effect on these estimates.
//! Huber regression uses a loss that is quadratic for small residuals and linear for large residuals.
//! Thus, outliers have less effect on the coefficients.
//!
//! The estimator minimizes this function over the coefficients \\(\beta\\), the intercept \\(\beta_0\\) and the scale \\(\sigma > 0\\):
//!
//! \\[\underset{\beta, \beta_0, \sigma}{minimize} \space \space \sum_{i=1}^n \left( \sigma + H_{\epsilon}\left(\frac{y_i - \beta_0 - \sum_{j=1}^p \beta_jx_{ij}}{\sigma}\right)\sigma \right) + \alpha \lVert \beta \rVert_2^2\\]
//!
//! where
//!
//! \\[H_{\epsilon}(z) = \begin{cases} z^2, & \text{if } |z| \leq \epsilon \\\\ 2\epsilon|z| - \epsilon^2, & \text{otherwise} \end{cases}\\]
//!
//! The parameter \\(\epsilon > 1\\) sets the limit between the quadratic and the linear part of the loss.
//! A smaller \\(\epsilon\\) makes the estimator more robust to outliers. The intercept \\(\beta_0\\) has no penalty.
//! The scale \\(\sigma\\) is estimated together with the coefficients, thus it is not necessary to change \\(\epsilon\\) when \\(y\\) is multiplied by a constant.
//!
//! `smartcore` uses [`LBFGS::optimize_bounded`](../../optimization/first_order/lbfgs/struct.LBFGS.html#method.optimize_bounded) to find the minimum.
//! A bound keeps \\(\sigma\\) above a small positive value, as in scikit-learn.
//! Before the optimization, \\(y\\) is centered and scaled, and the solution is transformed back. This does not change the solution.
//! This formulation is the same as `HuberRegressor` in scikit-learn.
//!
//! Unlike [ridge regression](../ridge_regression/index.html) with `normalize`, the estimator does not center or scale \\(X\\).
//! As in scikit-learn, scale the features of \\(X\\) when their values are large, because this makes the optimization converge faster.
//! Use [`HuberRegressor::converged`] and [`HuberRegressor::n_iter`] to check the optimization.
//!
//! Use [`HuberRegressor::fit_with_weights`] to give each sample a weight.
//!
//! Example:
//!
//! ```
//! use smartcore::linalg::basic::arrays::Array;
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::huber_regression::*;
//!
//! let x = DenseMatrix::from_2d_array(&[
//!               &[1.0], &[2.0], &[3.0], &[4.0], &[5.0],
//!               &[6.0], &[7.0], &[8.0], &[9.0], &[10.0],
//!          ]).unwrap();
//!
//! // y = 2x + 1 with small noise, and one outlier in the last sample
//! let y: Vec<f64> = vec![3.1, 4.9, 7.2, 8.8, 11.1, 12.9, 15.2, 16.8, 19.1, 60.0];
//!
//! let huber = HuberRegressor::fit(&x, &y, HuberRegressorParameters::default()).unwrap();
//! let y_hat = huber.predict(&x).unwrap();
//!
//! let slope: f64 = *huber.coefficients().get((0, 0));
//! assert!((slope - 2.0).abs() < 0.1);
//! assert!((y_hat[9] - 21.0).abs() < 0.5);
//! assert!(huber.outliers()[9]);
//! assert!(huber.converged());
//! ```
//!
//! ## References:
//!
//! * ["Robust Statistics", Huber P.J., Ronchetti E.M., 2nd edition, 2009](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470434697)
//! * ["A robust hybrid of lasso and ridge regression", Owen A.B., 2007](https://artowen.su.domains/reports/hhu.pdf)
//! * [scikit-learn `HuberRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html)
//!
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use core::cmp::Ordering;
use core::fmt::Debug;
use core::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{Predictor, SupervisedEstimator};
use crate::error::Failed;
use crate::linalg::basic::arrays::{Array1, Array2};
use crate::linear::sample_weight::{WeightedRows, conversion_error};
use crate::numbers::basenum::Number;
use crate::numbers::floatnum::FloatNumber;
use crate::numbers::realnum::RealNumber;
use crate::optimization::first_order::lbfgs::LBFGS;

/// Huber regression parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct HuberRegressorParameters<T: FloatNumber + RealNumber> {
    /// Limit between the quadratic and the linear part of the loss. Must be > 1.
    /// A smaller value makes the estimator more robust to outliers.
    pub epsilon: T,
    /// Strength of the L2 penalty on the coefficients. Must be >= 0.
    pub alpha: T,
    /// The maximum number of L-BFGS iterations.
    pub max_iter: usize,
    /// The optimization stops when the largest absolute value of the projected gradient is <= `tol`.
    pub tol: T,
    /// If false, force the intercept parameter (beta_0) to be zero.
    pub fit_intercept: bool,
}

/// Huber regressor
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
pub struct HuberRegressor<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> {
    coefficients: Option<X>,
    intercept: Option<TX>,
    scale: Option<TX>,
    outliers: Option<Vec<bool>>,
    n_iter: usize,
    converged: bool,
    _phantom_ty: PhantomData<TY>,
    _phantom_y: PhantomData<Y>,
}

impl<T: FloatNumber + RealNumber> HuberRegressorParameters<T> {
    /// Limit between the quadratic and the linear part of the loss. Must be > 1.
    pub fn with_epsilon(mut self, epsilon: T) -> Self {
        self.epsilon = epsilon;
        self
    }
    /// Regularization parameter.
    pub fn with_alpha(mut self, alpha: T) -> Self {
        self.alpha = alpha;
        self
    }
    /// The maximum number of iterations
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
    /// The tolerance for the optimization
    pub fn with_tol(mut self, tol: T) -> Self {
        self.tol = tol;
        self
    }
    /// If false, force the intercept parameter (beta_0) to be zero.
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

impl<T: FloatNumber + RealNumber> Default for HuberRegressorParameters<T> {
    fn default() -> Self {
        HuberRegressorParameters {
            epsilon: T::from_f64(1.35).unwrap(),
            alpha: T::from_f64(1e-4).unwrap(),
            max_iter: 100,
            tol: T::from_f64(1e-5).unwrap(),
            fit_intercept: true,
        }
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> PartialEq
    for HuberRegressor<TX, TY, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        let close = |a: &Option<TX>, b: &Option<TX>| match (a, b) {
            (Some(a), Some(b)) => (*a - *b).abs() <= TX::epsilon(),
            (None, None) => true,
            _ => false,
        };
        close(&self.intercept, &other.intercept)
            && close(&self.scale, &other.scale)
            && self.outliers == other.outliers
            && self.coefficients().shape() == other.coefficients().shape()
            && self
                .coefficients()
                .iterator(0)
                .zip(other.coefficients().iterator(0))
                .all(|(&a, &b)| (a - b).abs() <= TX::epsilon())
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>>
    SupervisedEstimator<X, Y, HuberRegressorParameters<TX>> for HuberRegressor<TX, TY, X, Y>
{
    fn new() -> Self {
        Self {
            coefficients: None,
            intercept: None,
            scale: None,
            outliers: None,
            n_iter: 0,
            converged: false,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        }
    }

    fn fit(x: &X, y: &Y, parameters: HuberRegressorParameters<TX>) -> Result<Self, Failed> {
        HuberRegressor::fit(x, y, parameters)
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> Predictor<X, Y>
    for HuberRegressor<TX, TY, X, Y>
{
    fn predict(&self, x: &X) -> Result<Y, Failed> {
        self.predict(x)
    }
}

/// Huber loss and its gradient. The parameter vector is
/// `[beta_1, ..., beta_p, beta_0, sigma]`.
struct HuberObjective<'a, T: FloatNumber + RealNumber, X: Array2<T>> {
    x: &'a X,
    y: &'a [T],
    /// One weight for each row of `x`.
    weights: &'a [T],
    /// The rows of `x` that are used in the fit.
    rows: &'a [usize],
    epsilon: T,
    alpha: T,
    fit_intercept: bool,
}

impl<T: FloatNumber + RealNumber, X: Array2<T>> HuberObjective<'_, T, X> {
    fn residual(&self, w: &[T], i: usize) -> T {
        let p = w.len() - 2;
        let mut r = self.y[i] - w[p];
        for (j, w_j) in w.iter().enumerate().take(p) {
            r -= *self.x.get((i, j)) * *w_j;
        }
        r
    }

    fn loss(&self, w: &[T]) -> T {
        let p = w.len() - 2;
        let sigma = w[p + 1];
        let mut loss = T::zero();
        for &i in self.rows {
            let r = self.residual(w, i);
            let h = if r.abs() > self.epsilon * sigma {
                <T as RealNumber>::two() * self.epsilon * r.abs()
                    - sigma * self.epsilon * self.epsilon
            } else {
                r * r / sigma
            };
            loss += self.weights[i] * h;
            loss += self.weights[i] * sigma;
        }
        for w_j in w.iter().take(p) {
            loss += self.alpha * *w_j * *w_j;
        }
        loss
    }

    fn gradient(&self, w: &[T], g: &mut [T]) {
        let p = w.len() - 2;
        let sigma = w[p + 1];
        let two = <T as RealNumber>::two();
        g.iter_mut().for_each(|g_j| *g_j = T::zero());
        for &i in self.rows {
            let r = self.residual(w, i);
            let weight = self.weights[i];
            // derivative of the loss for sample i with respect to its prediction
            let d = if r.abs() > self.epsilon * sigma {
                g[p + 1] += weight * (T::one() - self.epsilon * self.epsilon);
                -two * weight * self.epsilon * r.signum()
            } else {
                g[p + 1] += weight * (T::one() - r * r / (sigma * sigma));
                -two * weight * r / sigma
            };
            for (j, g_j) in g.iter_mut().enumerate().take(p) {
                *g_j += d * *self.x.get((i, j));
            }
            if self.fit_intercept {
                g[p] += d;
            }
        }
        for (g_j, &w_j) in g.iter_mut().zip(w.iter()).take(p) {
            *g_j += two * self.alpha * w_j;
        }
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>>
    HuberRegressor<TX, TY, X, Y>
{
    /// Fits Huber regression to your data.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    pub fn fit(
        x: &X,
        y: &Y,
        parameters: HuberRegressorParameters<TX>,
    ) -> Result<HuberRegressor<TX, TY, X, Y>, Failed> {
        Self::fit_rows(x, y, None, parameters)
    }

    /// Fits Huber regression to your data with one weight for each sample.
    ///
    /// The fit minimizes the function in the [module documentation](index.html), with the term of
    /// sample _i_ multiplied by its weight. The weights do not change the penalty on the coefficients.
    /// Thus, a row with weight 2 has the same effect as two equal rows with weight 1.
    /// This is the same as `HuberRegressor.fit(X, y, sample_weight)` in scikit-learn.
    ///
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `sample_weights` - _N_ weights, one for each row of `x`. The weights must be finite and non-negative, and their sum must be positive and finite.
    ///   They are `f64` for every type of `x`, as in the other linear models, and are converted to `TX` after they are scaled.
    ///   A row with weight 0 has no effect on the fit, and it can contain values that are not finite.
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    ///
    /// [`HuberRegressor::outliers`] has one value for each row of `x`, also for the rows with weight 0.
    ///
    /// # Errors
    /// Returns an error for invalid parameters or weights, for a number of rows in `x` that is not
    /// equal to the length of `y`, and for values that are not finite in a row with a positive weight.
    ///
    /// # Example
    ///
    /// ```
    /// use smartcore::linalg::basic::arrays::Array;
    /// use smartcore::linalg::basic::matrix::DenseMatrix;
    /// use smartcore::linear::huber_regression::*;
    ///
    /// // y = 2x + 1, but the last two samples come from a sensor that we do not trust
    /// let x = DenseMatrix::from_2d_array(&[
    ///     &[1.0], &[2.0], &[3.0], &[4.0], &[5.0], &[6.0],
    /// ]).unwrap();
    /// let y: Vec<f64> = vec![3.0, 5.0, 7.0, 9.0, 4.0, 4.0];
    /// let weights = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    ///
    /// let huber = HuberRegressor::fit_with_weights(
    ///     &x, &y, &weights, HuberRegressorParameters::default(),
    /// ).unwrap();
    ///
    /// let slope: f64 = *huber.coefficients().get((0, 0));
    /// assert!((slope - 2.0).abs() < 1e-3);
    /// ```
    pub fn fit_with_weights(
        x: &X,
        y: &Y,
        sample_weights: &[f64],
        parameters: HuberRegressorParameters<TX>,
    ) -> Result<HuberRegressor<TX, TY, X, Y>, Failed> {
        Self::fit_rows(x, y, Some(sample_weights), parameters)
    }

    /// Fits the model. `fit` and `fit_with_weights` use it. Without weights, each row has weight 1.
    fn fit_rows(
        x: &X,
        y: &Y,
        sample_weights: Option<&[f64]>,
        parameters: HuberRegressorParameters<TX>,
    ) -> Result<HuberRegressor<TX, TY, X, Y>, Failed> {
        let (n, p) = x.shape();

        if !parameters.epsilon.is_finite() || parameters.epsilon <= TX::one() {
            return Err(Failed::fit("epsilon should be finite and > 1"));
        }

        if !parameters.alpha.is_finite() || parameters.alpha < TX::zero() {
            return Err(Failed::fit("alpha should be finite and >= 0"));
        }

        if !parameters.tol.is_finite() || parameters.tol <= TX::zero() {
            return Err(Failed::fit("tol should be finite and > 0"));
        }

        if parameters.max_iter == 0 {
            return Err(Failed::fit("max_iter should be > 0"));
        }

        if n == 0 {
            return Err(Failed::fit("X should have at least one row"));
        }

        if y.shape() != n {
            return Err(Failed::fit("Number of rows in X should = len(y)"));
        }

        // Divide the weights and alpha by the mean weight of the rows in the fit. This divides the
        // loss by a constant, thus the solution is the same. This makes the stop criterion
        // independent of the units of the weights, and equal weights become 1. The weights are
        // first divided by the largest one: their sum is then at least 1, so a tiny mean weight
        // does not overflow.
        // Without weights, `fit` uses the same code with weight 1 for each row. The two vectors of
        // `n` values are small next to the work of each iteration.
        let (rows, weights, largest, scale) = match sample_weights {
            Some(sample_weights) => {
                let rows = WeightedRows::new(sample_weights, n)?;
                let largest = rows
                    .indices()
                    .iter()
                    .map(|&i| sample_weights[i])
                    .fold(0.0, f64::max);
                let sum: f64 = rows
                    .indices()
                    .iter()
                    .map(|&i| sample_weights[i] / largest)
                    .sum();
                let scale = rows.len() as f64 / sum;
                let weights: Vec<f64> = sample_weights
                    .iter()
                    .map(|&w_i| w_i / largest * scale)
                    .collect();
                (rows.indices().to_vec(), weights, largest, scale)
            }
            None => ((0..n).collect(), vec![1.0; n], 1.0, 1.0),
        };

        let alpha = parameters
            .alpha
            .to_f64()
            .and_then(|alpha| TX::from_f64(alpha / largest * scale))
            .ok_or_else(conversion_error)?;
        // with tiny weights, alpha divided by the mean weight can overflow; alpha 0 stays 0
        if !alpha.is_finite() {
            return Err(Failed::fit("The weighted regularization is not finite"));
        }

        if !rows
            .iter()
            .all(|&i| (0..p).all(|j| x.get((i, j)).is_finite()))
        {
            return Err(Failed::fit("X should contain only finite values"));
        }

        // A value that `TX` cannot hold becomes NaN: an error in a row of the fit, and no outlier
        // in a row with weight 0.
        let mut y: Vec<TX> = y
            .iterator(0)
            .map(|&v| TX::from(v).unwrap_or_else(TX::nan))
            .collect();

        if !rows.iter().all(|&i| y[i].is_finite()) {
            return Err(Failed::fit("y should contain only finite values"));
        }

        // Fit on y_scaled = (y - y_shift) / y_scale. With the penalty alpha * y_scale,
        // the loss is the original loss divided by y_scale at the transformed parameters,
        // thus the solution is the same. This makes the start point and the bound on
        // sigma independent of the units of y.
        let y_shift = if parameters.fit_intercept {
            // The values are finite, so the order is total. This is the weighted median. For an
            // even number of equal weights, it is the upper median.
            // Any shift gives the same solution, it only moves the start point.
            let mut sorted = rows.clone();
            sorted.sort_unstable_by(|&a, &b| y[a].partial_cmp(&y[b]).unwrap_or(Ordering::Equal));
            let half = rows.len() as f64 / 2.0;
            let mut sum = 0.0;
            let median = sorted.iter().position(|&i| {
                sum += weights[i];
                sum > half
            });
            y[sorted[median.unwrap_or(sorted.len() - 1)]]
        } else {
            TX::zero()
        };
        let weights = weights
            .iter()
            .map(|&w_i| TX::from_f64(w_i).ok_or_else(conversion_error))
            .collect::<Result<Vec<TX>, Failed>>()?;
        let mut y_scale = rows.iter().fold(TX::zero(), |acc, &i| {
            acc + weights[i] * (y[i] - y_shift).abs()
        }) / TX::from_usize(rows.len()).unwrap();
        if !(y_scale > TX::zero() && y_scale.is_finite()) {
            y_scale = TX::one();
        }
        y.iter_mut().for_each(|v| *v = (*v - y_shift) / y_scale);

        let objective = HuberObjective {
            x,
            y: &y,
            weights: &weights,
            rows: &rows,
            epsilon: parameters.epsilon,
            alpha: alpha * y_scale,
            fit_intercept: parameters.fit_intercept,
        };

        let f = |w: &Vec<TX>| -> TX { objective.loss(w) };
        let df = |g: &mut Vec<TX>, w: &Vec<TX>| objective.gradient(w, g);

        let mut w0 = vec![TX::zero(); p + 2];
        w0[p + 1] = TX::one();
        let mut lower = vec![TX::neg_infinity(); p + 2];
        lower[p + 1] = TX::epsilon() * TX::from_f64(10.0).unwrap();
        let upper = vec![TX::infinity(); p + 2];

        let optimizer = LBFGS {
            max_iter: parameters.max_iter,
            g_atol: parameters.tol.to_f64().unwrap(),
            // the default of scipy L-BFGS-B, but not less than 100 times the precision of TX
            f_reltol: (f64::EPSILON * 1e7).max(TX::epsilon().to_f64().unwrap() * 100.0),
            ..Default::default()
        };
        let result = optimizer.optimize_bounded(&f, &df, &w0, &lower, &upper);
        let w = result.x;

        // |r_i| > epsilon * sigma does not change when y is shifted and scaled
        let outliers = (0..n)
            .map(|i| objective.residual(&w, i).abs() > parameters.epsilon * w[p + 1])
            .collect();

        let intercept = if parameters.fit_intercept {
            w[p] * y_scale + y_shift
        } else {
            TX::zero()
        };

        Ok(HuberRegressor {
            coefficients: Some(X::from_iterator(
                w.iter().take(p).map(|&w_j| w_j * y_scale),
                p,
                1,
                0,
            )),
            intercept: Some(intercept),
            scale: Some(w[p + 1] * y_scale),
            outliers: Some(outliers),
            n_iter: result.iterations,
            converged: result.converged,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    /// Predict target values from `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict(&self, x: &X) -> Result<Y, Failed> {
        match (&self.coefficients, &self.intercept) {
            (Some(coefficients), Some(intercept)) => {
                let (nrows, _) = x.shape();
                let mut y_hat = x.matmul(coefficients);
                let bias = X::fill(nrows, 1, *intercept);
                y_hat.add_mut(&bias);
                Ok(Y::from_iterator(
                    y_hat.iterator(0).map(|&v| TY::from(v).unwrap()),
                    nrows,
                ))
            }
            (_, _) => Err(Failed::predict(
                "'fit' should be called before calling 'predict'",
            )),
        }
    }

    /// Get estimates regression coefficients
    pub fn coefficients(&self) -> &X {
        self.coefficients.as_ref().unwrap()
    }

    /// Get estimate of intercept
    pub fn intercept(&self) -> &TX {
        self.intercept.as_ref().unwrap()
    }

    /// Get estimate of the scale \\(\sigma\\)
    pub fn scale(&self) -> &TX {
        self.scale.as_ref().unwrap()
    }

    /// Get the training samples whose absolute residual is greater than `epsilon * scale`.
    /// There is one value for each row of `x`, also after [`HuberRegressor::fit_with_weights`].
    pub fn outliers(&self) -> &Vec<bool> {
        self.outliers.as_ref().unwrap()
    }

    /// Get the number of iterations of the optimization
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Return true if the optimizer met its stop criterion in `max_iter` iterations or less.
    /// Return false if the optimizer did `max_iter` iterations without convergence,
    /// or if the line search did not find a smaller loss.
    /// If it is false, increase `max_iter` or scale the features of `X`.
    pub fn converged(&self) -> bool {
        self.converged
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::{Array, MutArray};
    use crate::linalg::basic::matrix::DenseMatrix;

    fn data() -> (DenseMatrix<f64>, Vec<f64>) {
        let x = DenseMatrix::from_2d_array(&[
            &[6.3, 9.0],
            &[7.8, 2.3],
            &[3.0, 8.7],
            &[0.1, 8.2],
            &[8.0, 4.7],
            &[3.0, 2.8],
            &[2.5, 4.5],
            &[5.0, 5.5],
            &[10.0, 7.9],
            &[6.2, 9.9],
            &[2.2, 1.6],
            &[6.1, 0.4],
            &[0.4, 5.1],
            &[4.7, 9.2],
            &[6.3, 5.1],
            &[5.0, 2.5],
            &[0.1, 1.9],
            &[6.9, 2.0],
            &[3.7, 0.0],
            &[8.3, 1.5],
        ])
        .unwrap();
        // y = 3 + 2 * x1 - x2 + noise
        let y = vec![
            6.54, 16.36, 0.33, -5.61, 14.34, 6.88, 2.73, 7.93, 15.16, 5.18, 6.8, 15.18, -1.9, 3.24,
            10.79, 10.41, 1.64, 14.77, 10.73, 18.82,
        ];
        (x, y)
    }

    fn data_with_outliers() -> (DenseMatrix<f64>, Vec<f64>) {
        let (x, mut y) = data();
        y[3] += 40.0;
        y[11] -= 35.0;
        (x, y)
    }

    fn assert_fit(
        x: &DenseMatrix<f64>,
        y: &Vec<f64>,
        parameters: HuberRegressorParameters<f64>,
        coefficients: &[f64],
        intercept: f64,
        scale: f64,
    ) -> HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>> {
        let huber = HuberRegressor::fit(x, y, parameters).unwrap();
        for (j, c) in coefficients.iter().enumerate() {
            assert!((huber.coefficients().get((j, 0)) - c).abs() < 1e-4);
        }
        assert!((huber.intercept() - intercept).abs() < 1e-4);
        assert!((huber.scale() - scale).abs() < 1e-4);
        huber
    }

    fn outlier_indices(huber: &HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>>) -> Vec<usize> {
        huber
            .outliers()
            .iter()
            .enumerate()
            .filter_map(|(i, &o)| o.then_some(i))
            .collect()
    }

    // Expected values are from sklearn.linear_model.HuberRegressor
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_fit_predict() {
        let (x, y) = data();
        let huber = assert_fit(
            &x,
            &y,
            HuberRegressorParameters::default(),
            &[2.03279751, -1.0631766],
            3.23107159,
            0.26504086,
        );
        assert_eq!(outlier_indices(&huber), vec![5, 6, 7, 10, 12, 17]);

        let y_hat = huber.predict(&x).unwrap();
        assert!(crate::metrics::mean_absolute_error(&y_hat, &y) < 0.5);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_outliers() {
        let (x, y) = data_with_outliers();
        let huber = assert_fit(
            &x,
            &y,
            HuberRegressorParameters::default(),
            &[1.97197117, -1.02738418],
            3.41133471,
            0.22569726,
        );
        assert_eq!(outlier_indices(&huber), vec![3, 5, 6, 7, 10, 11, 12, 19]);

        let huber = assert_fit(
            &x,
            &y,
            HuberRegressorParameters::default().with_epsilon(2.0),
            &[1.96008429, -1.00295077],
            3.33149955,
            0.54409853,
        );
        assert_eq!(outlier_indices(&huber), vec![3, 11]);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_f32_matches_sklearn() {
        let (x, y) = data_with_outliers();
        let x = DenseMatrix::from_iterator(x.iterator(0).map(|&v| v as f32), 20, 2, 0);
        let y: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let huber = HuberRegressor::fit(&x, &y, Default::default()).unwrap();
        for (j, c) in [1.97197117, -1.02738418].iter().enumerate() {
            assert!((f64::from(*huber.coefficients().get((j, 0))) - c).abs() < 1e-3);
        }
        assert!((f64::from(*huber.intercept()) - 3.41133471).abs() < 1e-3);
        assert!((f64::from(*huber.scale()) - 0.22569726).abs() < 1e-3);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_no_intercept() {
        let (x, y) = data_with_outliers();
        let huber = assert_fit(
            &x,
            &y,
            HuberRegressorParameters::default().with_fit_intercept(false),
            &[2.26664468, -0.75137558],
            0.0,
            1.04708756,
        );
        assert_eq!(*huber.intercept(), 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_alpha() {
        let (x, y) = data_with_outliers();
        assert_fit(
            &x,
            &y,
            HuberRegressorParameters::default().with_alpha(1.0),
            &[1.96506639, -1.02455876],
            3.43583218,
            0.22852099,
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_shift_and_scale_y() {
        let (x, y) = data_with_outliers();
        // without the penalty, the solution scales with y
        let parameters = HuberRegressorParameters::default().with_alpha(0.0);
        let huber = HuberRegressor::fit(&x, &y, parameters.clone()).unwrap();
        for (factor, shift) in [(1e3_f64, 0.0_f64), (1e-6, 0.0), (1.0, 300.0), (1.0, 1e6)] {
            let y_new: Vec<f64> = y.iter().map(|v| v * factor + shift).collect();
            let huber_new = HuberRegressor::fit(&x, &y_new, parameters.clone()).unwrap();
            for j in 0..2 {
                let expected = huber.coefficients().get((j, 0)) * factor;
                assert!((huber_new.coefficients().get((j, 0)) - expected).abs() < 1e-4 * factor);
            }
            let expected = huber.intercept() * factor + shift;
            assert!((huber_new.intercept() - expected).abs() < 1e-4 * factor);
            assert!((huber_new.scale() - huber.scale() * factor).abs() < 1e-4 * factor);
            assert_eq!(huber_new.outliers(), huber.outliers());
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_perfect_fit() {
        let x = DenseMatrix::from_2d_array(&[
            &[1.0],
            &[2.0],
            &[3.0],
            &[4.0],
            &[5.0],
            &[6.0],
            &[7.0],
            &[8.0],
            &[9.0],
            &[10.0],
        ])
        .unwrap();
        let y: Vec<f64> = (1..=10).map(|v| 2.0 * v as f64 + 3.0).collect();
        let huber: HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>> =
            HuberRegressor::fit(&x, &y, Default::default()).unwrap();
        assert!((huber.coefficients().get((0, 0)) - 2.0).abs() < 1e-6);
        assert!((huber.intercept() - 3.0).abs() < 1e-6);
        assert!(*huber.scale() > 0.0 && *huber.scale() < 1e-6);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_large_epsilon_matches_ols() {
        use crate::linear::linear_regression::{LinearRegression, LinearRegressionParameters};

        let (x, y) = data();
        let huber = HuberRegressor::fit(
            &x,
            &y,
            HuberRegressorParameters::default()
                .with_epsilon(1e6)
                .with_alpha(0.0),
        )
        .unwrap();
        let ols = LinearRegression::fit(&x, &y, LinearRegressionParameters::default()).unwrap();
        for j in 0..2 {
            assert!(
                (huber.coefficients().get((j, 0)) - ols.coefficients().get((j, 0))).abs() < 1e-4
            );
        }
        assert!((huber.intercept() - ols.intercept()).abs() < 1e-4);
        assert!(huber.outliers().iter().all(|&o| !o));
    }

    /// One weight for each sample of `data`.
    fn sample_weights() -> Vec<f64> {
        let weights = [0.5, 2.0, 1.0, 3.0, 0.25, 1.5, 2.5, 1.0];
        (0..20).map(|i| weights[i % 8]).collect()
    }

    /// Asserts that the two models are the same, with a difference of at most `tol` in each value.
    fn assert_same_model(
        a: &HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>>,
        b: &HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>>,
        tol: f64,
    ) {
        for j in 0..2 {
            let (a, b) = (a.coefficients().get((j, 0)), b.coefficients().get((j, 0)));
            assert!((a - b).abs() <= tol, "coefficient {j}: {a} and {b}");
        }
        assert!((a.intercept() - b.intercept()).abs() <= tol);
        assert!((a.scale() - b.scale()).abs() <= tol);
    }

    // Expected values are from sklearn.linear_model.HuberRegressor with `sample_weight`:
    //
    //     import numpy as np
    //     from sklearn.linear_model import HuberRegressor
    //     X, y = ...  # the values of data_with_outliers()
    //     w = np.resize([0.5, 2.0, 1.0, 3.0, 0.25, 1.5, 2.5, 1.0], 20)
    //     for epsilon, alpha, fit_intercept in [(1.35, 1e-4, True), (1.35, 2.0, True),
    //                                          (1.1, 0.5, False), (2.0, 0.5, True)]:
    //         m = HuberRegressor(epsilon=epsilon, alpha=alpha, fit_intercept=fit_intercept,
    //                            tol=1e-8, max_iter=1000).fit(X, y, sample_weight=w)
    //         print(m.coef_, m.intercept_, m.scale_, np.flatnonzero(m.outliers_))
    //
    // The last digits are from the solution of the equations "gradient = 0" for the same outliers,
    // because the result of scikit-learn has an error of up to 4e-5 here.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_fit_with_weights_matches_sklearn() {
        let (x, y) = data_with_outliers();
        let weights = sample_weights();
        let default = HuberRegressorParameters::<f64>::default;
        let cases = [
            (
                default(),
                [1.90379706, -1.00349885],
                3.71180653,
                0.38623591,
                vec![3, 6, 11, 12, 19],
            ),
            (
                default().with_alpha(2.0),
                [1.88000839, -0.99365847],
                3.79292902,
                0.41775433,
                vec![3, 6, 11, 12, 19],
            ),
            (
                default()
                    .with_epsilon(1.1)
                    .with_alpha(0.5)
                    .with_fit_intercept(false),
                [2.32422034, -0.73604094],
                0.0,
                0.2316647,
                vec![0, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 19],
            ),
            (
                default().with_epsilon(2.0).with_alpha(0.5),
                [-0.50072254, 1.10017022],
                6.76415663,
                12.54918566,
                vec![],
            ),
        ];
        for (parameters, coefficients, intercept, scale, outliers) in cases {
            let parameters = parameters.with_tol(1e-8).with_max_iter(1000);
            let huber = HuberRegressor::fit_with_weights(&x, &y, &weights, parameters).unwrap();
            for (j, c) in coefficients.iter().enumerate() {
                assert!((huber.coefficients().get((j, 0)) - c).abs() < 1e-4);
            }
            assert!((huber.intercept() - intercept).abs() < 1e-4);
            assert!((huber.scale() - scale).abs() < 1e-4);
            assert_eq!(outlier_indices(&huber), outliers);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_integer_weights_equal_repeated_rows() {
        let (x, y) = data_with_outliers();
        // the counts include 0, which removes the row
        let counts: Vec<usize> = (0..20).map(|i| [1, 2, 0, 3, 1][i % 5]).collect();
        let weights: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        let rows: Vec<usize> = (0..20).flat_map(|i| vec![i; counts[i]]).collect();
        let x_repeated = DenseMatrix::from_iterator(
            rows.iter().flat_map(|&i| [*x.get((i, 0)), *x.get((i, 1))]),
            rows.len(),
            2,
            0,
        );
        let y_repeated: Vec<f64> = rows.iter().map(|&i| y[i]).collect();

        for fit_intercept in [true, false] {
            for alpha in [0.0, 1e-4, 2.0] {
                let parameters = HuberRegressorParameters::default()
                    .with_alpha(alpha)
                    .with_fit_intercept(fit_intercept)
                    .with_tol(1e-8)
                    .with_max_iter(1000);
                let weighted =
                    HuberRegressor::fit_with_weights(&x, &y, &weights, parameters.clone()).unwrap();
                let repeated = HuberRegressor::fit(&x_repeated, &y_repeated, parameters).unwrap();
                assert_same_model(&weighted, &repeated, 1e-4);
                for (k, &i) in rows.iter().enumerate() {
                    assert_eq!(weighted.outliers()[i], repeated.outliers()[k]);
                }
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_equal_weights_equal_fit() {
        let (x, y) = data_with_outliers();
        // With the weights c, the penalty c * alpha gives the same solution as `fit`. The fit
        // divides by the mean weight, thus the size of the weights does not change the optimization.
        for c in [1.0, 1024.0, 2f64.powi(-40)] {
            let parameters = HuberRegressorParameters::default().with_alpha(0.5);
            let unweighted = HuberRegressor::fit(&x, &y, parameters.clone()).unwrap();
            let weighted =
                HuberRegressor::fit_with_weights(&x, &y, &[c; 20], parameters.with_alpha(0.5 * c))
                    .unwrap();
            assert_same_model(&weighted, &unweighted, 1e-12);
            assert_eq!(weighted.n_iter(), unweighted.n_iter());
            assert_eq!(weighted.outliers(), unweighted.outliers());
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_ignores_rows_with_zero_weight() {
        let (x, y) = data_with_outliers();
        let mut weights = sample_weights();
        weights[3] = 0.0;
        weights[11] = 0.0;
        let kept: Vec<usize> = (0..20).filter(|&i| weights[i] > 0.0).collect();
        let x_kept = DenseMatrix::from_iterator(
            kept.iter().flat_map(|&i| [*x.get((i, 0)), *x.get((i, 1))]),
            18,
            2,
            0,
        );
        let y_kept: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
        let weights_kept: Vec<f64> = kept.iter().map(|&i| weights[i]).collect();
        let expected =
            HuberRegressor::fit_with_weights(&x_kept, &y_kept, &weights_kept, Default::default())
                .unwrap();

        // the values of these rows have no effect, also when they are not finite
        for value in [1e300, f64::NAN, f64::INFINITY] {
            let (mut x, mut y) = (x.clone(), y.clone());
            x.set((3, 0), value);
            y[3] = value;
            y[11] = value;
            let huber =
                HuberRegressor::fit_with_weights(&x, &y, &weights, Default::default()).unwrap();
            assert_same_model(&huber, &expected, 1e-12);
            assert_eq!(huber.outliers().len(), 20);
            for (k, &i) in kept.iter().enumerate() {
                assert_eq!(huber.outliers()[i], expected.outliers()[k]);
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_fit_with_weights_f32() {
        let (x, y) = data_with_outliers();
        let x = DenseMatrix::from_iterator(x.iterator(0).map(|&v| v as f32), 20, 2, 0);
        let y: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        // the sum of these weights is larger than `f32::MAX`
        for factor in [1.0, 1e38] {
            let weights: Vec<f64> = sample_weights().iter().map(|w| w * factor).collect();
            let parameters = HuberRegressorParameters::default().with_alpha(0.0);
            let huber = HuberRegressor::fit_with_weights(&x, &y, &weights, parameters).unwrap();
            for (j, c) in [1.903798, -1.003499].iter().enumerate() {
                assert!((f64::from(*huber.coefficients().get((j, 0))) - c).abs() < 1e-3);
            }
            assert!((f64::from(*huber.intercept()) - 3.711802).abs() < 1e-3);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_invalid_weights() {
        let (x, y) = data();
        let fit = |weights: &[f64]| {
            HuberRegressor::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_with_weights(
                &x,
                &y,
                weights,
                Default::default(),
            )
            .err()
            .unwrap()
        };
        assert_eq!(
            fit(&[1.0; 19]),
            Failed::fit("Number of sample weights must equal number of rows in x")
        );
        for value in [-1.0, f64::NAN, f64::INFINITY] {
            let mut weights = [1.0; 20];
            weights[4] = value;
            assert_eq!(
                fit(&weights),
                Failed::fit("Sample weights must be finite and non-negative")
            );
        }
        assert_eq!(
            fit(&[0.0; 20]),
            Failed::fit("Sum of sample weights must be positive")
        );
        // the sum is so small that alpha divided by the mean weight is not finite
        assert_eq!(
            fit(&[1e-315; 20]),
            Failed::fit("The weighted regularization is not finite")
        );
        // without regularization, the same tiny weights give the fit with weight 1
        let unregularized = HuberRegressorParameters::default().with_alpha(0.0);
        assert_eq!(
            HuberRegressor::fit_with_weights(&x, &y, &[1e-315; 20], unregularized.clone()),
            HuberRegressor::fit(&x, &y, unregularized)
        );

        // the rows with a positive weight must contain finite values
        let mut y_nan = y.clone();
        y_nan[0] = f64::NAN;
        assert_eq!(
            HuberRegressor::fit_with_weights(&x, &y_nan, &[1.0; 20], Default::default()).err(),
            Some(Failed::fit("y should contain only finite values"))
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_invalid_parameters() {
        let (x, y) = data();
        let fit = |parameters: HuberRegressorParameters<f64>| {
            HuberRegressor::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(&x, &y, parameters)
                .err()
                .unwrap()
        };
        for epsilon in [1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                fit(HuberRegressorParameters::default().with_epsilon(epsilon)),
                Failed::fit("epsilon should be finite and > 1")
            );
        }
        for alpha in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                fit(HuberRegressorParameters::default().with_alpha(alpha)),
                Failed::fit("alpha should be finite and >= 0")
            );
        }
        for tol in [0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                fit(HuberRegressorParameters::default().with_tol(tol)),
                Failed::fit("tol should be finite and > 0")
            );
        }
        assert_eq!(
            fit(HuberRegressorParameters::default().with_max_iter(0)),
            Failed::fit("max_iter should be > 0")
        );

        let fit_data = |x: &DenseMatrix<f64>, y: &Vec<f64>| {
            HuberRegressor::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(x, y, Default::default())
                .err()
                .unwrap()
        };
        assert_eq!(
            fit_data(&x, &y[..19].to_vec()),
            Failed::fit("Number of rows in X should = len(y)")
        );
        assert_eq!(
            fit_data(
                &DenseMatrix::from_iterator(std::iter::empty(), 0, 2, 0),
                &vec![]
            ),
            Failed::fit("X should have at least one row")
        );
        let mut x_nan = x.clone();
        x_nan.set((0, 0), f64::NAN);
        assert_eq!(
            fit_data(&x_nan, &y),
            Failed::fit("X should contain only finite values")
        );
        let mut y_inf = y.clone();
        y_inf[0] = f64::INFINITY;
        assert_eq!(
            fit_data(&x, &y_inf),
            Failed::fit("y should contain only finite values")
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_objective_not_worse_than_sklearn() {
        let (x, y) = data_with_outliers();
        let huber = HuberRegressor::fit(&x, &y, Default::default()).unwrap();
        let rows: Vec<usize> = (0..20).collect();
        let objective = HuberObjective {
            x: &x,
            y: &y,
            weights: &[1.0; 20],
            rows: &rows,
            epsilon: 1.35,
            alpha: 1e-4,
            fit_intercept: true,
        };
        let w = [
            *huber.coefficients().get((0, 0)),
            *huber.coefficients().get((1, 0)),
            *huber.intercept(),
            *huber.scale(),
        ];
        let w_sklearn = [1.97197117, -1.02738418, 3.41133471, 0.22569726];
        let loss_sklearn = objective.loss(&w_sklearn);
        assert!(objective.loss(&w) <= loss_sklearn + 1e-9 * loss_sklearn);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_more_features_than_samples() {
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 2.0, 0.5, 3.0, 1.5, 2.5],
            &[2.0, 0.5, 1.0, 1.0, 3.0, 0.5],
            &[0.5, 1.5, 2.5, 2.0, 0.5, 1.0],
            &[3.0, 1.0, 1.5, 0.5, 2.0, 3.0],
            &[1.5, 2.5, 3.0, 1.5, 1.0, 2.0],
        ])
        .unwrap();
        let y = vec![4.0, 2.5, 3.5, 6.0, 5.0];
        let huber = assert_fit(
            &x,
            &y,
            HuberRegressorParameters::default().with_alpha(10.0),
            &[
                0.21621223,
                0.14871091,
                0.14291992,
                -0.12745352,
                -0.10600472,
                0.4032418,
            ],
            3.01007313,
            0.39997329,
        );
        assert!(huber.converged());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_collinear_features() {
        let (x, y) = data_with_outliers();
        // the second column is two times the first column
        let x_collinear = DenseMatrix::from_iterator(
            (0..20).flat_map(|i| [*x.get((i, 0)), 2.0 * x.get((i, 0)), *x.get((i, 1))]),
            20,
            3,
            0,
        );
        let parameters = HuberRegressorParameters::default().with_alpha(0.0);
        let huber = HuberRegressor::fit(&x, &y, parameters.clone()).unwrap();
        let huber_collinear = HuberRegressor::fit(&x_collinear, &y, parameters).unwrap();
        assert!(huber_collinear.converged());

        let y_hat = huber.predict(&x).unwrap();
        let y_hat_collinear = huber_collinear.predict(&x_collinear).unwrap();
        for (a, b) in y_hat.iter().zip(y_hat_collinear.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        assert!((huber.scale() - huber_collinear.scale()).abs() < 1e-4);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_constant_y() {
        let (x, _) = data();
        let y = vec![5.0; 20];
        let huber = HuberRegressor::fit(&x, &y, Default::default()).unwrap();
        assert!(huber.converged());
        assert!(huber.coefficients().get((0, 0)).abs() < 1e-8);
        assert!(huber.coefficients().get((1, 0)).abs() < 1e-8);
        assert!((huber.intercept() - 5.0).abs() < 1e-8);
        assert!(*huber.scale() > 0.0 && *huber.scale() < 1e-8);
        assert!(huber.outliers().iter().all(|&o| !o));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn huber_max_iter() {
        let (x, y) = data_with_outliers();
        let huber =
            HuberRegressor::fit(&x, &y, HuberRegressorParameters::default().with_max_iter(1))
                .unwrap();
        assert!(!huber.converged());
        assert_eq!(huber.n_iter(), 1);

        let huber = HuberRegressor::fit(&x, &y, Default::default()).unwrap();
        assert!(huber.converged());
        assert!(huber.n_iter() > 1 && huber.n_iter() < 100);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn serde() {
        let (x, y) = data_with_outliers();

        let huber = HuberRegressor::fit(&x, &y, Default::default()).unwrap();

        let deserialized_huber: HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>> =
            postcard::from_bytes(&postcard::to_allocvec(&huber).unwrap()).unwrap();

        assert_eq!(huber, deserialized_huber);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_fit_should_not_panic() {
        let model: HuberRegressor<f64, f64, DenseMatrix<f64>, Vec<f64>> = HuberRegressor::new();
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let yhat = model.predict(&x);
        assert!(yhat.is_err());
        let msg = "'fit' should be called before calling 'predict'";
        assert_eq!(yhat.err(), Some(Failed::predict(msg)));
    }
}
