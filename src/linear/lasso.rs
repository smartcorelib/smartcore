//! # Lasso
//!
//! [Linear regression](../linear_regression/index.html) is the standard algorithm for predicting a quantitative response \\(y\\) on the basis of a linear combination of explanatory variables \\(X\\)
//! that assumes that there is approximately a linear relationship between \\(X\\) and \\(y\\).
//! Lasso is an extension to linear regression that adds L1 regularization term to the loss function during training.
//!
//! Similar to [ridge regression](../ridge_regression/index.html), the lasso shrinks the coefficient estimates towards zero when. However, in the case of the lasso, the l1 penalty has the effect of
//! forcing some of the coefficient estimates to be exactly equal to zero when the tuning parameter \\(\alpha\\) is sufficiently large.
//!
//! Lasso coefficient estimates solve the problem:
//!
//! \\[\underset{\beta}{minimize} \space \space \frac{1}{n} \sum_{i=1}^n \left( y_i - \beta_0 - \sum_{j=1}^p \beta_jx_{ij} \right)^2 + \alpha \sum_{j=1}^p \lVert \beta_j \rVert_1\\]
//!
//! This problem is solved with an interior-point method that is comparable to coordinate descent in solving large problems with modest accuracy,
//! but is able to solve them with high accuracy with relatively small additional computational cost.
//!
//! ## References:
//!
//! * ["An Introduction to Statistical Learning", James G., Witten D., Hastie T., Tibshirani R., 6.2. Shrinkage Methods](http://faculty.marshall.usc.edu/gareth-james/ISL/)
//! * ["An Interior-Point Method for Large-Scale l1-Regularized Least Squares",  K. Koh, M. Lustig, S. Boyd, D. Gorinevsky](https://web.stanford.edu/~boyd/papers/pdf/l1_ls.pdf)
//! * [Simple Matlab Solver for l1-regularized Least Squares Problems](https://web.stanford.edu/~boyd/l1_ls/)
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use std::fmt::Debug;
use std::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{Predictor, SupervisedEstimator};
use crate::error::Failed;
use crate::linalg::basic::arrays::{Array1, Array2, ArrayView1};
use crate::linear::lasso_optimizer::InteriorPointOptimizer;
#[cfg(feature = "lazy-normalization")]
use crate::linear::lazy_normalization::LazyDesign;
use crate::linear::sample_weight::{WeightedRows, checked_from_iterator, conversion_error};
use crate::numbers::basenum::Number;
use crate::numbers::floatnum::FloatNumber;
use crate::numbers::realnum::RealNumber;

/// Lasso regression parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
#[must_use]
pub struct LassoParameters {
    #[cfg(feature = "lazy-normalization")]
    #[cfg_attr(feature = "serde", serde(default))]
    /// Borrow the design matrix instead of storing its normalized values.
    /// This reduces memory use but can increase fit time. The default is false.
    /// This option does not change whether normalization is applied.
    pub lazy_normalization: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    /// Controls the strength of the penalty to the loss function.
    pub alpha: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    /// If true, scale each regressor by its standard deviation before regression.
    /// Center each regressor only when `fit_intercept` is true.
    pub normalize: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The tolerance for the optimization
    pub tol: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The maximum number of iterations
    pub max_iter: usize,
    #[cfg_attr(feature = "serde", serde(default))]
    /// If false, force the intercept parameter (beta_0) to be zero.
    pub fit_intercept: bool,
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
/// Lasso regressor
pub struct Lasso<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> {
    coefficients: Option<X>,
    intercept: Option<TX>,
    _phantom_ty: PhantomData<TY>,
    _phantom_y: PhantomData<Y>,
}

impl LassoParameters {
    /// Select lazy matrix operations. Requires the `lazy-normalization` feature.
    /// This reduces memory use but can increase fit time.
    ///
    /// ```
    /// # #[cfg(feature = "lazy-normalization")]
    /// # {
    /// use smartcore::linear::lasso::LassoParameters;
    ///
    /// let parameters = LassoParameters::default().with_lazy_normalization(true);
    /// assert!(parameters.lazy_normalization);
    /// # }
    /// ```
    #[cfg(feature = "lazy-normalization")]
    pub fn with_lazy_normalization(mut self, lazy_normalization: bool) -> Self {
        self.lazy_normalization = lazy_normalization;
        self
    }

    /// Regularization parameter.
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }
    /// If true, scale each regressor by its standard deviation before regression.
    /// Center each regressor only when `fit_intercept` is true.
    pub fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }
    /// The tolerance for the optimization
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
    /// The maximum number of iterations
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// If false, force the intercept parameter (beta_0) to be zero.
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

impl Default for LassoParameters {
    fn default() -> Self {
        LassoParameters {
            #[cfg(feature = "lazy-normalization")]
            lazy_normalization: false,
            alpha: 1f64,
            normalize: true,
            tol: 1e-4,
            max_iter: 1000,
            fit_intercept: true,
        }
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> PartialEq
    for Lasso<TX, TY, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.intercept == other.intercept
            && self.coefficients().shape() == other.coefficients().shape()
            && self
                .coefficients()
                .iterator(0)
                .zip(other.coefficients().iterator(0))
                .all(|(&a, &b)| (a - b).abs() <= TX::epsilon())
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>>
    SupervisedEstimator<X, Y, LassoParameters> for Lasso<TX, TY, X, Y>
{
    fn new() -> Self {
        Self {
            coefficients: None,
            intercept: None,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        }
    }

    fn fit(x: &X, y: &Y, parameters: LassoParameters) -> Result<Self, Failed> {
        Lasso::fit(x, y, parameters)
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> Predictor<X, Y>
    for Lasso<TX, TY, X, Y>
{
    fn predict(&self, x: &X) -> Result<Y, Failed> {
        self.predict(x)
    }
}

/// Lasso grid search parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
#[must_use]
pub struct LassoSearchParameters {
    #[cfg(feature = "lazy-normalization")]
    #[cfg_attr(feature = "serde", serde(default))]
    /// Borrow the design matrix instead of storing its normalized values.
    /// This reduces memory use but can increase fit time. The default is false.
    /// This setting applies to all parameter combinations in the search.
    /// This option does not change whether normalization is applied.
    pub lazy_normalization: bool,
    #[cfg_attr(feature = "serde", serde(default))]
    /// Controls the strength of the penalty to the loss function.
    pub alpha: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    /// If true the regressors X will be normalized before regression
    /// by subtracting the mean and dividing by the standard deviation.
    pub normalize: Vec<bool>,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The tolerance for the optimization
    pub tol: Vec<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    /// The maximum number of iterations
    pub max_iter: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(default))]
    /// If false, force the intercept parameter (beta_0) to be zero.
    pub fit_intercept: Vec<bool>,
}

/// Lasso grid search iterator
pub struct LassoSearchParametersIterator {
    lasso_search_parameters: LassoSearchParameters,
    current_alpha: usize,
    current_normalize: usize,
    current_tol: usize,
    current_max_iter: usize,
    current_fit_intercept: usize,
}

impl IntoIterator for LassoSearchParameters {
    type Item = LassoParameters;
    type IntoIter = LassoSearchParametersIterator;

    fn into_iter(self) -> Self::IntoIter {
        LassoSearchParametersIterator {
            lasso_search_parameters: self,
            current_alpha: 0,
            current_normalize: 0,
            current_tol: 0,
            current_max_iter: 0,
            current_fit_intercept: 0,
        }
    }
}

impl Iterator for LassoSearchParametersIterator {
    type Item = LassoParameters;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_alpha == self.lasso_search_parameters.alpha.len()
            && self.current_normalize == self.lasso_search_parameters.normalize.len()
            && self.current_tol == self.lasso_search_parameters.tol.len()
            && self.current_max_iter == self.lasso_search_parameters.max_iter.len()
            && self.current_fit_intercept == self.lasso_search_parameters.fit_intercept.len()
        {
            return None;
        }

        let next = LassoParameters {
            #[cfg(feature = "lazy-normalization")]
            lazy_normalization: self.lasso_search_parameters.lazy_normalization,
            alpha: self.lasso_search_parameters.alpha[self.current_alpha],
            normalize: self.lasso_search_parameters.normalize[self.current_normalize],
            tol: self.lasso_search_parameters.tol[self.current_tol],
            max_iter: self.lasso_search_parameters.max_iter[self.current_max_iter],
            fit_intercept: self.lasso_search_parameters.fit_intercept[self.current_fit_intercept],
        };

        if self.current_alpha + 1 < self.lasso_search_parameters.alpha.len() {
            self.current_alpha += 1;
        } else if self.current_normalize + 1 < self.lasso_search_parameters.normalize.len() {
            self.current_alpha = 0;
            self.current_normalize += 1;
        } else if self.current_tol + 1 < self.lasso_search_parameters.tol.len() {
            self.current_alpha = 0;
            self.current_normalize = 0;
            self.current_tol += 1;
        } else if self.current_max_iter + 1 < self.lasso_search_parameters.max_iter.len() {
            self.current_alpha = 0;
            self.current_normalize = 0;
            self.current_tol = 0;
            self.current_max_iter += 1;
        } else if self.current_fit_intercept + 1 < self.lasso_search_parameters.fit_intercept.len()
        {
            self.current_alpha = 0;
            self.current_normalize = 0;
            self.current_tol = 0;
            self.current_max_iter = 0;
            self.current_fit_intercept += 1;
        } else {
            self.current_alpha += 1;
            self.current_normalize += 1;
            self.current_tol += 1;
            self.current_max_iter += 1;
            self.current_fit_intercept += 1;
        }

        Some(next)
    }
}

impl Default for LassoSearchParameters {
    fn default() -> Self {
        let default_params = LassoParameters::default();

        LassoSearchParameters {
            #[cfg(feature = "lazy-normalization")]
            lazy_normalization: false,
            alpha: vec![default_params.alpha],
            normalize: vec![default_params.normalize],
            tol: vec![default_params.tol],
            max_iter: vec![default_params.max_iter],
            fit_intercept: vec![default_params.fit_intercept],
        }
    }
}

impl<TX: FloatNumber + RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>> Lasso<TX, TY, X, Y> {
    /// Fits Lasso regression to your data.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    pub fn fit(x: &X, y: &Y, parameters: LassoParameters) -> Result<Lasso<TX, TY, X, Y>, Failed> {
        let (n, p) = x.shape();

        if n < p {
            return Err(Failed::fit(
                "Number of rows in X should be >= number of columns in X",
            ));
        }

        if parameters.alpha < 0f64 {
            return Err(Failed::fit("alpha should be >= 0"));
        }

        if parameters.tol <= 0f64 {
            return Err(Failed::fit("tol should be > 0"));
        }

        if parameters.max_iter == 0 {
            return Err(Failed::fit("max_iter should be > 0"));
        }

        if y.shape() != n {
            return Err(Failed::fit("Number of rows in X should = len(y)"));
        }

        let y: Vec<TX> = y.iterator(0).map(|&v| TX::from(v).unwrap()).collect();

        let l1_reg = TX::from_f64(parameters.alpha * n as f64).unwrap();

        #[cfg(feature = "lazy-normalization")]
        let (w, b) = if parameters.lazy_normalization {
            Self::fit_lazy_coefficients(x, &y, &parameters, l1_reg)?
        } else {
            Self::fit_eager_coefficients(x, &y, &parameters, l1_reg)?
        };
        #[cfg(not(feature = "lazy-normalization"))]
        let (w, b) = Self::fit_eager_coefficients(x, &y, &parameters, l1_reg)?;

        Ok(Lasso {
            intercept: b,
            coefficients: Some(w),
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    /// Fits Lasso regression with one non-negative weight for each sample.
    ///
    /// The fit minimizes the weighted sum of squared errors plus the L1 penalty, with the penalty
    /// scaled by the sum of the weights. Zero-weight rows are removed before data validation.
    /// Weighted fits materialise the rows after applying the square root of each weight.
    ///
    /// # Errors
    /// Returns an error for invalid parameters, weights, row counts, non-finite data in positive
    /// weight rows, or when weighted data cannot be represented by `TX`.
    pub fn fit_with_weights(
        x: &X,
        y: &Y,
        sample_weights: &[f64],
        parameters: LassoParameters,
    ) -> Result<Lasso<TX, TY, X, Y>, Failed> {
        let (n, p) = x.shape();
        if !parameters.alpha.is_finite() || parameters.alpha < 0.0 {
            return Err(Failed::fit("alpha should be finite and >= 0"));
        }
        if !parameters.tol.is_finite() || parameters.tol <= 0.0 {
            return Err(Failed::fit("tol should be finite and > 0"));
        }
        if parameters.max_iter == 0 {
            return Err(Failed::fit("max_iter should be > 0"));
        }
        if y.shape() != n {
            return Err(Failed::fit("Number of rows in X should = len(y)"));
        }

        let rows = WeightedRows::new(sample_weights, n)?;
        if rows.len() < p {
            return Err(Failed::fit(
                "Number of rows in X should be >= number of columns in X",
            ));
        }
        let finite = |i: usize| {
            (0..p).all(|j| x.get((i, j)).is_finite())
                && TX::from(*y.get(i)).is_some_and(|value| value.is_finite())
        };
        if !rows.indices().iter().all(|&i| finite(i)) {
            return Err(Failed::fit("X and y should only contain finite values"));
        }

        let y_column: X = checked_from_iterator(
            y.iterator(0).enumerate().map(|(i, &value)| {
                TX::from(value).or_else(|| (sample_weights[i] == 0.0).then_some(TX::zero()))
            }),
            n,
            1,
        )?;
        let (x_weighted, x_mean, x_std): (X, _, _) =
            rows.transform(x, parameters.fit_intercept, parameters.normalize)?;
        let (y_weighted, y_mean, _): (X, _, _) =
            rows.transform(&y_column, parameters.fit_intercept, false)?;
        let y_weighted: Vec<TX> = y_weighted.iterator(0).copied().collect();
        let lambda = TX::from_f64(parameters.alpha * rows.sum()).ok_or_else(conversion_error)?;
        if !lambda.is_finite() {
            return Err(Failed::fit("The weighted regularization is not finite"));
        }

        let mut optimizer = InteriorPointOptimizer::new(&x_weighted, p);
        let mut coefficients = optimizer.optimize(
            &x_weighted,
            &y_weighted,
            lambda,
            parameters.max_iter,
            TX::from_f64(parameters.tol).ok_or_else(conversion_error)?,
            false,
        )?;

        for (coefficient, &std) in coefficients.iter_mut().zip(&x_std) {
            *coefficient /= TX::from_f64(std).ok_or_else(conversion_error)?;
        }

        let intercept = if parameters.fit_intercept {
            let mut value = y_mean[0];
            for (j, &mean) in x_mean.iter().enumerate() {
                value -= coefficients[j].to_f64().ok_or_else(conversion_error)? * mean;
            }
            TX::from_f64(value).ok_or_else(conversion_error)?
        } else {
            TX::zero()
        };
        if coefficients.iter().any(|value| !value.is_finite()) || !intercept.is_finite() {
            return Err(Failed::fit("The weighted solution is not finite"));
        }

        Ok(Lasso {
            coefficients: Some(X::from_column(&coefficients)),
            intercept: Some(intercept),
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    fn fit_eager_coefficients(
        x: &X,
        y: &Vec<TX>,
        parameters: &LassoParameters,
        l1_reg: TX,
    ) -> Result<(X, Option<TX>), Failed> {
        let (_, p) = x.shape();
        let y_mean = if parameters.fit_intercept {
            TX::from_f64(y.mean_by()).unwrap()
        } else {
            TX::zero()
        };
        let y_centered: Vec<TX> = y.iter().map(|&value| value - y_mean).collect();
        let (prepared_x, col_mean, col_std) = Self::prepare_x(x, parameters)?;
        let mut optimizer = InteriorPointOptimizer::new(&prepared_x, p);
        let mut coefficients = optimizer.optimize(
            &prepared_x,
            &y_centered,
            l1_reg,
            parameters.max_iter,
            TX::from_f64(parameters.tol).unwrap(),
            false,
        )?;

        for (coefficient, &std) in coefficients.iter_mut().zip(&col_std) {
            *coefficient /= std;
        }
        let intercept = if parameters.fit_intercept {
            let xw_mean: TX = coefficients
                .iter()
                .zip(&col_mean)
                .map(|(&coefficient, &mean)| coefficient * mean)
                .sum();
            y_mean - xw_mean
        } else {
            TX::zero()
        };
        Ok((X::from_column(&coefficients), Some(intercept)))
    }

    #[cfg(feature = "lazy-normalization")]
    fn fit_lazy_coefficients(
        x: &X,
        y: &Vec<TX>,
        parameters: &LassoParameters,
        l1_reg: TX,
    ) -> Result<(X, Option<TX>), Failed> {
        let (_, p) = x.shape();
        let y_mean = if parameters.fit_intercept {
            TX::from_f64(y.mean_by()).unwrap()
        } else {
            TX::zero()
        };
        let y_centered: Vec<TX> = y.iter().map(|&value| value - y_mean).collect();
        let (centers, scales) = if parameters.normalize {
            Self::normalization_stats_with_center(x, parameters.fit_intercept)?
        } else if parameters.fit_intercept {
            let centers: Vec<TX> = x
                .mean_by(0)
                .iter()
                .map(|&value| TX::from_f64(value).unwrap())
                .collect();
            (centers, vec![TX::one(); p])
        } else {
            (vec![TX::zero(); p], vec![TX::one(); p])
        };
        let design = LazyDesign::new(x, Some(centers.clone()), Some(scales.clone()));
        let mut optimizer = InteriorPointOptimizer::new_lazy(&design);
        let mut coefficients = optimizer.optimize_lazy(
            &design,
            &y_centered,
            l1_reg,
            parameters.max_iter,
            TX::from_f64(parameters.tol).unwrap(),
            false,
        )?;
        for (coefficient, &scale) in coefficients.iter_mut().zip(&scales) {
            *coefficient /= scale;
        }
        let intercept = if parameters.fit_intercept {
            let xw_mean: TX = coefficients
                .iter()
                .zip(&centers)
                .map(|(&coefficient, &mean)| coefficient * mean)
                .sum();
            y_mean - xw_mean
        } else {
            TX::zero()
        };
        Ok((X::from_column(&coefficients), Some(intercept)))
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

    fn normalization_stats_with_center(x: &X, center: bool) -> Result<(Vec<TX>, Vec<TX>), Failed> {
        let col_mean: Vec<TX> = if center {
            x.mean_by(0)
                .iter()
                .map(|&v| TX::from_f64(v).unwrap())
                .collect()
        } else {
            vec![TX::zero(); x.shape().1]
        };
        let col_std: Vec<TX> = x
            .std_dev(0)
            .iter()
            .map(|&std| TX::from_f64(std).unwrap())
            .collect();

        for (i, col_std_i) in col_std.iter().enumerate() {
            if (*col_std_i - TX::zero()).abs() < TX::epsilon() {
                return Err(Failed::fit(&format!("Cannot rescale constant column {i}")));
            }
        }

        Ok((col_mean, col_std))
    }

    fn prepare_x(x: &X, parameters: &LassoParameters) -> Result<(X, Vec<TX>, Vec<TX>), Failed> {
        if parameters.normalize {
            return Self::rescale_x_with_center(x, parameters.fit_intercept);
        }
        if parameters.fit_intercept {
            let col_mean: Vec<TX> = x
                .mean_by(0)
                .iter()
                .map(|&value| TX::from_f64(value).unwrap())
                .collect();
            let col_std = vec![TX::one(); x.shape().1];
            let mut centered = x.clone();
            centered.scale_mut(&col_mean, &col_std, 0);
            return Ok((centered, col_mean, col_std));
        }
        Ok((
            x.clone(),
            vec![TX::zero(); x.shape().1],
            vec![TX::one(); x.shape().1],
        ))
    }

    fn rescale_x_with_center(x: &X, center: bool) -> Result<(X, Vec<TX>, Vec<TX>), Failed> {
        let (col_mean, col_std) = Self::normalization_stats_with_center(x, center)?;
        let mut scaled_x = x.clone();
        scaled_x.scale_mut(&col_mean, &col_std, 0);
        Ok((scaled_x, col_mean, col_std))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::metrics::mean_absolute_error;

    #[cfg(feature = "lazy-normalization")]
    fn compare_eager_fit<T: FloatNumber + RealNumber, X: Array2<T>>(tolerance: f64) {
        for lazy_normalization in [false, true] {
            let values = [
                1., 2., 2., 1., 3., 5., 4., 3., 5., 8., 6., 4., 7., 6., 8., 7.,
            ];
            let x = X::from_iterator(values.into_iter().map(|v| T::from_f64(v).unwrap()), 8, 2, 0);
            let y: Vec<T> = (0..8)
                .map(|i| T::from_f64(3.0 + 2.0 * values[2 * i] - 0.4 * values[2 * i + 1]).unwrap())
                .collect();
            for normalize in [false, true] {
                for fit_intercept in [false, true] {
                    let parameters = LassoParameters::default()
                        .with_alpha(0.03)
                        .with_lazy_normalization(lazy_normalization)
                        .with_normalize(normalize)
                        .with_fit_intercept(fit_intercept);
                    let (eager, centers, scales) = if normalize {
                        Lasso::<T, T, X, Vec<T>>::rescale_x_with_center(&x, fit_intercept).unwrap()
                    } else if fit_intercept {
                        let centers: Vec<T> = x
                            .mean_by(0)
                            .iter()
                            .map(|&value| T::from_f64(value).unwrap())
                            .collect();
                        let scales = vec![T::one(); 2];
                        let mut centered = x.clone();
                        centered.scale_mut(&centers, &scales, 0);
                        (centered, centers, scales)
                    } else {
                        (x.clone(), vec![T::zero(); 2], vec![T::one(); 2])
                    };
                    let y_mean = if fit_intercept {
                        T::from_f64(y.mean_by()).unwrap()
                    } else {
                        T::zero()
                    };
                    let y_centered: Vec<T> = y.iter().map(|&value| value - y_mean).collect();
                    let mut optimizer = InteriorPointOptimizer::new(&eager, 2);
                    let mut expected = optimizer
                        .optimize(
                            &eager,
                            &y_centered,
                            T::from_f64(0.03 * 8.0).unwrap(),
                            parameters.max_iter,
                            T::from_f64(parameters.tol).unwrap(),
                            false,
                        )
                        .unwrap();
                    for (w, scale) in expected.iter_mut().zip(scales) {
                        *w /= scale;
                    }
                    let model = Lasso::fit(&x, &y, parameters).unwrap();
                    for (&a, &b) in model.coefficients().iterator(0).zip(&expected) {
                        assert!((a - b).abs().to_f64().unwrap() < tolerance, "{a} != {b}");
                    }
                    if fit_intercept {
                        let intercept = T::from_f64(y.mean_by()).unwrap()
                            - expected.iter().zip(centers).map(|(&w, c)| w * c).sum::<T>();
                        assert!(
                            (*model.intercept() - intercept).abs().to_f64().unwrap() < tolerance
                        );
                        let prediction = model.predict(&x).unwrap();
                        for (i, &actual) in prediction.iter().enumerate() {
                            let expected =
                                (0..2).map(|j| *x.get((i, j)) * expected[j]).sum::<T>() + intercept;
                            assert!((actual - expected).abs().to_f64().unwrap() < 10.0 * tolerance);
                        }
                    } else {
                        assert_eq!(*model.intercept(), T::zero());
                        let prediction = model.predict(&x).unwrap();
                        for (i, &actual) in prediction.iter().enumerate() {
                            let expected = (0..2).map(|j| *x.get((i, j)) * expected[j]).sum::<T>();
                            assert!((actual - expected).abs().to_f64().unwrap() < 10.0 * tolerance);
                        }
                    }
                    assert!(
                        x.iterator(0)
                            .zip(values)
                            .all(|(&actual, original)| actual == T::from_f64(original).unwrap())
                    );
                }
            }
        }
    }

    #[cfg(feature = "lazy-normalization")]
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lazy_fit_matches_eager_for_normalization_and_intercept_options() {
        compare_eager_fit::<f64, DenseMatrix<f64>>(1e-8);
        compare_eager_fit::<f32, DenseMatrix<f32>>(5e-3);
        #[cfg(feature = "ndarray-bindings")]
        {
            compare_eager_fit::<f64, ndarray::Array2<f64>>(1e-8);
            compare_eager_fit::<f32, ndarray::Array2<f32>>(5e-3);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn normalization_rejects_constant_and_near_constant_columns() {
        for step in [0.0, f64::EPSILON / 16.0] {
            let x = DenseMatrix::from_2d_array(&[&[0.0, 1.0], &[step, 2.0], &[2.0 * step, 4.0]])
                .unwrap();
            let error = Lasso::fit(&x, &vec![1., 2., 3.], LassoParameters::default()).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("Cannot rescale constant column 0")
            );
            #[cfg(feature = "lazy-normalization")]
            {
                let lazy_error = Lasso::fit(
                    &x,
                    &vec![1., 2., 3.],
                    LassoParameters::default().with_lazy_normalization(true),
                )
                .unwrap_err();
                assert_eq!(lazy_error, error);
            }
        }
    }

    #[cfg(feature = "lazy-normalization")]
    #[test]
    fn lazy_selection_defaults_and_search() {
        assert!(!LassoParameters::default().lazy_normalization);
        assert!(!LassoSearchParameters::default().lazy_normalization);
        for selected in [false, true] {
            let search = LassoSearchParameters {
                lazy_normalization: selected,
                alpha: vec![0.1, 0.2],
                ..Default::default()
            };
            let parameters: Vec<_> = search.into_iter().collect();
            assert_eq!(parameters.len(), 2);
            assert!(parameters.iter().all(|p| p.lazy_normalization == selected));
        }
    }

    #[cfg(all(feature = "lazy-normalization", feature = "serde"))]
    #[test]
    fn missing_lazy_selection_deserializes_as_eager() {
        let parameters: LassoParameters = serde_json::from_str("{}").unwrap();
        let search: LassoSearchParameters = serde_json::from_str("{}").unwrap();
        assert!(!parameters.lazy_normalization);
        assert!(!search.lazy_normalization);
        let parameters = LassoParameters::default().with_lazy_normalization(true);
        let json = serde_json::to_string(&parameters).unwrap();
        let restored: LassoParameters = serde_json::from_str(&json).unwrap();
        assert!(restored.lazy_normalization);
    }

    #[test]
    fn search_parameters() {
        let parameters = LassoSearchParameters {
            #[cfg(feature = "lazy-normalization")]
            lazy_normalization: false,
            alpha: vec![0., 1.],
            max_iter: vec![10, 100],
            fit_intercept: vec![false, true],
            ..Default::default()
        };

        let mut iter = parameters.clone().into_iter();
        for current_fit_intercept in 0..parameters.fit_intercept.len() {
            for current_max_iter in 0..parameters.max_iter.len() {
                for current_alpha in 0..parameters.alpha.len() {
                    let next = iter.next().unwrap();
                    assert_eq!(next.alpha, parameters.alpha[current_alpha]);
                    assert_eq!(next.max_iter, parameters.max_iter[current_max_iter]);
                    assert_eq!(
                        next.fit_intercept,
                        parameters.fit_intercept[current_fit_intercept]
                    );
                }
            }
        }
        assert!(iter.next().is_none());
    }

    fn get_example_x_y() -> (DenseMatrix<f64>, Vec<f64>) {
        let x = DenseMatrix::from_2d_array(&[
            &[234.289, 235.6, 159.0, 107.608, 1947., 60.323],
            &[259.426, 232.5, 145.6, 108.632, 1948., 61.122],
            &[258.054, 368.2, 161.6, 109.773, 1949., 60.171],
            &[284.599, 335.1, 165.0, 110.929, 1950., 61.187],
            &[328.975, 209.9, 309.9, 112.075, 1951., 63.221],
            &[346.999, 193.2, 359.4, 113.270, 1952., 63.639],
            &[365.385, 187.0, 354.7, 115.094, 1953., 64.989],
            &[363.112, 357.8, 335.0, 116.219, 1954., 63.761],
            &[397.469, 290.4, 304.8, 117.388, 1955., 66.019],
            &[419.180, 282.2, 285.7, 118.734, 1956., 67.857],
            &[442.769, 293.6, 279.8, 120.445, 1957., 68.169],
            &[444.546, 468.1, 263.7, 121.950, 1958., 66.513],
            &[482.704, 381.3, 255.2, 123.366, 1959., 68.655],
            &[502.601, 393.1, 251.4, 125.368, 1960., 69.564],
            &[518.173, 480.6, 257.2, 127.852, 1961., 69.331],
            &[554.894, 400.7, 282.7, 130.081, 1962., 70.551],
        ])
        .unwrap();

        let y: Vec<f64> = vec![
            83.0, 88.5, 88.2, 89.5, 96.2, 98.1, 99.0, 100.0, 101.2, 104.6, 108.4, 110.8, 112.6,
            114.2, 115.7, 116.9,
        ];

        (x, y)
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lasso_fit_predict() {
        let (x, y) = get_example_x_y();

        let y_hat = Lasso::fit(&x, &y, Default::default())
            .and_then(|lr| lr.predict(&x))
            .unwrap();

        assert!(mean_absolute_error(&y_hat, &y) < 2.0);

        let y_hat = Lasso::fit(
            &x,
            &y,
            LassoParameters {
                #[cfg(feature = "lazy-normalization")]
                lazy_normalization: false,
                alpha: 0.1,
                normalize: false,
                tol: 1e-4,
                max_iter: 1000,
                fit_intercept: true,
            },
        )
        .and_then(|lr| lr.predict(&x))
        .unwrap();

        assert!(mean_absolute_error(&y_hat, &y) < 2.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn test_full_rank_x() {
        // x: randn(3,3) * 10, demean, then round to 2 decimal points
        // y = x @ [10.0, 0.2, -3.0], round to 2 decimal points
        let param = LassoParameters::default()
            .with_normalize(false)
            .with_alpha(200.0);
        let x = DenseMatrix::from_2d_array(&[
            &[-8.9, -2.24, 8.89],
            &[-4.02, 8.89, 12.33],
            &[12.92, -6.65, -21.22],
        ])
        .unwrap();

        let y = vec![-116.12, -75.41, 191.53];
        let w = Lasso::fit(&x, &y, param)
            .unwrap()
            .coefficients()
            .iterator(0)
            .copied()
            .collect();

        let expected_w = vec![5.20289531, 0., -5.32823882]; // by coordinate descent
        assert!(mean_absolute_error(&w, &expected_w) < 1e-3); // actual mean_absolute_error is about 2e-4
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn test_fit_intercept() {
        let (x, y) = get_example_x_y();
        let fit_result = Lasso::fit(
            &x,
            &y,
            LassoParameters {
                #[cfg(feature = "lazy-normalization")]
                lazy_normalization: false,
                alpha: 0.1,
                normalize: false,
                tol: 1e-8,
                max_iter: 1000,
                fit_intercept: false,
            },
        )
        .unwrap();

        let w = fit_result.coefficients().iterator(0).copied().collect();
        // by sklearn LassoLars. coordinate descent doesn't converge well
        let expected_w = vec![
            0.18335684,
            0.02106526,
            0.00703214,
            -1.35952542,
            0.09295222,
            0.,
        ];
        assert!(mean_absolute_error(&w, &expected_w) < 1e-6);
        assert_eq!(fit_result.intercept, Some(0.0));
        assert!(fit_result.predict(&x).is_ok());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn serde() {
        let (x, y) = get_example_x_y();
        let lr = Lasso::fit(&x, &y, Default::default()).unwrap();

        let deserialized_lr: Lasso<f64, f64, DenseMatrix<f64>, Vec<f64>> =
            postcard::from_bytes(&postcard::to_allocvec(&lr).unwrap()).unwrap();

        assert_eq!(lr, deserialized_lr);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_fit_should_not_panic() {
        let model: Lasso<f64, f64, DenseMatrix<f64>, Vec<f64>> = Lasso::new();
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let yhat = model.predict(&x);
        assert!(yhat.is_err());
        let msg = "'fit' should be called before calling 'predict'";
        assert_eq!(yhat.err(), Some(Failed::predict(msg)));
    }

    #[test]
    fn fit_with_weights_matches_repeated_rows() {
        let x = crate::linear::sample_weight::test_data::x();
        let y = crate::linear::sample_weight::test_data::Y.to_vec();
        let counts = crate::linear::sample_weight::test_data::COUNTS;
        let weights = crate::linear::sample_weight::test_data::as_weights(&counts);
        let (repeated_x, repeated_y) =
            crate::linear::sample_weight::test_data::repeat_rows(&counts);

        for normalize in [false, true] {
            for fit_intercept in [false, true] {
                let parameters = LassoParameters::default()
                    .with_alpha(0.03)
                    .with_normalize(normalize)
                    .with_fit_intercept(fit_intercept);
                let weighted =
                    Lasso::fit_with_weights(&x, &y, &weights, parameters.clone()).unwrap();
                let repeated = Lasso::fit(&repeated_x, &repeated_y, parameters).unwrap();
                crate::linear::sample_weight::test_data::assert_close(
                    weighted.coefficients().iterator(0).copied(),
                    &repeated
                        .coefficients()
                        .iterator(0)
                        .copied()
                        .collect::<Vec<_>>(),
                    1e-8,
                );
                match (weighted.intercept, repeated.intercept) {
                    (Some(weighted), Some(repeated)) => {
                        assert!((weighted - repeated).abs() < 1e-8);
                    }
                    (None, None) => {}
                    _ => panic!("weighted and repeated fits must agree on intercept settings"),
                }
            }
        }
    }

    #[test]
    fn unit_weights_match_fit() {
        let x = crate::linear::sample_weight::test_data::x();
        let y = crate::linear::sample_weight::test_data::Y.to_vec();
        let weights = [1.0; 8];
        for normalize in [false, true] {
            for fit_intercept in [false, true] {
                let parameters = LassoParameters::default()
                    .with_alpha(0.03)
                    .with_normalize(normalize)
                    .with_fit_intercept(fit_intercept);
                let weighted =
                    Lasso::fit_with_weights(&x, &y, &weights, parameters.clone()).unwrap();
                let unweighted = Lasso::fit(&x, &y, parameters).unwrap();
                assert!(weighted.predict(&x).is_ok());
                assert!(unweighted.predict(&x).is_ok());
                crate::linear::sample_weight::test_data::assert_close(
                    weighted.coefficients().iterator(0).copied(),
                    &unweighted
                        .coefficients()
                        .iterator(0)
                        .copied()
                        .collect::<Vec<_>>(),
                    1e-10,
                );
                match (weighted.intercept, unweighted.intercept) {
                    (Some(weighted), Some(unweighted)) => {
                        assert!((weighted - unweighted).abs() < 1e-10);
                    }
                    (None, None) => {}
                    _ => panic!("weighted and unweighted fits must agree on intercept settings"),
                }
            }
        }
    }

    #[test]
    fn fit_with_weights_ignores_zero_weight_non_finite_row() {
        let mut values = crate::linear::sample_weight::test_data::X;
        values[4][1] = f64::NAN;
        let x = DenseMatrix::from_iterator(values.iter().flatten().copied(), 8, 3, 0);
        let mut y = crate::linear::sample_weight::test_data::Y.to_vec();
        y[4] = f64::NAN;
        let mut weights = crate::linear::sample_weight::test_data::WEIGHTS;
        weights[4] = 0.0;

        let kept: Vec<usize> = (0..8).filter(|&i| i != 4).collect();
        let x_kept = DenseMatrix::from_iterator(
            kept.iter()
                .flat_map(|&i| crate::linear::sample_weight::test_data::X[i]),
            kept.len(),
            3,
            0,
        );
        let y_kept: Vec<f64> = kept
            .iter()
            .map(|&i| crate::linear::sample_weight::test_data::Y[i])
            .collect();
        let weights_kept: Vec<f64> = kept.iter().map(|&i| weights[i]).collect();

        for normalize in [false, true] {
            let parameters = LassoParameters::default()
                .with_alpha(0.03)
                .with_normalize(normalize);
            let weighted = Lasso::fit_with_weights(&x, &y, &weights, parameters.clone()).unwrap();
            let kept_model =
                Lasso::fit_with_weights(&x_kept, &y_kept, &weights_kept, parameters).unwrap();
            crate::linear::sample_weight::test_data::assert_close(
                weighted.coefficients().iterator(0).copied(),
                &kept_model
                    .coefficients()
                    .iterator(0)
                    .copied()
                    .collect::<Vec<_>>(),
                1e-10,
            );
            assert!((weighted.intercept() - kept_model.intercept()).abs() < 1e-10);
        }
    }
}
