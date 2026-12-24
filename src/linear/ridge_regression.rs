//! # Ridge Regression
//!
//! [Linear regression](../linear_regression/index.html) is the standard algorithm for predicting a quantitative response \\(y\\) on the basis of a linear combination of explanatory variables \\(X\\)
//! that assumes that there is approximately a linear relationship between \\(X\\) and \\(y\\).
//! Ridge regression is an extension to linear regression that adds L2 regularization term to the loss function during training.
//! This term encourages simpler models that have smaller coefficient values.
//!
//! In ridge regression coefficients \\(\beta_0, \beta_0, ... \beta_n\\) are are estimated by solving
//!
//! \\[\hat{\beta} = (X^TX + \alpha I)^{-1}X^Ty \\]
//!
//! where \\(\alpha \geq 0\\) is a tuning parameter that controls strength of regularization. When \\(\alpha = 0\\) the penalty term has no effect, and ridge regression will produce the least squares estimates.
//! However, as \\(\alpha \rightarrow \infty\\), the impact of the shrinkage penalty grows, and the ridge regression coefficient estimates will approach zero.
//! When \\(\alpha > 0\\), `fit` also works for data with fewer rows than columns. When \\(\alpha = 0\\), `fit_intercept = true` requires more rows than columns, while `fit_intercept = false` requires at least as many rows as columns.
//!
//! `smartcore` uses [SVD](../../linalg/svd/index.html) and [Cholesky](../../linalg/cholesky/index.html) matrix decomposition to find estimates of \\(\hat{\beta}\\).
//! The Cholesky decomposition is more computationally efficient and more numerically stable than calculating the normal equation directly,
//! but does not work for all data matrices. Unlike the Cholesky decomposition, all matrices have an SVD decomposition.
//!
//! Example:
//!
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::ridge_regression::*;
//!
//! // Longley dataset (https://www.statsmodels.org/stable/datasets/generated/longley.html)
//! let x = DenseMatrix::from_2d_array(&[
//!               &[234.289, 235.6, 159.0, 107.608, 1947., 60.323],
//!               &[259.426, 232.5, 145.6, 108.632, 1948., 61.122],
//!               &[258.054, 368.2, 161.6, 109.773, 1949., 60.171],
//!               &[284.599, 335.1, 165.0, 110.929, 1950., 61.187],
//!               &[328.975, 209.9, 309.9, 112.075, 1951., 63.221],
//!               &[346.999, 193.2, 359.4, 113.270, 1952., 63.639],
//!               &[365.385, 187.0, 354.7, 115.094, 1953., 64.989],
//!               &[363.112, 357.8, 335.0, 116.219, 1954., 63.761],
//!               &[397.469, 290.4, 304.8, 117.388, 1955., 66.019],
//!               &[419.180, 282.2, 285.7, 118.734, 1956., 67.857],
//!               &[442.769, 293.6, 279.8, 120.445, 1957., 68.169],
//!               &[444.546, 468.1, 263.7, 121.950, 1958., 66.513],
//!               &[482.704, 381.3, 255.2, 123.366, 1959., 68.655],
//!               &[502.601, 393.1, 251.4, 125.368, 1960., 69.564],
//!               &[518.173, 480.6, 257.2, 127.852, 1961., 69.331],
//!               &[554.894, 400.7, 282.7, 130.081, 1962., 70.551],
//!          ]).unwrap();
//!
//! let y: Vec<f64> = vec![83.0, 88.5, 88.2, 89.5, 96.2, 98.1, 99.0,
//!           100.0, 101.2, 104.6, 108.4, 110.8, 112.6, 114.2, 115.7, 116.9];
//!
//! let y_hat = RidgeRegression::fit(&x, &y, RidgeRegressionParameters::default().with_alpha(0.1)).
//!                 and_then(|lr| lr.predict(&x)).unwrap();
//! ```
//!
//! ## References:
//!
//! * ["An Introduction to Statistical Learning", James G., Witten D., Hastie T., Tibshirani R., 6.2. Shrinkage Methods](http://faculty.marshall.usc.edu/gareth-james/ISL/)
//! * ["Numerical Recipes: The Art of Scientific Computing",  Press W.H., Teukolsky S.A., Vetterling W.T, Flannery B.P, 3rd ed., Section 15.4 General Linear Least Squares](http://numerical.recipes/)
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use core::fmt::Debug;
use core::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{Predictor, SupervisedEstimator};
use crate::error::Failed;
use crate::linalg::basic::arrays::{Array1, Array2};
use crate::linalg::traits::cholesky::CholeskyDecomposable;
use crate::linalg::traits::svd::SVDDecomposable;
use crate::linear::sample_weight::{WeightedRows, checked_from_iterator, conversion_error};
use crate::numbers::basenum::Number;
use crate::numbers::realnum::RealNumber;

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, Eq, PartialEq, Default)]
/// Approach to use for estimation of regression coefficients. Cholesky is more efficient but SVD is more stable.
pub enum RidgeRegressionSolverName {
    /// Cholesky decomposition, see [Cholesky](../../linalg/cholesky/index.html)
    #[default]
    Cholesky,
    /// SVD decomposition, see [SVD](../../linalg/svd/index.html)
    SVD,
}

/// Ridge Regression parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct RidgeRegressionParameters<T: Number + RealNumber> {
    /// Solver to use for estimation of regression coefficients.
    pub solver: RidgeRegressionSolverName,
    /// Controls the strength of the penalty to the loss function.
    pub alpha: T,
    /// If true, divide each regressor by its standard deviation.
    /// Regressors are centered only when `fit_intercept` is true.
    /// A column with zero variance is not scaled; when centered, its first value
    /// is used as its mean so that the column becomes exactly zero.
    pub normalize: bool,
    /// If true, fit an unpenalized intercept. Defaults to true.
    pub fit_intercept: bool,
}

/// Ridge Regression grid search parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct RidgeRegressionSearchParameters<T: Number + RealNumber> {
    /// Solver to use for estimation of regression coefficients.
    pub solver: Vec<RidgeRegressionSolverName>,
    /// Regularization parameter.
    pub alpha: Vec<T>,
    /// If true, divide each regressor by its standard deviation.
    /// Regressors are centered only when `fit_intercept` is true.
    pub normalize: Vec<bool>,
    #[cfg_attr(feature = "serde", serde(default = "default_fit_intercept_search"))]
    /// If true, fit an unpenalized intercept.
    pub fit_intercept: Vec<bool>,
}

/// Ridge Regression grid search iterator
pub struct RidgeRegressionSearchParametersIterator<T: Number + RealNumber> {
    ridge_regression_search_parameters: RidgeRegressionSearchParameters<T>,
    current_solver: usize,
    current_alpha: usize,
    current_normalize: usize,
    current_fit_intercept: usize,
}

impl<T: Number + RealNumber> IntoIterator for RidgeRegressionSearchParameters<T> {
    type Item = RidgeRegressionParameters<T>;
    type IntoIter = RidgeRegressionSearchParametersIterator<T>;

    fn into_iter(self) -> Self::IntoIter {
        RidgeRegressionSearchParametersIterator {
            ridge_regression_search_parameters: self,
            current_solver: 0,
            current_alpha: 0,
            current_normalize: 0,
            current_fit_intercept: 0,
        }
    }
}

impl<T: Number + RealNumber> Iterator for RidgeRegressionSearchParametersIterator<T> {
    type Item = RidgeRegressionParameters<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_alpha == self.ridge_regression_search_parameters.alpha.len()
            && self.current_solver == self.ridge_regression_search_parameters.solver.len()
        {
            return None;
        }

        let next = RidgeRegressionParameters {
            solver: self.ridge_regression_search_parameters.solver[self.current_solver].clone(),
            alpha: self.ridge_regression_search_parameters.alpha[self.current_alpha],
            normalize: self.ridge_regression_search_parameters.normalize[self.current_normalize],
            fit_intercept: self.ridge_regression_search_parameters.fit_intercept
                [self.current_fit_intercept],
        };

        if self.current_alpha + 1 < self.ridge_regression_search_parameters.alpha.len() {
            self.current_alpha += 1;
        } else if self.current_solver + 1 < self.ridge_regression_search_parameters.solver.len() {
            self.current_alpha = 0;
            self.current_solver += 1;
        } else if self.current_normalize + 1
            < self.ridge_regression_search_parameters.normalize.len()
        {
            self.current_alpha = 0;
            self.current_solver = 0;
            self.current_normalize += 1;
        } else if self.current_fit_intercept + 1
            < self.ridge_regression_search_parameters.fit_intercept.len()
        {
            self.current_alpha = 0;
            self.current_solver = 0;
            self.current_normalize = 0;
            self.current_fit_intercept += 1;
        } else {
            self.current_alpha += 1;
            self.current_solver += 1;
            self.current_normalize += 1;
            self.current_fit_intercept += 1;
        }

        Some(next)
    }
}

impl<T: Number + RealNumber> Default for RidgeRegressionSearchParameters<T> {
    fn default() -> Self {
        let default_params = RidgeRegressionParameters::default();

        RidgeRegressionSearchParameters {
            solver: vec![default_params.solver],
            alpha: vec![default_params.alpha],
            normalize: vec![default_params.normalize],
            fit_intercept: vec![default_params.fit_intercept],
        }
    }
}

#[cfg(feature = "serde")]
fn default_fit_intercept_search() -> Vec<bool> {
    vec![true]
}

/// Ridge regression
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
pub struct RidgeRegression<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + CholeskyDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> {
    coefficients: Option<X>,
    intercept: Option<TX>,
    _phantom_ty: PhantomData<TY>,
    _phantom_y: PhantomData<Y>,
}

impl<T: Number + RealNumber> RidgeRegressionParameters<T> {
    /// Regularization parameter.
    pub fn with_alpha(mut self, alpha: T) -> Self {
        self.alpha = alpha;
        self
    }
    /// Solver to use for estimation of regression coefficients.
    pub fn with_solver(mut self, solver: RidgeRegressionSolverName) -> Self {
        self.solver = solver;
        self
    }
    /// If true, divide each regressor by its standard deviation.
    /// Regressors are centered only when `fit_intercept` is true.
    pub fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// If true, fit an unpenalized intercept. Defaults to true.
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
}

impl<T: Number + RealNumber> Default for RidgeRegressionParameters<T> {
    fn default() -> Self {
        RidgeRegressionParameters {
            solver: RidgeRegressionSolverName::default(),
            alpha: T::from_f64(1.0).unwrap(),
            normalize: true,
            fit_intercept: true,
        }
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + CholeskyDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> PartialEq for RidgeRegression<TX, TY, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.intercept() == other.intercept()
            && self.coefficients().shape() == other.coefficients().shape()
            && self
                .coefficients()
                .iterator(0)
                .zip(other.coefficients().iterator(0))
                .all(|(&a, &b)| (a - b).abs() <= TX::epsilon())
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + CholeskyDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> SupervisedEstimator<X, Y, RidgeRegressionParameters<TX>> for RidgeRegression<TX, TY, X, Y>
{
    fn new() -> Self {
        Self {
            coefficients: Option::None,
            intercept: Option::None,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        }
    }

    fn fit(x: &X, y: &Y, parameters: RidgeRegressionParameters<TX>) -> Result<Self, Failed> {
        RidgeRegression::fit(x, y, parameters)
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + CholeskyDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> Predictor<X, Y> for RidgeRegression<TX, TY, X, Y>
{
    fn predict(&self, x: &X) -> Result<Y, Failed> {
        self.predict(x)
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + CholeskyDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> RidgeRegression<TX, TY, X, Y>
{
    /// Fits ridge regression to your data.
    /// Both solvers build the _MxM_ matrix `X^t X`: memory is `O(M^2)` and time `O(M^3)`, which
    /// can be costly when the number of features is much larger than the number of observations.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    pub fn fit(
        x: &X,
        y: &Y,
        parameters: RidgeRegressionParameters<TX>,
    ) -> Result<RidgeRegression<TX, TY, X, Y>, Failed> {
        //w = inv(X^t X + alpha*Id) * X.T y

        let (n, p) = x.shape();

        if !parameters.alpha.is_finite() || parameters.alpha < TX::zero() {
            return Err(Failed::fit("alpha should be finite and >= 0"));
        }

        if n == 0 {
            return Err(Failed::fit("X should have at least one row"));
        }

        if x.iterator(0).any(|v| !v.is_finite())
            || y.iterator(0).any(|v| !TX::from(*v).unwrap().is_finite())
        {
            return Err(Failed::fit("X and y should only contain finite values"));
        }

        // X^t X + alpha*Id is positive definite for any shape when alpha > 0
        // Centering removes one degree of freedom when fitting an intercept.
        let underdetermined = if parameters.fit_intercept {
            n <= p
        } else {
            n < p
        };
        if underdetermined && parameters.alpha == TX::zero() {
            let required_features = if parameters.fit_intercept {
                "n_features + 1"
            } else {
                "n_features"
            };
            return Err(Failed::fit(&format!(
                "The system is underdetermined: n_samples = {n}, n_features = {p}. \
                 Need n_samples >= {required_features} when alpha = 0."
            )));
        }

        if y.shape() != n {
            return Err(Failed::fit("Number of rows in X should = len(y)"));
        }

        let y_mean = if parameters.fit_intercept {
            TX::from_f64(y.mean_by()).unwrap()
        } else {
            TX::zero()
        };
        let y_column = X::from_iterator(
            y.iterator(0).map(|&v| TX::from(v).unwrap() - y_mean),
            y.shape(),
            1,
            0,
        );

        let (w, b) = if parameters.normalize || parameters.fit_intercept {
            let (scaled_x, col_mean, col_std) =
                Self::rescale_x(x, parameters.fit_intercept, parameters.normalize);
            let mut w = Self::solve_penalized(&scaled_x, y_column, &parameters)?;

            for (i, col_std_i) in col_std.iter().enumerate().take(p) {
                w.set((i, 0), *w.get((i, 0)) / *col_std_i);
            }

            let b = if parameters.fit_intercept {
                let mut xw_mean = TX::zero();
                for (i, col_mean_i) in col_mean.iter().enumerate().take(p) {
                    xw_mean += *w.get((i, 0)) * *col_mean_i;
                }
                y_mean - xw_mean
            } else {
                TX::zero()
            };

            (w, b)
        } else {
            let w = Self::solve_penalized(x, y_column, &parameters)?;

            (w, TX::zero())
        };

        if !b.is_finite() || w.iterator(0).any(|v| !v.is_finite()) {
            return Err(Failed::fit(
                "The solution is not finite. The system is singular: increase alpha.",
            ));
        }

        Ok(RidgeRegression {
            intercept: Some(b),
            coefficients: Some(w),
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    fn rescale_x(x: &X, center: bool, scale: bool) -> (X, Vec<TX>, Vec<TX>) {
        let mut col_mean: Vec<TX> = if center {
            x.mean_by(0)
                .iter()
                .map(|&v| TX::from_f64(v).unwrap())
                .collect()
        } else {
            vec![TX::zero(); x.shape().1]
        };
        let mut col_std: Vec<TX> = if center || scale {
            x.std_dev(0)
                .iter()
                .map(|&v| TX::from_f64(v).unwrap())
                .collect()
        } else {
            vec![TX::one(); x.shape().1]
        };

        // A column with zero variance is not scaled. When centered, use its first value as the mean
        // so that the column becomes exactly 0 (the computed mean can be off by an ulp).
        for (j, (mean, std)) in col_mean.iter_mut().zip(col_std.iter_mut()).enumerate() {
            if *std <= TX::zero() {
                if center {
                    *mean = *x.get((0, j));
                }
                *std = TX::one();
            } else if !scale {
                *std = TX::one();
            }
        }

        let mut scaled_x = x.clone();
        scaled_x.scale_mut(&col_mean, &col_std, 0);
        (scaled_x, col_mean, col_std)
    }

    /// Fits ridge regression with a weight for each sample.
    /// The fit minimizes \\(\sum_i w_i (y_i - x_i \beta - \beta_0)^2 + \alpha \lVert \beta \rVert_2^2\\), as scikit-learn `Ridge` does.
    /// The weights are not rescaled: multiplying all weights by 2 has the same effect as dividing `alpha` by 2.
    /// A row with weight 0 is removed before the fit.
    ///
    /// `fit_intercept` controls centering and the intercept. When it is true, `x` and `y` are centered
    /// with their weighted means. `normalize` controls feature scaling: when true, each column of `x`
    /// is divided by its weighted standard deviation, whether or not it is centered.
    /// A column with zero variance on the rows with positive weight is not scaled. If it is centered,
    /// its first value is used as its mean so that the column becomes exactly zero.
    ///
    /// The checks are the same as in `fit`: `alpha` must be finite and >= 0, and `x` and `y` must be finite in the rows
    /// with a positive weight. Rows with weight 0 are removed before the checks, so they can contain any value.
    /// With `alpha > 0`, fewer rows than columns are allowed. With `alpha = 0`, `fit_intercept = true`
    /// requires more positive-weight rows than columns; `fit_intercept = false` requires at least as
    /// many positive-weight rows as columns. An error shows the positive-weight row count as `n_samples`.
    /// The fit makes a copy of `x` and `y` with each row multiplied by `sqrt(w_i)`. These copies are additional allocations.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `sample_weights` - _N_ weights, one for each row of `x`. The weights must be finite and non-negative, and their sum must be positive and finite.
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    ///
    /// ```
    /// use smartcore::linalg::basic::arrays::Array;
    /// use smartcore::linalg::basic::matrix::DenseMatrix;
    /// use smartcore::linear::ridge_regression::*;
    ///
    /// let x: DenseMatrix<f64> =
    ///     DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 0.5], &[3.0, 3.5], &[4.0, 1.0]]).unwrap();
    /// let y: Vec<f64> = vec![1.0, 5.5, 0.5, 8.0];
    /// let weights = [0.5, 2.0, 1.0, 3.0];
    ///
    /// let ridge = RidgeRegression::fit_with_weights(
    ///     &x,
    ///     &y,
    ///     &weights,
    ///     RidgeRegressionParameters::default().with_alpha(0.5),
    /// )
    /// .unwrap();
    /// // scikit-learn 1.9.1: Ridge(alpha=0.5) with sample_weight on StandardScaler().fit(x, sample_weight=weights) data,
    /// // coefficient divided by the scale of the column
    /// assert!((ridge.coefficients().get((0, 0)) - 1.5918367347).abs() < 1e-8);
    /// let y_hat = ridge.predict(&x).unwrap();
    /// assert_eq!(y_hat.len(), 4);
    /// ```
    pub fn fit_with_weights(
        x: &X,
        y: &Y,
        sample_weights: &[f64],
        parameters: RidgeRegressionParameters<TX>,
    ) -> Result<RidgeRegression<TX, TY, X, Y>, Failed> {
        let (n, p) = x.shape();

        // the same checks and messages as `fit`
        if !parameters.alpha.is_finite() || parameters.alpha < TX::zero() {
            return Err(Failed::fit("alpha should be finite and >= 0"));
        }

        if n == 0 {
            return Err(Failed::fit("X should have at least one row"));
        }

        if y.shape() != n {
            return Err(Failed::fit("Number of rows in X should = len(y)"));
        }

        // rows with weight 0 are removed, so only the other rows are checked and counted
        let rows = WeightedRows::new(sample_weights, n)?;
        let finite = |i: usize| {
            (0..p).all(|j| x.get((i, j)).is_finite())
                && TX::from(*y.get(i)).is_some_and(|v| v.is_finite())
        };
        if !rows.indices().iter().all(|&i| finite(i)) {
            return Err(Failed::fit("X and y should only contain finite values"));
        }

        let n_samples = rows.len();
        let underdetermined = if parameters.fit_intercept {
            n_samples <= p
        } else {
            n_samples < p
        };
        if underdetermined && parameters.alpha == TX::zero() {
            let required_features = if parameters.fit_intercept {
                "n_features + 1"
            } else {
                "n_features"
            };
            return Err(Failed::fit(&format!(
                "The system is underdetermined: n_samples = {n_samples}, n_features = {p}. \
                 Need n_samples >= {required_features} when alpha = 0."
            )));
        }

        let y_column: X = checked_from_iterator(y.iterator(0).map(|&v| TX::from(v)), n, 1)?;
        // `fit_intercept` controls centering; `normalize` controls scaling.
        let normalize = parameters.normalize;
        let (x_w, col_mean, col_std): (X, _, _) =
            rows.transform(x, parameters.fit_intercept, normalize)?;
        let (y_w, y_mean, _): (X, _, _) =
            rows.transform(&y_column, parameters.fit_intercept, false)?;

        let mut w = Self::solve_penalized(&x_w, y_w, &parameters)?;

        // in f64, so the intercept is rounded only once
        let mut b = if parameters.fit_intercept {
            y_mean[0]
        } else {
            0.0
        };
        for j in 0..p {
            let std_j = TX::from_f64(col_std[j]).ok_or_else(conversion_error)?;
            w.set((j, 0), *w.get((j, 0)) / std_j);
            if parameters.fit_intercept {
                b -= w.get((j, 0)).to_f64().ok_or_else(conversion_error)? * col_mean[j];
            }
        }
        let b = TX::from_f64(b).ok_or_else(conversion_error)?;

        if !b.is_finite() || w.iterator(0).any(|v| !v.is_finite()) {
            return Err(Failed::fit(
                "The solution is not finite. The system is singular: increase alpha.",
            ));
        }

        Ok(RidgeRegression {
            intercept: Some(b),
            coefficients: Some(w),
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    /// Solves (X^t X + alpha*Id) w = X^t y. `fit` and `fit_with_weights` use it.
    fn solve_penalized(
        x: &X,
        y_column: X,
        parameters: &RidgeRegressionParameters<TX>,
    ) -> Result<X, Failed> {
        let (_, p) = x.shape();
        let x_t = x.transpose();
        let x_t_y = x_t.matmul(&y_column);
        let mut x_t_x = x_t.matmul(x);

        for i in 0..p {
            x_t_x.add_element_mut((i, i), parameters.alpha);
        }

        match parameters.solver {
            RidgeRegressionSolverName::Cholesky => x_t_x.cholesky_solve_mut(x_t_y),
            RidgeRegressionSolverName::SVD => x_t_x.svd_solve_mut(x_t_y),
        }
    }

    /// Predict target values from `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict(&self, x: &X) -> Result<Y, Failed> {
        match (&self.coefficients, &self.intercept) {
            (Some(coefficients), Some(intercept)) => {
                let (nrows, _) = x.shape();
                let mut y_hat = x.matmul(coefficients);
                y_hat.add_mut(&X::fill(nrows, 1, *intercept));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::{Array, ArrayView1, ArrayView2};
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::linear::sample_weight::test_data;
    use crate::metrics::mean_absolute_error;
    use crate::numbers::floatnum::FloatNumber;

    #[test]
    fn search_parameters() {
        let parameters = RidgeRegressionSearchParameters {
            alpha: vec![0., 1.],
            ..Default::default()
        };
        let mut iter = parameters.into_iter();
        assert_eq!(iter.next().unwrap().alpha, 0.);
        assert_eq!(
            iter.next().unwrap().solver,
            RidgeRegressionSolverName::Cholesky
        );
        assert!(iter.next().is_none());

        let parameters = RidgeRegressionSearchParameters {
            alpha: vec![1.0],
            fit_intercept: vec![false, true],
            ..Default::default()
        };
        let selected: Vec<bool> = parameters.into_iter().map(|p| p.fit_intercept).collect();
        assert_eq!(selected, vec![false, true]);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_fit_predict() {
        let x: DenseMatrix<f64> = DenseMatrix::from_2d_array(&[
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

        let y_hat_cholesky = RidgeRegression::fit(
            &x,
            &y,
            RidgeRegressionParameters {
                solver: RidgeRegressionSolverName::Cholesky,
                alpha: 0.1,
                normalize: true,
                fit_intercept: true,
            },
        )
        .and_then(|lr| lr.predict(&x))
        .unwrap();

        assert!(mean_absolute_error(&y_hat_cholesky, &y) < 2.0);

        let y_hat_svd = RidgeRegression::fit(
            &x,
            &y,
            RidgeRegressionParameters {
                solver: RidgeRegressionSolverName::SVD,
                alpha: 0.1,
                normalize: false,
                fit_intercept: true,
            },
        )
        .and_then(|lr| lr.predict(&x))
        .unwrap();

        assert!(mean_absolute_error(&y_hat_svd, &y) < 2.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_fewer_rows_than_columns_solves_normal_equations() {
        let x = DenseMatrix::from_2d_array(&[
            &[1., 2., 0.5, 4.],
            &[2., 1., 1.5, 0.],
            &[4., 3., 2.5, 1.],
        ])
        .unwrap();
        let y: Vec<f64> = vec![1., 3., 2.];
        let alpha = 0.5;
        let (n, p) = x.shape();

        // Standardized X and centered y
        let mean = x.mean_by(0);
        let std = x.std_dev(0);
        let y_mean = y.mean_by();
        let z = |i: usize, j: usize| (*x.get((i, j)) - mean[j]) / std[j];

        for solver in [
            RidgeRegressionSolverName::Cholesky,
            RidgeRegressionSolverName::SVD,
        ] {
            let lr = RidgeRegression::fit(
                &x,
                &y,
                RidgeRegressionParameters {
                    solver: solver.clone(),
                    alpha,
                    normalize: true,
                    fit_intercept: true,
                },
            )
            .unwrap();
            let w: Vec<f64> = (0..p)
                .map(|j| *lr.coefficients().get((j, 0)) * std[j])
                .collect();

            for j in 0..p {
                let lhs: f64 = (0..p)
                    .map(|k| (0..n).map(|i| z(i, j) * z(i, k)).sum::<f64>() * w[k])
                    .sum::<f64>()
                    + alpha * w[j];
                let rhs: f64 = (0..n).map(|i| z(i, j) * (y[i] - y_mean)).sum();
                assert!((lhs - rhs).abs() < 1e-8, "{solver:?} column {j}");
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_rejects_underdetermined_system_without_penalty() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.]]).unwrap();
        let y: Vec<f64> = vec![1., 2.];
        for normalize in [true, false] {
            let params = RidgeRegressionParameters {
                solver: RidgeRegressionSolverName::Cholesky,
                alpha: 0.,
                normalize,
                fit_intercept: true,
            };
            assert!(RidgeRegression::fit(&x, &y, params).is_err());
        }

        let square_x = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.]]).unwrap();
        let square_y = vec![1., 2.];
        let square = RidgeRegression::fit(
            &square_x,
            &square_y,
            RidgeRegressionParameters::default()
                .with_alpha(0.0)
                .with_normalize(false)
                .with_fit_intercept(false),
        );
        assert!(square.is_ok());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_rejects_invalid_alpha() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.], &[4., 3.], &[5., 1.]]).unwrap();
        let y: Vec<f64> = vec![1., 2., 3., 4.];
        for alpha in [-1., f64::NAN, f64::INFINITY] {
            let params = RidgeRegressionParameters {
                solver: RidgeRegressionSolverName::Cholesky,
                alpha,
                normalize: true,
                fit_intercept: true,
            };
            assert!(RidgeRegression::fit(&x, &y, params).is_err());
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_rejects_empty_x() {
        let x = DenseMatrix::<f64>::new(0, 2, vec![], false).unwrap();
        let y: Vec<f64> = vec![];
        let params = RidgeRegressionParameters {
            solver: RidgeRegressionSolverName::Cholesky,
            alpha: 1.,
            normalize: true,
            fit_intercept: true,
        };
        assert!(RidgeRegression::fit(&x, &y, params).is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_constant_column_gets_zero_coefficient() {
        let x = DenseMatrix::from_2d_array(&[&[1., 7.], &[2., 7.], &[3., 7.], &[4., 7.]]).unwrap();
        let y: Vec<f64> = vec![2., 4., 6., 8.];
        for solver in [
            RidgeRegressionSolverName::Cholesky,
            RidgeRegressionSolverName::SVD,
        ] {
            let lr = RidgeRegression::fit(
                &x,
                &y,
                RidgeRegressionParameters {
                    solver,
                    alpha: 0.1,
                    normalize: true,
                    fit_intercept: true,
                },
            )
            .unwrap();
            assert_eq!(*lr.coefficients().get((1, 0)), 0.);
            assert!(f64::is_finite(*lr.intercept()));
            assert!(mean_absolute_error(&lr.predict(&x).unwrap(), &y) < 0.1);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_rejects_non_finite_data() {
        let y: Vec<f64> = vec![1., 2., 3., 4.];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let x =
                DenseMatrix::from_2d_array(&[&[1., 2.], &[2., bad], &[3., 1.], &[4., 5.]]).unwrap();
            let err = RidgeRegression::fit(&x, &y, Default::default()).unwrap_err();
            assert!(err.to_string().contains("finite values"), "{err}");

            let x =
                DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 3.], &[3., 1.], &[4., 5.]]).unwrap();
            let mut y_bad = y.clone();
            y_bad[1] = bad;
            let err = RidgeRegression::fit(&x, &y_bad, Default::default()).unwrap_err();
            assert!(err.to_string().contains("finite values"), "{err}");
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_near_constant_columns_get_zero_coefficient() {
        fn check<T: FloatNumber + RealNumber>(c: T) {
            let n = 12;
            let rows: Vec<Vec<T>> = (0..n).map(|i| vec![T::from_usize(i).unwrap(), c]).collect();
            let rows: Vec<&[T]> = rows.iter().map(|r| r.as_slice()).collect();
            let x = DenseMatrix::from_2d_array(&rows).unwrap();
            let y: Vec<T> = (0..n).map(|i| T::from_usize(2 * i).unwrap()).collect();
            for solver in [
                RidgeRegressionSolverName::Cholesky,
                RidgeRegressionSolverName::SVD,
            ] {
                let params = RidgeRegressionParameters {
                    solver,
                    alpha: T::from_f64(0.1).unwrap(),
                    normalize: true,
                    fit_intercept: true,
                };
                let lr = RidgeRegression::fit(&x, &y, params).unwrap();
                assert_eq!(*lr.coefficients().get((1, 0)), T::zero(), "constant {c:?}");
                assert!(lr.intercept().is_finite());
            }
        }
        for c in [0.1, 1. / 3., 1e9 + 0.1, 1e15 + 0.3, -7.77, 1e-12] {
            check::<f64>(c);
        }
        for c in [0.1, 1. / 3., 1e5 + 0.1, 1e7 + 0.3, -7.77, 1e-12] {
            check::<f32>(c);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_single_row_with_normalize() {
        // With n = 1 every column is constant: weights are 0 and the intercept is y.
        let x = DenseMatrix::from_2d_array(&[&[1.5, -2.]]).unwrap();
        let y: Vec<f64> = vec![3.];
        let lr = RidgeRegression::fit(&x, &y, RidgeRegressionParameters::default().with_alpha(0.5))
            .unwrap();
        assert!(lr.coefficients().iterator(0).all(|&w| w == 0.));
        assert_eq!(*lr.intercept(), 3.);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_constant_column_without_penalty() {
        let x = DenseMatrix::from_2d_array(&[&[1., 7.], &[2., 7.], &[3., 7.], &[4., 7.]]).unwrap();
        let y: Vec<f64> = vec![2., 4., 6., 8.];
        let params = |solver| RidgeRegressionParameters {
            solver,
            alpha: 0.,
            normalize: true,
            fit_intercept: true,
        };

        // The centered constant column is all zeros, so X^t X is singular:
        // Cholesky gives a non finite solution, which is reported as an error.
        // The exact failure mode depends on the decomposition, so only the error is asserted.
        assert!(RidgeRegression::fit(&x, &y, params(RidgeRegressionSolverName::Cholesky)).is_err());

        // SVD returns the minimum norm solution: zero weight on the constant column.
        let lr = RidgeRegression::fit(&x, &y, params(RidgeRegressionSolverName::SVD)).unwrap();
        assert_eq!(*lr.coefficients().get((1, 0)), 0.);
        assert!(mean_absolute_error(&lr.predict(&x).unwrap(), &y) < 1e-6);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_f64_inexact_constant_column() {
        // The mean of ten 0.1 is 0.09999999999999999, so centering alone leaves ~1e-17 noise.
        let n = 10;
        let rows: Vec<Vec<f64>> = (0..n).map(|i| vec![i as f64, 0.1]).collect();
        let rows: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
        let x = DenseMatrix::from_2d_array(&rows).unwrap();
        let y: Vec<f64> = (0..n).map(|i| 2. * i as f64).collect();
        let fit = |solver, alpha| {
            RidgeRegression::fit(
                &x,
                &y,
                RidgeRegressionParameters {
                    solver,
                    alpha,
                    normalize: true,
                    fit_intercept: true,
                },
            )
        };

        for solver in [
            RidgeRegressionSolverName::Cholesky,
            RidgeRegressionSolverName::SVD,
        ] {
            let lr = fit(solver, 0.1).unwrap();
            assert_eq!(*lr.coefficients().get((1, 0)), 0.);
        }

        assert!(fit(RidgeRegressionSolverName::Cholesky, 0.).is_err());
        let lr = fit(RidgeRegressionSolverName::SVD, 0.).unwrap();
        assert_eq!(*lr.coefficients().get((1, 0)), 0.);
        assert!(mean_absolute_error(&lr.predict(&x).unwrap(), &y) < 1e-6);
    }

    #[test]
    fn ridge_inexact_constant_column_without_scaling_gets_zero_coefficient() {
        let x = DenseMatrix::from_2d_array(&[
            &[0.3, 0.1],
            &[1.7, 0.1],
            &[2.2, 0.1],
            &[3.9, 0.1],
            &[4.1, 0.1],
            &[5.6, 0.1],
        ])
        .unwrap();
        let y = vec![1.5, 4.6, 5.3, 8.9, 9.1, 12.4];
        let parameters = RidgeRegressionParameters::default().with_normalize(false);

        // With no penalty, Cholesky reports the singular system instead of returning a
        // meaningless coefficient for the centered constant column.
        assert!(RidgeRegression::fit(&x, &y, parameters.clone().with_alpha(0.0)).is_err());
        assert!(
            RidgeRegression::fit_with_weights(
                &x,
                &y,
                &[1.0; 6],
                parameters.clone().with_alpha(0.0)
            )
            .is_err()
        );

        let model = RidgeRegression::fit(&x, &y, parameters.clone().with_alpha(0.1)).unwrap();
        assert_eq!(*model.coefficients().get((1, 0)), 0.0);

        let weighted =
            RidgeRegression::fit_with_weights(&x, &y, &[1.0; 6], parameters.with_alpha(0.1))
                .unwrap();
        assert_eq!(*weighted.coefficients().get((1, 0)), 0.0);
    }

    #[test]
    fn ridge_normalizes_without_intercept_without_centering() {
        let x: DenseMatrix<f64> =
            DenseMatrix::from_2d_array(&[&[1., 5.], &[2., 5.], &[3., 5.], &[4., 5.]]).unwrap();
        let y = vec![3., 5., 7., 9.];
        let parameters = RidgeRegressionParameters::default()
            .with_alpha(1.0)
            .with_normalize(true)
            .with_fit_intercept(false);

        let model = RidgeRegression::fit(&x, &y, parameters.clone()).unwrap();
        assert!((*model.coefficients().get((0, 0)) - 1.6305).abs() < 1e-4);
        assert!((*model.coefficients().get((1, 0)) - 0.3810).abs() < 1e-4);
        assert_eq!(*model.intercept(), 0.0);

        let weighted = RidgeRegression::fit_with_weights(&x, &y, &[1.0; 4], parameters).unwrap();
        assert!((*weighted.coefficients().get((0, 0)) - 1.6305).abs() < 1e-4);
        assert!((*weighted.coefficients().get((1, 0)) - 0.3810).abs() < 1e-4);
        assert_eq!(*weighted.intercept(), 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_f32_constant_column_gets_zero_coefficient() {
        // 0.1 is not exactly representable in f32: the column must still count as constant.
        let n = 10;
        let rows: Vec<Vec<f32>> = (0..n).map(|i| vec![i as f32, 0.1]).collect();
        let rows: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
        let x = DenseMatrix::from_2d_array(&rows).unwrap();
        let y: Vec<f32> = (0..n).map(|i| 2. * i as f32).collect();
        for solver in [
            RidgeRegressionSolverName::Cholesky,
            RidgeRegressionSolverName::SVD,
        ] {
            let lr = RidgeRegression::fit(
                &x,
                &y,
                RidgeRegressionParameters {
                    solver,
                    alpha: 0.1,
                    normalize: true,
                    fit_intercept: true,
                },
            )
            .unwrap();
            assert_eq!(*lr.coefficients().get((1, 0)), 0.);
            assert!(lr.intercept().is_finite());
            assert!(mean_absolute_error(&lr.predict(&x).unwrap(), &y) < 0.1);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_fewer_rows_than_columns_without_normalize() {
        // Without normalization the model solves (X^t X + alpha*Id) w = X^t y, with no intercept.
        let x = DenseMatrix::from_2d_array(&[
            &[1., 2., 0.5, 4.],
            &[2., 1., 1.5, 0.],
            &[4., 3., 2.5, 1.],
        ])
        .unwrap();
        let y: Vec<f64> = vec![1., 3., 2.];
        let alpha = 0.5;
        let (n, p) = x.shape();

        for solver in [
            RidgeRegressionSolverName::Cholesky,
            RidgeRegressionSolverName::SVD,
        ] {
            let lr = RidgeRegression::fit(
                &x,
                &y,
                RidgeRegressionParameters {
                    solver: solver.clone(),
                    alpha,
                    normalize: false,
                    fit_intercept: false,
                },
            )
            .unwrap();
            assert_eq!(*lr.intercept(), 0.);
            let w = |k: usize| *lr.coefficients().get((k, 0));
            for j in 0..p {
                let lhs: f64 = (0..p)
                    .map(|k| (0..n).map(|i| x.get((i, j)) * x.get((i, k))).sum::<f64>() * w(k))
                    .sum::<f64>()
                    + alpha * w(j);
                let rhs: f64 = (0..n).map(|i| x.get((i, j)) * y[i]).sum();
                assert!((lhs - rhs).abs() < 1e-8, "{solver:?} column {j}");
            }
        }
    }

    #[test]
    fn ridge_fit_intercept_without_normalization() {
        let x: DenseMatrix<f64> =
            DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 0.5], &[3., 3.5], &[4., 1.], &[5., 4.5]])
                .unwrap();
        let y = vec![2., 5., 4., 8., 7.];
        let shifted_y: Vec<f64> = y.iter().map(|value| value + 5.0).collect();
        for normalize in [false, true] {
            let parameters = RidgeRegressionParameters::default()
                .with_alpha(0.5)
                .with_normalize(normalize)
                .with_fit_intercept(true);

            let model = RidgeRegression::fit(&x, &y, parameters.clone()).unwrap();
            let shifted_model = RidgeRegression::fit(&x, &shifted_y, parameters).unwrap();
            for (&coefficient, &shifted_coefficient) in model
                .coefficients()
                .iterator(0)
                .zip(shifted_model.coefficients().iterator(0))
            {
                assert!((coefficient - shifted_coefficient).abs() < 1e-10);
            }
            assert!((*shifted_model.intercept() - *model.intercept() - 5.0).abs() < 1e-10);
        }

        let no_intercept = RidgeRegression::fit(
            &x,
            &y,
            RidgeRegressionParameters::default()
                .with_alpha(0.5)
                .with_normalize(false)
                .with_fit_intercept(false),
        )
        .unwrap();
        assert_eq!(*no_intercept.intercept(), 0.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ridge_f32_fewer_rows_than_columns() {
        let x = DenseMatrix::from_2d_array(&[
            &[1f32, 2., 0.5, 4.],
            &[2., 1., 1.5, 0.],
            &[4., 3., 2.5, 1.],
        ])
        .unwrap();
        let y: Vec<f32> = vec![1., 3., 2.];
        for solver in [
            RidgeRegressionSolverName::Cholesky,
            RidgeRegressionSolverName::SVD,
        ] {
            for normalize in [true, false] {
                let lr = RidgeRegression::fit(
                    &x,
                    &y,
                    RidgeRegressionParameters {
                        solver: solver.clone(),
                        alpha: 1e-3,
                        normalize,
                        fit_intercept: true,
                    },
                )
                .unwrap();
                assert!(lr.coefficients().iterator(0).all(|v| v.is_finite()));
                assert!(lr.intercept().is_finite());
                // A tiny penalty with n < p interpolates the training data.
                assert!(
                    mean_absolute_error(&lr.predict(&x).unwrap(), &y) < 0.05,
                    "{solver:?} normalize={normalize}"
                );
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn serde() {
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

        let y = vec![
            83.0, 88.5, 88.2, 89.5, 96.2, 98.1, 99.0, 100.0, 101.2, 104.6, 108.4, 110.8, 112.6,
            114.2, 115.7, 116.9,
        ];

        let lr = RidgeRegression::fit(&x, &y, Default::default()).unwrap();

        let deserialized_lr: RidgeRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> =
            postcard::from_bytes(&postcard::to_allocvec(&lr).unwrap()).unwrap();

        assert_eq!(lr, deserialized_lr);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_fit_should_not_panic() {
        let model: RidgeRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> = RidgeRegression::new();
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let yhat = model.predict(&x);
        assert!(yhat.is_err());
        let msg = "'fit' should be called before calling 'predict'";
        assert_eq!(yhat.err(), Some(Failed::predict(msg)));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_matches_sklearn() {
        let (x, y) = (test_data::x(), test_data::Y.to_vec());
        // normalize = true: sklearn Ridge(alpha=0.5) on StandardScaler().fit(X, sample_weight=w)
        // normalize = false: sklearn Ridge(alpha=0.5, fit_intercept=False)
        let cases = [
            (
                true,
                [1.1158657508, -1.02435418, 1.2229085776],
                2.0041984083,
            ),
            (false, [1.191682771, -0.6253415502, 1.7959810395], 0.0),
        ];
        for (normalize, expected, intercept) in cases {
            for solver in [
                RidgeRegressionSolverName::Cholesky,
                RidgeRegressionSolverName::SVD,
            ] {
                let parameters = RidgeRegressionParameters::default()
                    .with_alpha(0.5)
                    .with_normalize(normalize)
                    .with_fit_intercept(normalize)
                    .with_solver(solver);
                let ridge =
                    RidgeRegression::fit_with_weights(&x, &y, &test_data::WEIGHTS, parameters)
                        .unwrap();
                test_data::assert_close(ridge.coefficients().iterator(0).copied(), &expected, 1e-9);
                assert!((ridge.intercept() - intercept).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn fit_with_weights_intercept_without_normalization() {
        let x = test_data::x();
        let y = test_data::Y.to_vec();
        let shifted_y: Vec<f64> = y.iter().map(|value| value + 5.0).collect();
        let parameters = RidgeRegressionParameters::default()
            .with_alpha(0.5)
            .with_normalize(false);
        let model =
            RidgeRegression::fit_with_weights(&x, &y, &test_data::WEIGHTS, parameters.clone())
                .unwrap();
        let shifted_model =
            RidgeRegression::fit_with_weights(&x, &shifted_y, &test_data::WEIGHTS, parameters)
                .unwrap();

        test_data::assert_close(
            model.coefficients().iterator(0).copied(),
            &shifted_model
                .coefficients()
                .iterator(0)
                .copied()
                .collect::<Vec<_>>(),
            1e-10,
        );
        assert!((*shifted_model.intercept() - *model.intercept() - 5.0).abs() < 1e-10);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_equals_fit_on_repeated_rows() {
        let x = test_data::x();
        // unit weights, integer weights and a zero weight against fit on the expanded data
        for counts in [[1; 8], test_data::COUNTS, test_data::COUNTS_ZERO] {
            let weights = test_data::as_weights(&counts);
            let (x_rep, y_rep) = test_data::repeat_rows(&counts);
            for normalize in [true, false] {
                let parameters = RidgeRegressionParameters::default()
                    .with_alpha(0.5)
                    .with_normalize(normalize);
                let weighted = RidgeRegression::fit_with_weights(
                    &x,
                    &test_data::Y.to_vec(),
                    &weights,
                    parameters.clone(),
                )
                .unwrap();
                let ridge = RidgeRegression::fit(&x_rep, &y_rep, parameters).unwrap();
                let expected: Vec<f64> = ridge.coefficients().iterator(0).copied().collect();
                test_data::assert_close(
                    weighted.coefficients().iterator(0).copied(),
                    &expected,
                    1e-10,
                );
                assert!((weighted.intercept() - ridge.intercept()).abs() < 1e-10);
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_f32() {
        // 1e7 is added to y, which changes only the intercept
        let (x, y, y_ref) = test_data::f32_with_offset();
        let parameters = RidgeRegressionParameters::default().with_alpha(0.5);
        let ridge =
            RidgeRegression::fit_with_weights(&x, &y, &test_data::WEIGHTS, parameters.clone())
                .unwrap();
        let reference = RidgeRegression::fit_with_weights(
            &test_data::x(),
            &y_ref,
            &test_data::WEIGHTS,
            RidgeRegressionParameters::default().with_alpha(0.5),
        )
        .unwrap();
        let expected: Vec<f64> = reference.coefficients().iterator(0).copied().collect();
        test_data::assert_close(
            ridge.coefficients().iterator(0).map(|&v| v as f64),
            &expected,
            1e-4,
        );
        let y_hat = ridge.predict(&x).unwrap();
        let y_hat_ref = reference.predict(&test_data::x()).unwrap();
        for i in 0..8 {
            assert!(
                (y_hat[i] as f64 - 1e7 - y_hat_ref[i]).abs() <= test_data::F32_PREDICTION_TOL,
                "row {i}: {} {}",
                y_hat[i],
                y_hat_ref[i]
            );
        }
    }

    type Model = RidgeRegression<f64, f64, DenseMatrix<f64>, Vec<f64>>;

    /// `fit_with_weights` with integer weights `counts` gives the same result as `fit` on `x` with
    /// row i repeated `counts[i]` times: the same coefficients and intercept, or the same error.
    fn assert_weighted_as_repeated(
        x: &DenseMatrix<f64>,
        y: &[f64],
        counts: &[usize],
        parameters: RidgeRegressionParameters<f64>,
    ) -> Result<Model, Failed> {
        let p = x.shape().1;
        let rows: Vec<usize> = (0..counts.len()).flat_map(|i| vec![i; counts[i]]).collect();
        let x_rep = DenseMatrix::from_iterator(
            rows.iter()
                .flat_map(|&i| (0..p).map(move |j| *x.get((i, j)))),
            rows.len(),
            p,
            0,
        );
        let y_rep: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
        let weights: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
        let weighted = Model::fit_with_weights(x, &y.to_vec(), &weights, parameters.clone());
        let unweighted = Model::fit(&x_rep, &y_rep, parameters.clone());
        match (&weighted, &unweighted) {
            (Ok(a), Ok(b)) => {
                let expected: Vec<f64> = b.coefficients().iterator(0).copied().collect();
                test_data::assert_close(a.coefficients().iterator(0).copied(), &expected, 1e-10);
                assert!((a.intercept() - b.intercept()).abs() < 1e-10);
            }
            _ => assert_eq!(
                weighted.as_ref().err(),
                unweighted.as_ref().err(),
                "counts {counts:?}, {parameters:?}"
            ),
        }
        weighted
    }

    fn ridge_parameters(
        solver: RidgeRegressionSolverName,
        alpha: f64,
        normalize: bool,
    ) -> RidgeRegressionParameters<f64> {
        RidgeRegressionParameters {
            solver,
            alpha,
            normalize,
            fit_intercept: true,
        }
    }

    const SOLVERS: [RidgeRegressionSolverName; 2] = [
        RidgeRegressionSolverName::Cholesky,
        RidgeRegressionSolverName::SVD,
    ];

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_validates_alpha_and_data_as_fit() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.], &[4., 3.], &[5., 1.]]).unwrap();
        let y = [1., 2., 3., 4.];
        for alpha in [-1., f64::NAN, f64::INFINITY] {
            for counts in [[1; 4], [1, 2, 1, 3]] {
                let result = assert_weighted_as_repeated(
                    &x,
                    &y,
                    &counts,
                    ridge_parameters(SOLVERS[0].clone(), alpha, true),
                );
                assert_eq!(
                    result.err(),
                    Some(Failed::fit("alpha should be finite and >= 0"))
                );
            }
        }

        let empty = DenseMatrix::<f64>::new(0, 2, vec![], false).unwrap();
        let result = assert_weighted_as_repeated(&empty, &[], &[], Default::default());
        assert_eq!(
            result.err(),
            Some(Failed::fit("X should have at least one row"))
        );

        // a non-finite value in a row with a positive weight is an error, as in `fit`
        let x_nan = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.], &[4., f64::NAN], &[5., 1.]])
            .unwrap();
        let result = assert_weighted_as_repeated(&x_nan, &y, &[1; 4], Default::default());
        assert_eq!(
            result.err(),
            Some(Failed::fit("X and y should only contain finite values"))
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_fewer_rows_than_columns() {
        // with alpha > 0, the same result as `fit`
        let x = DenseMatrix::from_2d_array(&[
            &[1., 2., 0.5, 4.],
            &[2., 1., 1.5, 0.],
            &[4., 3., 2.5, 1.],
        ])
        .unwrap();
        let y = [1., 3., 2.];
        for solver in SOLVERS {
            for normalize in [true, false] {
                for counts in [[1; 3], [1, 2, 1]] {
                    let parameters = ridge_parameters(solver.clone(), 0.5, normalize);
                    assert!(assert_weighted_as_repeated(&x, &y, &counts, parameters).is_ok());
                }
            }
        }

        // with alpha = 0, an error. Only the rows with a positive weight count.
        let x = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.], &[4., 3.], &[5., 1.]]).unwrap();
        let y = [1., 2., 3., 4.];
        let underdetermined = Some(Failed::fit(
            "The system is underdetermined: n_samples = 2, n_features = 2. \
             Need n_samples >= n_features + 1 when alpha = 0.",
        ));
        let x_2x2 = DenseMatrix::from_2d_array(&[&[1., 2.], &[2., 1.]]).unwrap();
        for normalize in [true, false] {
            let parameters = ridge_parameters(SOLVERS[0].clone(), 0., normalize);
            let result = assert_weighted_as_repeated(&x_2x2, &y[..2], &[1, 1], parameters.clone());
            assert_eq!(result.err(), underdetermined);
            let result = Model::fit_with_weights(&x, &y.to_vec(), &[0.5, 2., 0., 0.], parameters);
            assert_eq!(result.err(), underdetermined);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_constant_column() {
        // With the intercept, the constant column is centered to zero and gets coefficient 0.
        let x = DenseMatrix::from_2d_array(&[&[1., 7.], &[2., 7.], &[3., 7.], &[4., 7.]]).unwrap();
        let y = [2.1, 3.9, 6.2, 7.8];
        for solver in SOLVERS {
            for counts in [[1; 4], [1, 3, 2, 1]] {
                let parameters = ridge_parameters(solver.clone(), 0.1, true);
                let ridge = assert_weighted_as_repeated(&x, &y, &counts, parameters).unwrap();
                assert_eq!(*ridge.coefficients().get((1, 0)), 0.);
            }
            let parameters = ridge_parameters(solver.clone(), 0.1, true);
            let ridge =
                Model::fit_with_weights(&x, &y.to_vec(), &[0.3, 2., 1.7, 1.], parameters).unwrap();
            assert_eq!(*ridge.coefficients().get((1, 0)), 0.);
            assert!(ridge.intercept().is_finite());
        }

        // with alpha = 0, Cholesky fails as in `fit` and SVD gives the minimum norm solution
        for counts in [[1; 4], [1, 3, 2, 1]] {
            let parameters = ridge_parameters(RidgeRegressionSolverName::Cholesky, 0., true);
            assert!(assert_weighted_as_repeated(&x, &y, &counts, parameters).is_err());
            let parameters = ridge_parameters(RidgeRegressionSolverName::SVD, 0., true);
            let ridge = assert_weighted_as_repeated(&x, &y, &counts, parameters).unwrap();
            assert_eq!(*ridge.coefficients().get((1, 0)), 0.);
        }
    }

    #[test]
    fn ridge_u8_targets_match_f64_targets() {
        // The sum of the targets (860) does not fit u8.
        let x = DenseMatrix::<f64>::from_2d_array(&[&[0.0], &[1.0], &[2.0], &[3.0]]).unwrap();
        let params = RidgeRegressionParameters::default();
        let narrow = RidgeRegression::fit(&x, &vec![200u8, 210, 220, 230], params.clone()).unwrap();
        let wide = RidgeRegression::fit(&x, &vec![200.0, 210.0, 220.0, 230.0], params).unwrap();
        assert!((narrow.intercept() - wide.intercept()).abs() < 1e-9);
        assert!((narrow.coefficients().get((0, 0)) - wide.coefficients().get((0, 0))).abs() < 1e-9);
    }
}
