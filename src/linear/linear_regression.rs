//! # Linear Regression
//!
//! Linear regression is a very straightforward approach for predicting a quantitative response \\(y\\) on the basis of a linear combination of explanatory variables \\(X\\).
//! Linear regression assumes that there is approximately a linear relationship between \\(X\\) and \\(y\\). Formally, we can write this linear relationship as
//!
//! \\[y \approx \beta_0 + \sum_{i=1}^n \beta_iX_i + \epsilon\\]
//!
//! where \\(\epsilon\\) is a mean-zero random error term and the regression coefficients \\(\beta_0, \beta_0, ... \beta_n\\) are unknown, and must be estimated.
//!
//! While regression coefficients can be estimated directly by solving
//!
//! \\[\hat{\beta} = (X^TX)^{-1}X^Ty \\]
//!
//! the \\((X^TX)^{-1}\\) term is both computationally expensive and numerically unstable. An alternative approach is to use a matrix decomposition to avoid this operation.
//! `smartcore` uses [SVD](../../linalg/svd/index.html) and [QR](../../linalg/qr/index.html) matrix decomposition to find estimates of \\(\hat{\beta}\\).
//! For widely different column scales, the default SVD solver divides each design
//! column by its largest absolute value and converts the fitted coefficients back
//! to the original units. Zero columns get zero coefficients. It uses the
//! original solve if the remaining scaled design is
//! rank deficient or nearly singular, to preserve the minimum norm in original units.
//!
//! The QR decomposition is more computationally efficient and more numerically stable than calculating the normal equation directly,
//! but does not work for all data matrices. Unlike the QR decomposition, all matrices have an SVD decomposition.
//!
//! ### Examples
//!
//! #### Single-Output Regression
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::linear_regression::*;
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
//! let lr = LinearRegression::fit(&x, &y,
//!             LinearRegressionParameters::default().
//!             with_solver(LinearRegressionSolverName::QR)).unwrap();
//!
//! let y_hat = lr.predict(&x).unwrap();
//! ```
//!
//! #### Multi-Output Regression
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::linear_regression::*;
//!
//! let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 1.0], &[3.0, 4.0], &[4.0, 3.0]]).unwrap();
//! let y = DenseMatrix::from_2d_array(&[&[4.0, 1.5], &[5.0, 3.0], &[10.0, 0.5], &[11.0, 2.0]]).unwrap();
//!
//! let model = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
//!     &x,
//!     &y,
//!     Default::default(),
//! ).unwrap();
//!
//! let y_hat = model.predict_matrix(&x).unwrap();
//! ```
//!
//! ### Statistical inference
//!
//! For a model with one target, [`LinearRegression::summary`] computes statistics that show how reliable the estimated coefficients are.
//! Let \\(N\\) be the number of observations, \\(p\\) the number of features and \\(A = [X, 1]\\) the design matrix with the intercept column.
//! If the errors \\(\epsilon\\) are independent, with mean zero and constant variance \\(\sigma^2\\), then \\(Var(\hat{\beta}) = (A^TA)^{-1}\sigma^2\\).
//! The summary uses these estimates:
//!
//! * the error variance, \\(\hat{\sigma}^2 = \frac{RSS}{N - p - 1}\\), with \\(RSS = \sum_{i=1}^N (y_i - \hat{y}_i)^2\\). Its square root \\(\hat{\sigma}\\) is the residual standard error;
//! * the standard error of a coefficient, \\(se(\hat{\beta}_j) = \hat{\sigma}\sqrt{v_j}\\), where \\(v_j\\) is the j-th diagonal element of \\((A^TA)^{-1}\\);
//! * the t-statistic, \\(t_j = \hat{\beta}_j / se(\hat{\beta}_j)\\), for the test that the coefficient is zero when the other features are in the model;
//! * \\(R^2 = 1 - RSS / TSS\\), with \\(TSS = \sum_{i=1}^N (y_i - \bar{y})^2\\), and the adjusted \\(R^2 = 1 - (1 - R^2)\frac{N - 1}{N - p - 1}\\);
//! * the F-statistic, \\(F = \frac{(TSS - RSS) / p}{RSS / (N - p - 1)}\\), for the test that all the coefficients (not the intercept) are zero.
//!   The summary calculates \\(TSS - RSS\\) as the sum of squares of the centered fitted values, because the difference loses small effects.
//!
//! `smartcore` does not compute \\(A^TA\\), because this product squares the condition number. It centers each feature and scales it
//! to length 1. The result is a matrix \\(Z\\) with the SVD \\(Z = USV^T\\), thus \\((Z^TZ)^{-1} = VS^{-2}V^T\\).
//! The elements \\(v_j\\) come from this matrix, the scales and the means of the features.
//!
//! ## References:
//!
//! * ["Pattern Recognition and Machine Learning", C.M. Bishop, Linear Models for Regression](https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf)
//! * ["An Introduction to Statistical Learning", James G., Witten D., Hastie T., Tibshirani R., 3. Linear Regression](http://faculty.marshall.usc.edu/gareth-james/ISL/)
//! * ["Numerical Recipes: The Art of Scientific Computing",  Press W.H., Teukolsky S.A., Vetterling W.T, Flannery B.P, 3rd ed., Section 15.4 General Linear Least Squares](http://numerical.recipes/)
//! * ["The Elements of Statistical Learning", Hastie T., Tibshirani R., Friedman J., 2nd ed., 3.2 Linear Regression Models and Least Squares](https://hastie.su.domains/ElemStatLearn/)
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use core::fmt::Debug;
use core::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{Predictor, SupervisedEstimator};
use crate::error::{Failed, FailedError};
use crate::linalg::basic::arrays::{Array, Array1, Array2, ArrayView1, MutArray};
use crate::linalg::basic::matrix::DenseMatrix;
use crate::linalg::traits::qr::QRDecomposable;
use crate::linalg::traits::svd::{SVD, SVDDecomposable};
use crate::linear::sample_weight::{WeightedRows, checked_from_iterator, conversion_error};
use crate::numbers::basenum::Number;
use crate::numbers::realnum::RealNumber;

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Default, Clone, Eq, PartialEq)]
/// Approach to use for estimation of regression coefficients. QR is more efficient but SVD is more stable.
pub enum LinearRegressionSolverName {
    /// QR decomposition, see [QR](../../linalg/qr/index.html)
    QR,
    #[default]
    /// SVD decomposition, see [SVD](../../linalg/svd/index.html)
    SVD,
}

/// Linear Regression parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct LinearRegressionParameters {
    /// Solver to use for estimation of regression coefficients.
    pub solver: LinearRegressionSolverName,
}

impl Default for LinearRegressionParameters {
    fn default() -> Self {
        LinearRegressionParameters {
            solver: LinearRegressionSolverName::SVD,
        }
    }
}

/// Linear Regression
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
pub struct LinearRegression<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
    Y,
> {
    coefficients: Option<X>,
    intercept: Option<X>,
    _phantom_tx: PhantomData<TX>,
    _phantom_ty: PhantomData<TY>,
    _phantom_y: PhantomData<Y>,
}

/// Statistics that describe the fit of a single-output [`LinearRegression`] model.
///
/// Use [`LinearRegression::summary`] to compute these values.
/// See the [module documentation](index.html#statistical-inference) for the formulas.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearRegressionSummary<T: RealNumber> {
    standard_errors: Vec<T>,
    intercept_standard_error: T,
    t_statistics: Vec<T>,
    intercept_t_statistic: T,
    residual_standard_error: T,
    r2: T,
    adjusted_r2: T,
    f_statistic: T,
    degrees_of_freedom: usize,
}

impl<T: RealNumber> LinearRegressionSummary<T> {
    /// Standard error of each coefficient, in the order of the features.
    pub fn standard_errors(&self) -> &[T] {
        &self.standard_errors
    }

    /// Standard error of the intercept.
    pub fn intercept_standard_error(&self) -> T {
        self.intercept_standard_error
    }

    /// t-statistic of each coefficient, in the order of the features.
    /// It is the coefficient divided by its standard error.
    pub fn t_statistics(&self) -> &[T] {
        &self.t_statistics
    }

    /// t-statistic of the intercept.
    pub fn intercept_t_statistic(&self) -> T {
        self.intercept_t_statistic
    }

    /// Estimate of the standard deviation of the errors, \\(\hat{\sigma}\\).
    pub fn residual_standard_error(&self) -> T {
        self.residual_standard_error
    }

    /// Coefficient of determination, \\(R^2\\).
    pub fn r2(&self) -> T {
        self.r2
    }

    /// \\(R^2\\) adjusted for the number of features.
    pub fn adjusted_r2(&self) -> T {
        self.adjusted_r2
    }

    /// F-statistic of the test that all the coefficients (not the intercept) are zero.
    pub fn f_statistic(&self) -> T {
        self.f_statistic
    }

    /// Residual degrees of freedom, \\(N - p - 1\\).
    pub fn degrees_of_freedom(&self) -> usize {
        self.degrees_of_freedom
    }
}

impl LinearRegressionParameters {
    /// Solver to use for estimation of regression coefficients.
    pub fn with_solver(mut self, solver: LinearRegressionSolverName) -> Self {
        self.solver = solver;
        self
    }
}

/// Linear Regression grid search parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct LinearRegressionSearchParameters {
    /// Solver to use for estimation of regression coefficients.
    pub solver: Vec<LinearRegressionSolverName>,
}

/// Linear Regression grid search iterator
pub struct LinearRegressionSearchParametersIterator {
    linear_regression_search_parameters: LinearRegressionSearchParameters,
    current_solver: usize,
}

impl IntoIterator for LinearRegressionSearchParameters {
    type Item = LinearRegressionParameters;
    type IntoIter = LinearRegressionSearchParametersIterator;

    fn into_iter(self) -> Self::IntoIter {
        LinearRegressionSearchParametersIterator {
            linear_regression_search_parameters: self,
            current_solver: 0,
        }
    }
}

impl Iterator for LinearRegressionSearchParametersIterator {
    type Item = LinearRegressionParameters;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_solver == self.linear_regression_search_parameters.solver.len() {
            return None;
        }

        let next = LinearRegressionParameters {
            solver: self.linear_regression_search_parameters.solver[self.current_solver].clone(),
        };

        self.current_solver += 1;

        Some(next)
    }
}

impl Default for LinearRegressionSearchParameters {
    fn default() -> Self {
        let default_params = LinearRegressionParameters::default();

        LinearRegressionSearchParameters {
            solver: vec![default_params.solver],
        }
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
    Y,
> PartialEq for LinearRegression<TX, TY, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        let intercepts_match = match (&self.intercept, &other.intercept) {
            (Some(a), Some(b)) => {
                a.shape() == b.shape()
                    && a.iterator(0)
                        .zip(b.iterator(0))
                        .all(|(&x, &y)| (x - y).abs() <= TX::epsilon())
            }
            (None, None) => true,
            _ => false,
        };

        let coefficients_match = match (&self.coefficients, &other.coefficients) {
            (Some(a), Some(b)) => {
                a.shape() == b.shape()
                    && a.iterator(0)
                        .zip(b.iterator(0))
                        .all(|(&x, &y)| (x - y).abs() <= TX::epsilon())
            }
            (None, None) => true,
            _ => false,
        };

        intercepts_match && coefficients_match
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> SupervisedEstimator<X, Y, LinearRegressionParameters> for LinearRegression<TX, TY, X, Y>
{
    fn new() -> Self {
        Self {
            coefficients: Option::None,
            intercept: Option::None,
            _phantom_tx: PhantomData,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        }
    }

    fn fit(x: &X, y: &Y, parameters: LinearRegressionParameters) -> Result<Self, Failed> {
        LinearRegression::fit(x, y, parameters)
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> Predictor<X, Y> for LinearRegression<TX, TY, X, Y>
{
    fn predict(&self, x: &X) -> Result<Y, Failed> {
        self.predict(x)
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
    Y,
> LinearRegression<TX, TY, X, Y>
{
    /// Fits Linear Regression to your data.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - _NxK_ matrix with _N_ observations and _K_ target values in each observation.
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    pub fn fit_matrix<YM: Array2<TX>>(
        x: &X,
        y: &YM,
        parameters: LinearRegressionParameters,
    ) -> Result<LinearRegression<TX, TY, X, Y>, Failed> {
        let (x_nrows, num_attributes) = x.shape();
        let (y_nrows, num_targets) = y.shape();

        if x_nrows != y_nrows {
            return Err(Failed::fit(
                "Number of rows of X doesn't match number of rows of Y",
            ));
        }

        // The intercept column adds one unknown, so the solved system has
        // num_attributes + 1 columns. Both solvers below need at least that
        // many rows; a shorter system is underdetermined (#435).
        if x_nrows < num_attributes + 1 {
            return Err(Failed::fit(&format!(
                "The system is underdetermined: n_samples = {x_nrows}, \
                 n_features = {num_attributes}. Need n_samples >= n_features + 1."
            )));
        }

        // Augment X with column of ones for intercept fitting
        let a = x.h_stack(&X::ones(x_nrows, 1));

        // Convert Y into X storage; both iterator(0) and from_iterator(axis = 0)
        // traverse logical row-major order for every Array2 implementation
        let y_x = X::from_iterator(y.iterator(0).copied(), y_nrows, num_targets, 0);

        // Solve A * W = Y for W matrix of size (num_attributes + 1) x K
        let w = match parameters.solver {
            LinearRegressionSolverName::QR => a.qr_solve_mut(y_x)?,
            LinearRegressionSolverName::SVD => solve_svd(a, y_x)?,
        };

        let weights = X::from_slice(w.slice(0..num_attributes, 0..num_targets).as_ref());
        let intercept = X::from_slice(
            w.slice(num_attributes..num_attributes + 1, 0..num_targets)
                .as_ref(),
        );

        Ok(LinearRegression {
            intercept: Some(intercept),
            coefficients: Some(weights),
            _phantom_tx: PhantomData,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    /// Fits Linear Regression with a weight for each sample (weighted least squares).
    /// The fit minimizes \\(\sum_i w_i \lVert y_i - x_i W - b \rVert^2\\), as scikit-learn does.
    /// A row with weight 0 is removed before the fit. Multiplying all weights by the same factor does not change the result.
    /// The checks on the number of rows count only the rows with a positive weight. Rows with weight 0 are not read,
    /// so they can contain any value. A value that is not finite in a row with a positive weight returns an error.
    /// With the QR solver, linearly dependent columns (for example a repeated column) give the error "Matrix is rank
    /// deficient." only when the decomposition detects them, which it does not always do. This is the same solver as in
    /// `fit`, but the weighted fit centers the data, so the result for the same data can differ from `fit`. Use the SVD
    /// solver for such data: it returns the minimum norm solution.
    /// The fit makes a copy of `x` and `y` with each row multiplied by `sqrt(w_i)`. These copies are additional allocations.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - _NxK_ matrix with _N_ observations and _K_ target values in each observation.
    /// * `sample_weights` - _N_ weights, one for each row of `x`. The weights must be finite and non-negative, and their sum must be positive and finite.
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    ///
    /// ```
    /// use smartcore::linalg::basic::arrays::Array;
    /// use smartcore::linalg::basic::matrix::DenseMatrix;
    /// use smartcore::linear::linear_regression::*;
    ///
    /// let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0]]).unwrap();
    /// let y = DenseMatrix::from_2d_array(&[&[2.0, 1.0], &[4.0, 2.0], &[6.0, 3.0], &[100.0, 0.0]]).unwrap();
    ///
    /// // The last row has weight 0, so it has no effect on the fit
    /// let model = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix_with_weights(
    ///     &x,
    ///     &y,
    ///     &[1.0, 1.0, 1.0, 0.0],
    ///     Default::default(),
    /// ).unwrap();
    ///
    /// assert!((model.coefficients().get((0, 0)) - 2.0).abs() < 1e-8);
    /// assert!((model.coefficients().get((0, 1)) - 1.0).abs() < 1e-8);
    /// ```
    pub fn fit_matrix_with_weights<YM: Array2<TX>>(
        x: &X,
        y: &YM,
        sample_weights: &[f64],
        parameters: LinearRegressionParameters,
    ) -> Result<LinearRegression<TX, TY, X, Y>, Failed> {
        let (x_nrows, num_attributes) = x.shape();
        let (y_nrows, num_targets) = y.shape();

        if x_nrows != y_nrows {
            return Err(Failed::fit(
                "Number of rows of X doesn't match number of rows of Y",
            ));
        }

        let rows = WeightedRows::new(sample_weights, x_nrows)?;
        let n_positive = rows.len();
        if n_positive < num_attributes + 1 {
            return Err(Failed::fit(&format!(
                "The system is underdetermined: n_samples with a positive weight = {n_positive}, \
                 n_features = {num_attributes}. Need n_samples >= n_features + 1."
            )));
        }

        // Center X and Y with the weighted means, so the intercept is not part of the solve
        // and a large offset in Y does not cost precision
        let (a, x_mean, _): (X, _, _) = rows.transform(x, true, false)?;
        let (b, y_mean, _): (X, _, _) = rows.transform(y, true, false)?;

        let w = match parameters.solver {
            LinearRegressionSolverName::QR => a.qr_solve_mut(b)?,
            LinearRegressionSolverName::SVD => solve_svd(a, b)?,
        };
        // the solvers return the solution in the first num_attributes rows
        let coefficients = X::from_slice(w.slice(0..num_attributes, 0..num_targets).as_ref());

        // in f64, so the intercept is rounded only once
        let intercept = checked_from_iterator(
            y_mean.iter().enumerate().map(|(k, &mean_k)| {
                x_mean
                    .iter()
                    .enumerate()
                    .try_fold(mean_k, |b, (j, &mean_j)| {
                        Some(b - mean_j * coefficients.get((j, k)).to_f64()?)
                    })
                    .and_then(TX::from_f64)
            }),
            1,
            num_targets,
        )?;

        Ok(LinearRegression {
            intercept: Some(intercept),
            coefficients: Some(coefficients),
            _phantom_tx: PhantomData,
            _phantom_ty: PhantomData,
            _phantom_y: PhantomData,
        })
    }

    /// Predict target values from `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict_matrix(&self, x: &X) -> Result<X, Failed> {
        match (&self.coefficients, &self.intercept) {
            (Some(coefficients), Some(intercept)) => {
                let (nrows, _) = x.shape();

                let (_, num_targets) = intercept.shape();

                let mut y_hat = x.matmul(coefficients);

                // Tile the 1xK intercept across all rows, then add in one pass
                let bias = X::from_iterator(
                    (0..nrows).flat_map(|_| intercept.iterator(0).copied()),
                    nrows,
                    num_targets,
                    0,
                );
                y_hat.add_mut(&bias);

                Ok(y_hat)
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

    /// Get estimate of intercept (first target for multi-output models)
    pub fn intercept(&self) -> &TX {
        self.intercept.as_ref().unwrap().get((0, 0))
    }

    /// Get estimates of intercepts as a _1xK_ matrix
    pub fn intercept_matrix(&self) -> &X {
        self.intercept.as_ref().unwrap()
    }
}

impl<
    TX: Number + RealNumber,
    TY: Number,
    X: Array2<TX> + QRDecomposable<TX> + SVDDecomposable<TX>,
    Y: Array1<TY>,
> LinearRegression<TX, TY, X, Y>
{
    /// Fits Linear Regression to your data.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    pub fn fit(
        x: &X,
        y: &Y,
        parameters: LinearRegressionParameters,
    ) -> Result<LinearRegression<TX, TY, X, Y>, Failed> {
        let y_mat = X::from_iterator(
            y.iterator(0).map(|&v| TX::from(v).unwrap()),
            y.shape(),
            1,
            0,
        );
        Self::fit_matrix(x, &y_mat, parameters)
    }

    /// Fits Linear Regression with a weight for each sample (weighted least squares).
    /// See [`LinearRegression::fit_matrix_with_weights`].
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `sample_weights` - _N_ weights, one for each row of `x`. The weights must be finite and non-negative, and their sum must be positive and finite.
    /// * `parameters` - other parameters, use `Default::default()` to set parameters to default values.
    ///
    /// ```
    /// use smartcore::linalg::basic::arrays::Array;
    /// use smartcore::linalg::basic::matrix::DenseMatrix;
    /// use smartcore::linear::linear_regression::*;
    ///
    /// let x: DenseMatrix<f64> = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0]]).unwrap();
    /// let y: Vec<f64> = vec![2.0, 4.0, 6.0, 100.0];
    ///
    /// // The last row has weight 0, so it has no effect on the fit
    /// let lr = LinearRegression::fit_with_weights(&x, &y, &[1.0, 1.0, 1.0, 0.0], Default::default())
    ///     .unwrap();
    ///
    /// assert!((lr.coefficients().get((0, 0)) - 2.0).abs() < 1e-8);
    /// assert!(lr.intercept().abs() < 1e-8);
    /// ```
    pub fn fit_with_weights(
        x: &X,
        y: &Y,
        sample_weights: &[f64],
        parameters: LinearRegressionParameters,
    ) -> Result<LinearRegression<TX, TY, X, Y>, Failed> {
        let y_mat: X = checked_from_iterator(y.iterator(0).map(|&v| TX::from(v)), y.shape(), 1)?;
        Self::fit_matrix_with_weights(x, &y_mat, sample_weights, parameters)
    }

    /// Predict target values from `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict(&self, x: &X) -> Result<Y, Failed> {
        let y_hat_mat = self.predict_matrix(x)?;
        let (nrows, _) = x.shape();
        Ok(Y::from_iterator(
            y_hat_mat.iterator(0).map(|&v| TY::from(v).unwrap()),
            nrows,
        ))
    }

    /// Computes the standard errors, the t-statistics, \\(R^2\\), the adjusted \\(R^2\\)
    /// and the F-statistic of the fitted model.
    /// See the [module documentation](index.html#statistical-inference) for the formulas.
    /// * `x` - the _NxM_ matrix that you used to fit the model.
    /// * `y` - the target values that you used to fit the model.
    ///
    /// The statistics are valid only for the data of an unweighted fit, not for a model from
    /// [`LinearRegression::fit_with_weights`]. The model does not keep the training data, so the
    /// method only checks that the model is the least squares solution for `x` and `y`.
    ///
    /// The method returns an error when:
    /// * the model has no coefficients, no feature, or more than one target;
    /// * the shapes of `x` and `y` do not agree with the model;
    /// * _N_ is not larger than _M + 1_, thus no degrees of freedom remain for the error variance;
    /// * `x` or `y` has a value that is not finite, or a sum of squares overflows;
    /// * the columns of `x` and the intercept column are linearly dependent, for example when a
    ///   feature is constant or when two features are collinear;
    /// * the model is not the least squares solution for `x` and `y`: a t-statistic can be wrong by
    ///   more than 0.1. This error also occurs when the solver loses too much precision. Examples
    ///   are values that are very large compared to their range, and `f32` data with many rows. To
    ///   prevent this error, center the features and the target before the fit, or use `f64`;
    /// * all values of `y` are equal, or `y` is an exact linear function of `x`. The residuals then
    ///   contain only rounding errors, and the statistics have no meaning. Rounding errors that are
    ///   independent of `x` can look like noise. Then the method returns very large t-statistics.
    ///
    /// ```
    /// use smartcore::linalg::basic::matrix::DenseMatrix;
    /// use smartcore::linear::linear_regression::*;
    ///
    /// let x: DenseMatrix<f64> = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0], &[5.0], &[6.0]]).unwrap();
    /// let y: Vec<f64> = vec![1.2, 1.9, 3.2, 3.8, 5.1, 5.8];
    ///
    /// let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();
    /// let summary = lr.summary(&x, &y).unwrap();
    ///
    /// assert!((summary.standard_errors()[0] - 0.0437).abs() < 1e-4);
    /// assert!((summary.t_statistics()[0] - 21.7035).abs() < 1e-4);
    /// assert!((summary.adjusted_r2() - 0.9895).abs() < 1e-4);
    /// ```
    pub fn summary(&self, x: &X, y: &Y) -> Result<LinearRegressionSummary<TX>, Failed> {
        let (Some(coefficients), Some(intercept)) = (&self.coefficients, &self.intercept) else {
            return Err(Failed::predict(
                "'fit' should be called before calling 'summary'",
            ));
        };

        let (n_samples, n_features) = x.shape();
        let (n_coefficients, n_targets) = coefficients.shape();
        if n_targets != 1 {
            return Err(Failed::input(
                "'summary' supports only models with one target",
            ));
        }
        if n_features == 0 {
            return Err(Failed::input("'summary' needs at least one feature"));
        }
        if n_features != n_coefficients {
            return Err(Failed::input(&format!(
                "X has {n_features} features, but the model has {n_coefficients} coefficients"
            )));
        }
        if y.shape() != n_samples {
            return Err(Failed::input(&format!(
                "Number of rows of X ({n_samples}) doesn't match the length of y ({})",
                y.shape()
            )));
        }
        // The model has n_features + 1 parameters: the coefficients and the intercept
        if n_samples <= n_features + 1 {
            return Err(Failed::input(&format!(
                "No residual degrees of freedom: n_samples = {n_samples}, \
                 n_features = {n_features}. Need n_samples > n_features + 1."
            )));
        }
        let degrees_of_freedom = n_samples - n_features - 1;

        // The calculations use f64, so f32 data and integer targets do not lose precision
        let beta = coefficients
            .iterator(0)
            .chain(intercept.iterator(0))
            .map(|v| v.to_f64())
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(conversion_error)?;
        let residuals = residuals(x, y, &beta)?;
        let rss = residuals.dot(&residuals);
        let tss = y.variance() * n_samples as f64;
        if !rss.is_finite() || !tss.is_finite() {
            return Err(Failed::input(
                "X or y has a value that is not finite, or a sum of squares overflows",
            ));
        }
        if tss == 0.0 {
            return Err(Failed::input(
                "All values of y are equal, thus R^2 and the F-statistic are not defined",
            ));
        }
        let sigma2 = rss / degrees_of_freedom as f64;
        let sigma = sigma2.sqrt();

        let design = CenteredDesign::new(x)?;
        // The residuals of a least squares fit are orthogonal to the columns of A. If they are not,
        // the length of their projection on these columns is the error of the fitted values.
        // This error changes a t-statistic by at most error / sigma, if sigma is correct.
        // The equality is for an exact fit, where both values can be 0.
        if design.projection_length(&residuals) >= 0.1 * sigma {
            return Err(Failed::because(
                FailedError::SolutionFailed,
                "The model is not the least squares solution for X and y: the data is not the \
                 training data, the fit has weights, the solver lost too much precision, or y is \
                 an exact linear function of X",
            ));
        }
        let standard_errors: Vec<f64> = design
            .inverse_gram_diagonal_sqrt()
            .iter()
            .map(|v| v * sigma)
            .collect();

        let r2 = 1.0 - rss / tss;
        let adjusted_r2 = 1.0 - (1.0 - r2) * (n_samples - 1) as f64 / degrees_of_freedom as f64;
        // TSS - RSS loses the explained sum of squares when it is very small compared to TSS
        let explained = design.centered_fit_length(&beta[..n_features]).powi(2);
        let f_statistic = explained / (n_features as f64 * sigma2);

        let convert = |v: f64| TX::from_f64(v).ok_or_else(conversion_error);
        // The intercept is the last parameter
        Ok(LinearRegressionSummary {
            standard_errors: standard_errors[..n_features]
                .iter()
                .map(|&se| convert(se))
                .collect::<Result<_, _>>()?,
            intercept_standard_error: convert(standard_errors[n_features])?,
            t_statistics: beta[..n_features]
                .iter()
                .zip(standard_errors.iter())
                .map(|(&b, &se)| convert(b / se))
                .collect::<Result<_, _>>()?,
            intercept_t_statistic: convert(beta[n_features] / standard_errors[n_features])?,
            residual_standard_error: convert(sigma)?,
            r2: convert(r2)?,
            adjusted_r2: convert(adjusted_r2)?,
            f_statistic: convert(f_statistic)?,
            degrees_of_freedom,
        })
    }
}

// Column scaling changes the minimum-norm solution when columns are dependent.
// Keep the original design available for that case.
fn solve_svd<T: RealNumber, X: SVDDecomposable<T>>(a: X, b: X) -> Result<X, Failed> {
    let (rows, cols) = a.shape();
    let mut scales = Vec::with_capacity(cols);
    let mut largest = T::zero();
    for j in 0..cols {
        let scale = a
            .get_col(j)
            .iterator(0)
            .try_fold(T::zero(), |m, v| v.is_finite().then(|| m.max(v.abs())));
        let Some(scale) = scale else {
            return a.svd_solve_mut(b);
        };
        if scale != T::zero() && !scale.is_normal() {
            return a.svd_solve_mut(b);
        }
        largest = largest.max(scale);
        scales.push(scale);
    }
    // Avoid an extra matrix allocation when column scales are comparable.
    let guard = T::epsilon().sqrt();
    if largest == T::zero() || scales.iter().all(|&s| s > largest * guard) {
        return a.svd_solve_mut(b);
    }
    // Zero columns do not affect the residual. Their minimum-norm coefficient is zero.
    let active = scales.iter().filter(|&&s| s != T::zero()).count();
    let mut scaled = X::zeros(rows, active);
    let mut dest = 0;
    for (j, &scale) in scales.iter().enumerate() {
        if scale == T::zero() {
            continue;
        }
        for i in 0..rows {
            scaled.set((i, dest), *a.get((i, j)) / scale);
        }
        dest += 1;
    }
    let Ok(svd) = scaled.svd_mut() else {
        return a.svd_solve_mut(b);
    };
    // Only use the equilibrated solve for clearly independent columns.
    if !svd.s.iter().all(|&s| s > guard * svd.s[0]) {
        return a.svd_solve_mut(b);
    }
    let mut result = svd.solve(b)?;
    // Expand backwards so that no coefficient is overwritten before it is read.
    for (i, &scale) in scales.iter().enumerate().rev() {
        if scale != T::zero() {
            dest -= 1;
        }
        for j in 0..result.shape().1 {
            let value = if scale == T::zero() {
                T::zero()
            } else {
                *result.get((dest, j)) / scale
            };
            if !value.is_finite() {
                return Err(Failed::fit(
                    "SVD coefficient is not finite in the original units",
                ));
            }
            result.set((i, j), value);
        }
    }
    Ok(result)
}

/// Returns the residuals of a linear model. The last element of `beta` is the intercept.
fn residuals<TX: RealNumber, TY: Number, X: Array2<TX>, Y: Array1<TY>>(
    x: &X,
    y: &Y,
    beta: &[f64],
) -> Result<Vec<f64>, Failed> {
    let n_features = beta.len() - 1;
    let mut residuals = Vec::with_capacity(y.shape());
    for (i, y_i) in y.iterator(0).enumerate() {
        let mut residual = y_i.to_f64().ok_or_else(conversion_error)? - beta[n_features];
        for (j, beta_j) in beta[..n_features].iter().enumerate() {
            residual -= beta_j * x.get((i, j)).to_f64().ok_or_else(conversion_error)?;
        }
        residuals.push(residual);
    }
    Ok(residuals)
}

/// SVD of the features. Each column has mean 0 and length 1.
/// The scales make the rank check independent of the units of the features.
struct CenteredDesign {
    svd: SVD<f64, DenseMatrix<f64>>,
    means: Vec<f64>,
    scales: Vec<f64>,
}

impl CenteredDesign {
    /// Returns an error if the columns of `x` and the intercept column are linearly dependent.
    /// The values of `x` must be finite.
    fn new<T: RealNumber, X: Array2<T>>(x: &X) -> Result<Self, Failed> {
        let (n_samples, n_features) = x.shape();
        let n = n_samples as f64;
        let singular = || {
            Failed::because(
                FailedError::SolutionFailed,
                "The columns of X and the intercept column are linearly dependent, \
                 thus the standard errors are not defined",
            )
        };

        let mut values = Vec::with_capacity(n_samples * n_features);
        let mut means = Vec::with_capacity(n_features);
        let mut scales = Vec::with_capacity(n_features);
        // Largest absolute value of each column, divided by the scale of the column
        let mut relative_sizes = Vec::with_capacity(n_features);
        for j in 0..n_features {
            let mut column = x
                .get_col(j)
                .iterator(0)
                .map(|v| v.to_f64())
                .collect::<Option<Vec<f64>>>()
                .ok_or_else(conversion_error)?;
            let max_abs = column.norm(f64::INFINITY);
            // Subtract the first value before the mean. Then a constant column becomes exactly 0,
            // and a large offset does not decrease the precision of the mean.
            let first = column[0];
            column.sub_scalar_mut(first);
            let mean_deviation = column.iter().map(|v| v / n).sum::<f64>();
            column.sub_scalar_mut(mean_deviation);
            let max_deviation = column.norm(f64::INFINITY);
            if max_deviation == 0.0 {
                return Err(singular());
            }
            // Divide by the largest deviation first, so the squares do not overflow
            let scale = max_deviation * column.div_scalar(max_deviation).norm2();
            column.div_scalar_mut(scale);
            values.extend(column);
            means.push(first + mean_deviation);
            scales.push(scale);
            relative_sizes.push(max_abs / scale);
        }
        // The SVD is faster with column-major storage
        let svd = DenseMatrix::new(n_samples, n_features, values, true)?.svd_mut()?;

        // The rounding of the values of X to `T` changes a singular value by at most the first term.
        // The second term is for the rounding errors of the SVD.
        let epsilon = T::epsilon().to_f64().ok_or_else(conversion_error)?;
        let tolerance = epsilon * n.sqrt() * relative_sizes.norm2()
            + n * f64::EPSILON * svd.s.norm(f64::INFINITY);
        if svd.s.iter().any(|&s| s <= tolerance) {
            return Err(singular());
        }
        Ok(Self { svd, means, scales })
    }

    /// Returns the length of the projection of `v` on the columns of \\(A = [X, 1]\\).
    fn projection_length(&self, v: &Vec<f64>) -> f64 {
        let on_intercept = v.sum() / (v.len() as f64).sqrt();
        v.xa(false, &self.svd.U).norm2().hypot(on_intercept)
    }

    /// Returns the length of the centered fitted values \\(X_c\beta\\), where \\(X_c\\) contains the
    /// centered features. Its square is the explained sum of squares.
    fn centered_fit_length(&self, coefficients: &[f64]) -> f64 {
        // X_c = U S V^T D, where D contains the scales, and U does not change the length
        let scaled: Vec<f64> = coefficients
            .iter()
            .zip(&self.scales)
            .map(|(coefficient, scale)| coefficient * scale)
            .collect();
        scaled.xa(false, &self.svd.V).mul(&self.svd.s).norm2()
    }

    /// Returns the square root of each diagonal element of \\((A^TA)^{-1}\\), where \\(A = [X, 1]\\).
    /// The last element is for the intercept column.
    fn inverse_gram_diagonal_sqrt(&self) -> Vec<f64> {
        // Length of S^-1 v
        let length = |v: &dyn ArrayView1<f64>| {
            let scaled: Vec<f64> = v
                .iterator(0)
                .zip(&self.svd.s)
                .map(|(v_k, s_k)| v_k / s_k)
                .collect();
            scaled.norm2()
        };
        let mut out: Vec<f64> = self
            .scales
            .iter()
            .enumerate()
            .map(|(j, scale)| length(self.svd.V.get_row(j).as_ref()) / scale)
            .collect();
        // For the intercept: 1/N + m^T (X_c^T X_c)^-1 m, where m contains the means of the features
        let scaled_means: Vec<f64> = self
            .means
            .iter()
            .zip(&self.scales)
            .map(|(mean, scale)| mean / scale)
            .collect();
        let n_samples = self.svd.U.shape().0 as f64;
        out.push(length(&scaled_means.xa(false, &self.svd.V)).hypot(n_samples.sqrt().recip()));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::linear::sample_weight::test_data;

    fn check_feature_units<T: RealNumber>(scales: &[f64], tolerance: f64) {
        let t = |v| T::from_f64(v).unwrap();
        let y = vec![t(1.), t(5.), t(-5.), t(-1.), t(2.), t(8.)];
        for &scale in scales {
            // y = 2 * (x0 / scale) - 3 * x1 + 3.
            let x = DenseMatrix::from_2d_array(&[
                &[t(-scale), t(0.)],
                &[t(scale), t(0.)],
                &[t(-scale), t(2.)],
                &[t(scale), t(2.)],
                &[t(scale), t(1.)],
                &[t(scale), t(-1.)],
            ])
            .unwrap();
            let query = DenseMatrix::from_2d_array(&[&[t(2. * scale), t(1.)]]).unwrap();
            for params in [
                LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR),
                LinearRegressionParameters::default(),
            ] {
                for weighted in [false, true] {
                    let model = if weighted {
                        LinearRegression::fit_with_weights(
                            &x,
                            &y,
                            &[1., 2., 3., 1., 2., 1.],
                            params.clone(),
                        )
                    } else {
                        LinearRegression::fit(&x, &y, params.clone())
                    }
                    .unwrap();
                    let prediction = model.predict(&query).unwrap()[0].to_f64().unwrap();
                    assert!(
                        (prediction - 4.).abs() < tolerance,
                        "{params:?}, {weighted}, {scale}: {prediction}"
                    );
                }
            }
        }
    }

    #[test]
    fn mixed_units_with_zero_columns() {
        let x = DenseMatrix::from_2d_array(&[
            &[0., -1e-8_f32, 0.],
            &[0., 0., 0.],
            &[0., 1e-8, 0.],
            &[0., 2e-8, 0.],
        ])
        .unwrap();
        let y = vec![1_f32, 3., 5., 7.];
        for weighted in [false, true] {
            let model = if weighted {
                LinearRegression::fit_with_weights(&x, &y, &[1.; 4], Default::default())
            } else {
                LinearRegression::fit(&x, &y, Default::default())
            }
            .unwrap();
            for (actual, expected) in model.predict(&x).unwrap().iter().zip(&y) {
                assert!((actual - expected).abs() < 1e-4);
            }
            for i in [0, 2] {
                assert_eq!(*model.coefficients().get((i, 0)), 0.);
            }
        }
    }

    #[test]
    fn linear_feature_units_f32() {
        check_feature_units::<f32>(&[1., 1e-8, 1e8], 1e-4);
    }

    #[test]
    fn linear_feature_units_f64() {
        check_feature_units::<f64>(&[1., 1e-8, 1e8, 1e-18], 1e-10);
    }

    #[test]
    fn linear_feature_units_dependent_columns() {
        check_dependent_columns::<f32>();
        check_dependent_columns::<f64>();
    }

    fn check_dependent_columns<T: RealNumber>() {
        let t = |v| T::from_f64(v).unwrap();
        let x = DenseMatrix::from_2d_array(&[
            &[t(-1.), t(-1e8)],
            &[t(0.), t(0.)],
            &[t(1.), t(1e8)],
            &[t(2.), t(2e8)],
        ])
        .unwrap();
        let y = vec![t(1.), t(3.), t(5.), t(7.)];
        let original = x
            .h_stack(&DenseMatrix::ones(4, 1))
            .svd_solve_mut(DenseMatrix::new(4, 1, y.clone(), false).unwrap())
            .unwrap();
        let model = LinearRegression::fit(&x, &y, Default::default()).unwrap();
        for j in 0..2 {
            assert_eq!(model.coefficients().get((j, 0)), original.get((j, 0)));
        }
        assert_eq!(model.intercept(), original.get((2, 0)));
    }

    #[test]
    fn search_parameters() {
        let parameters = LinearRegressionSearchParameters {
            solver: vec![
                LinearRegressionSolverName::QR,
                LinearRegressionSolverName::SVD,
            ],
        };
        let mut iter = parameters.into_iter();
        assert_eq!(iter.next().unwrap().solver, LinearRegressionSolverName::QR);
        assert_eq!(iter.next().unwrap().solver, LinearRegressionSolverName::SVD);
        assert!(iter.next().is_none());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn ols_fit_predict() {
        let x = DenseMatrix::from_2d_array(&[
            &[234.289, 235.6, 159.0, 107.608, 1947., 60.323],
            &[258.054, 368.2, 161.6, 109.773, 1949., 60.171],
            &[284.599, 335.1, 165.0, 110.929, 1950., 61.187],
            &[328.975, 209.9, 309.9, 112.075, 1951., 63.221],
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
            83.0, 88.5, 88.2, 89.5, 96.2, 98.1, 99.0, 100.0, 101.2, 104.6, 108.4, 110.8,
        ];

        let lr = LinearRegression::fit(
            &x,
            &y,
            LinearRegressionParameters {
                solver: LinearRegressionSolverName::QR,
            },
        )
        .unwrap();

        let y_hat_qr = lr.predict(&x).unwrap();

        let y_hat_svd = LinearRegression::fit(&x, &y, Default::default())
            .and_then(|lr| lr.predict(&x))
            .unwrap();

        assert!(
            y.iter()
                .zip(y_hat_qr.iter())
                .all(|(&a, &b)| (a - b).abs() <= 5.0)
        );
        assert!(
            y.iter()
                .zip(y_hat_svd.iter())
                .all(|(&a, &b)| (a - b).abs() <= 5.0)
        );

        // Confirm single-output intercept getter works properly
        let intercept: f64 = *lr.intercept();
        assert!((intercept - 83.0).abs() > 0.0);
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

        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();

        let deserialized_lr: LinearRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> =
            postcard::from_bytes(&postcard::to_allocvec(&lr).unwrap()).unwrap();

        assert_eq!(lr, deserialized_lr);
    }

    #[test]
    #[cfg(feature = "serde")]
    fn multi_output_serde() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 1.0], &[3.0, 4.0], &[4.0, 3.0]])
            .unwrap();
        let y = DenseMatrix::from_2d_array(&[&[4.0, 1.5], &[5.0, 3.0], &[10.0, 0.5], &[11.0, 2.0]])
            .unwrap();

        let lr = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
            &x,
            &y,
            Default::default(),
        )
        .unwrap();

        let deserialized_lr: LinearRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> =
            postcard::from_bytes(&postcard::to_allocvec(&lr).unwrap()).unwrap();

        assert_eq!(lr, deserialized_lr);
        assert_eq!(
            lr.intercept_matrix().shape(),
            deserialized_lr.intercept_matrix().shape()
        );
    }

    #[test]
    fn multi_output_ols_fit_predict() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 1.0], &[3.0, 4.0], &[4.0, 3.0]])
            .unwrap();

        let y = DenseMatrix::from_2d_array(&[&[4.0, 1.5], &[5.0, 3.0], &[10.0, 0.5], &[11.0, 2.0]])
            .unwrap();

        // Test SVD solver path
        let model_svd = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
            &x,
            &y,
            LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::SVD),
        )
        .unwrap();
        let pred_svd = model_svd.predict_matrix(&x).unwrap();

        // Test QR solver path
        let model_qr = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
            &x,
            &y,
            LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR),
        )
        .unwrap();
        let pred_qr = model_qr.predict_matrix(&x).unwrap();

        assert_eq!(pred_svd.shape(), (4, 2));
        assert_eq!(pred_qr.shape(), (4, 2));
        assert_eq!(model_svd.coefficients().shape(), (2, 2));

        // Both solvers should agree on well-conditioned data
        assert!(
            pred_svd
                .iterator(0)
                .zip(pred_qr.iterator(0))
                .all(|(&a, &b)| (a - b).abs() <= 1e-8)
        );
    }

    #[test]
    fn multi_output_numerical_correctness() {
        // Target model: Y_1 = 2*X_1 + 1*X_2 + 3, Y_2 = 1*X_1 + 3*X_2 + 2
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[2.0, 2.0],
            &[3.0, 1.0],
            &[1.0, 4.0],
        ])
        .unwrap();

        let y = DenseMatrix::from_2d_array(&[
            &[5.0, 3.0],
            &[4.0, 5.0],
            &[9.0, 10.0],
            &[10.0, 8.0],
            &[9.0, 15.0],
        ])
        .unwrap();

        let model = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
            &x,
            &y,
            Default::default(),
        )
        .unwrap();

        let coefs = model.coefficients();
        let intercept = model.intercept_matrix();

        // Check slope matrix (2 x 2)
        assert!((coefs.get((0, 0)) - 2.0).abs() < 1e-5);
        assert!((coefs.get((1, 0)) - 1.0).abs() < 1e-5);
        assert!((coefs.get((0, 1)) - 1.0).abs() < 1e-5);
        assert!((coefs.get((1, 1)) - 3.0).abs() < 1e-5);

        // Check intercept vector (1 x 2)
        assert!((intercept.get((0, 0)) - 3.0).abs() < 1e-5);
        assert!((intercept.get((0, 1)) - 2.0).abs() < 1e-5);

        // Predictions should reproduce the exact linear targets
        let y_hat = model.predict_matrix(&x).unwrap();
        for i in 0..y.shape().0 {
            for j in 0..y.shape().1 {
                assert!((*y_hat.get((i, j)) - *y.get((i, j))).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn fit_matrix_dimension_mismatch() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 1.0]]).unwrap();
        let y = DenseMatrix::from_2d_array(&[&[4.0, 1.5]]).unwrap();

        let result = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
            &x,
            &y,
            Default::default(),
        );

        assert!(result.is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_underdetermined_system_svd_returns_error() {
        // Issue #435: n_features + 1 > n_samples must yield Err(Failed), not a panic.
        // The intercept column makes the augmented system 3x4 while only 3 rows exist.
        let x =
            DenseMatrix::from_2d_array(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 10.0]])
                .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 3.0];

        let result = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &x,
            &y,
            Default::default(),
        );

        assert!(result.is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_underdetermined_system_qr_returns_error() {
        // Issue #435: the QR solver must also report an error instead of
        // panicking with "Matrix is rank deficient."
        let x =
            DenseMatrix::from_2d_array(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 10.0]])
                .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 3.0];

        let result = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &x,
            &y,
            LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR),
        );

        assert!(result.is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_boundary_sample_count_fits_both_solvers() {
        // n_samples == n_features + 1 gives a full-rank square augmented system;
        // both solvers must still fit and recover y = x1 + 2*x2 + 1.
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 1.0], &[3.0, 3.0]]).unwrap();
        let y: Vec<f64> = vec![6.0, 5.0, 10.0];

        let model_svd = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &x,
            &y,
            Default::default(),
        )
        .unwrap();
        let model_qr = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &x,
            &y,
            LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR),
        )
        .unwrap();

        for model in [&model_svd, &model_qr] {
            assert!((*model.coefficients().get((0, 0)) - 1.0).abs() < 1e-8);
            assert!((*model.coefficients().get((1, 0)) - 2.0).abs() < 1e-8);
            assert!((*model.intercept() - 1.0).abs() < 1e-8);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_fit_should_not_panic() {
        let model: LinearRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> = LinearRegression::new();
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
    fn predict_matrix_without_fit_should_not_panic() {
        let model: LinearRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> = LinearRegression::new();
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let yhat = model.predict_matrix(&x);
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
        let x = test_data::x();
        let y = test_data::Y.to_vec();
        // sklearn.linear_model.LinearRegression().fit(X, y, sample_weight=w)
        let expected = [1.5654095057, -1.9555874543, 0.4374812399];
        for solver in [
            LinearRegressionSolverName::QR,
            LinearRegressionSolverName::SVD,
        ] {
            let parameters = LinearRegressionParameters::default().with_solver(solver);
            let lr =
                LinearRegression::fit_with_weights(&x, &y, &test_data::WEIGHTS, parameters.clone())
                    .unwrap();
            test_data::assert_close(lr.coefficients().iterator(0).copied(), &expected, 1e-9);
            assert!((lr.intercept() - 2.8640025398).abs() < 1e-9);

            // a second target 3 - 2 y has coefficients -2 times the first ones
            let y_mat =
                DenseMatrix::from_iterator(y.iter().flat_map(|&v| [v, 3.0 - 2.0 * v]), 8, 2, 0);
            let model =
                LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix_with_weights(
                    &x,
                    &y_mat,
                    &test_data::WEIGHTS,
                    parameters,
                )
                .unwrap();
            let second: Vec<f64> = expected.iter().map(|c| -2.0 * c).collect();
            test_data::assert_close(
                (0..3).map(|j| *model.coefficients().get((j, 1))),
                &second,
                1e-9,
            );
            assert!(
                (model.intercept_matrix().get((0, 1)) - (3.0 - 2.0 * 2.8640025398)).abs() < 1e-9
            );
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_weights_rank_deficient_svd() {
        // column 0 is repeated, so X has rank 3 with 4 columns. SVD gives the minimum norm solution,
        // which splits the coefficient of column 0 into two equal halves. The other coefficients and the
        // intercept are the same as without the repeated column. scikit-learn 1.9.1 gives the same values.
        let x = DenseMatrix::from_iterator(
            test_data::X.iter().flat_map(|r| [r[0], r[0], r[1], r[2]]),
            8,
            4,
            0,
        );
        let parameters =
            LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::SVD);
        let lr = LinearRegression::fit_with_weights(
            &x,
            &test_data::Y.to_vec(),
            &test_data::WEIGHTS,
            parameters,
        )
        .unwrap();
        let half = 1.5654095057 / 2.0;
        test_data::assert_close(
            lr.coefficients().iterator(0).copied(),
            &[half, half, -1.9555874543, 0.4374812399],
            1e-9,
        );
        assert!((lr.intercept() - 2.8640025398).abs() < 1e-9);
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
            let weighted = LinearRegression::fit_with_weights(
                &x,
                &test_data::Y.to_vec(),
                &weights,
                Default::default(),
            )
            .unwrap();
            let lr = LinearRegression::fit(&x_rep, &y_rep, Default::default()).unwrap();
            let expected: Vec<f64> = lr.coefficients().iterator(0).copied().collect();
            test_data::assert_close(
                weighted.coefficients().iterator(0).copied(),
                &expected,
                1e-10,
            );
            assert!((weighted.intercept() - lr.intercept()).abs() < 1e-10);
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
        let lr =
            LinearRegression::fit_with_weights(&x, &y, &test_data::WEIGHTS, Default::default())
                .unwrap();
        let reference = LinearRegression::fit_with_weights(
            &test_data::x(),
            &y_ref,
            &test_data::WEIGHTS,
            Default::default(),
        )
        .unwrap();
        let expected: Vec<f64> = reference.coefficients().iterator(0).copied().collect();
        test_data::assert_close(
            lr.coefficients().iterator(0).map(|&v| v as f64),
            &expected,
            1e-4,
        );
        let y_hat = lr.predict(&x).unwrap();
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

    /// Asserts that `actual` and `expected` agree to a relative tolerance `rtol`.
    fn assert_rel_eq(actual: f64, expected: f64, rtol: f64, what: &str) {
        let rel_err = ((actual - expected) / expected).abs();
        assert!(
            rel_err <= rtol,
            "{what}: got {actual}, expected {expected} (relative error {rel_err:e} > {rtol:e})"
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_matches_nist_longley_certified_values() {
        // NIST StRD "Longley" linear least squares data set and its certified values:
        // https://www.itl.nist.gov/div898/strd/lls/data/Longley.shtml
        let x = DenseMatrix::from_2d_array(&[
            &[83.0, 234289., 2356., 1590., 107608., 1947.],
            &[88.5, 259426., 2325., 1456., 108632., 1948.],
            &[88.2, 258054., 3682., 1616., 109773., 1949.],
            &[89.5, 284599., 3351., 1650., 110929., 1950.],
            &[96.2, 328975., 2099., 3099., 112075., 1951.],
            &[98.1, 346999., 1932., 3594., 113270., 1952.],
            &[99.0, 365385., 1870., 3547., 115094., 1953.],
            &[100.0, 363112., 3578., 3350., 116219., 1954.],
            &[101.2, 397469., 2904., 3048., 117388., 1955.],
            &[104.6, 419180., 2822., 2857., 118734., 1956.],
            &[108.4, 442769., 2936., 2798., 120445., 1957.],
            &[110.8, 444546., 4681., 2637., 121950., 1958.],
            &[112.6, 482704., 3813., 2552., 123366., 1959.],
            &[114.2, 502601., 3931., 2514., 125368., 1960.],
            &[115.7, 518173., 4806., 2572., 127852., 1961.],
            &[116.9, 554894., 4007., 2827., 130081., 1962.],
        ])
        .unwrap();
        let y: Vec<f64> = vec![
            60323., 61122., 60171., 61187., 63221., 63639., 64989., 63761., 66019., 67857., 68169.,
            66513., 68655., 69564., 69331., 70551.,
        ];

        // Certified standard deviations of the estimates B1..B6 and B0 (the intercept).
        let certified_se = [
            84.9149257747669,
            0.334910077722432E-01,
            0.488399681651699,
            0.214274163161675,
            0.226073200069370,
            455.478499142212,
        ];
        let certified_intercept_se = 890420.383607373;
        let certified_coefficients = [
            15.0618722713733,
            -0.358191792925910E-01,
            -2.02022980381683,
            -1.03322686717359,
            -0.511041056535807E-01,
            1829.15146461355,
        ];
        let certified_intercept = -3482258.63459582;

        for solver in [
            LinearRegressionSolverName::QR,
            LinearRegressionSolverName::SVD,
        ] {
            let lr = LinearRegression::fit(
                &x,
                &y,
                LinearRegressionParameters::default().with_solver(solver.clone()),
            )
            .unwrap();
            let summary = lr.summary(&x, &y).unwrap();
            let rtol = 1e-6;

            assert_eq!(summary.degrees_of_freedom(), 9);
            let certified = certified_coefficients.iter().zip(certified_se.iter());
            let computed = summary
                .standard_errors()
                .iter()
                .zip(summary.t_statistics().iter());
            for (j, ((&beta, &se), (&computed_se, &computed_t))) in
                certified.zip(computed).enumerate()
            {
                assert_rel_eq(computed_se, se, rtol, &format!("{solver:?} se(B{})", j + 1));
                assert_rel_eq(
                    computed_t,
                    beta / se,
                    rtol,
                    &format!("{solver:?} t(B{})", j + 1),
                );
            }
            // The adjusted R^2 comes from the certified R^2 with n = 16 and p = 6
            let r2 = 0.995479004577296;
            for (computed, certified, name) in [
                (
                    summary.intercept_standard_error(),
                    certified_intercept_se,
                    "se(B0)",
                ),
                (
                    summary.intercept_t_statistic(),
                    certified_intercept / certified_intercept_se,
                    "t(B0)",
                ),
                (summary.residual_standard_error(), 304.854073561965, "sigma"),
                (summary.r2(), r2, "R^2"),
                (
                    summary.adjusted_r2(),
                    1.0 - (1.0 - r2) * 15.0 / 9.0,
                    "adjusted R^2",
                ),
                (summary.f_statistic(), 330.285339234588, "F-statistic"),
            ] {
                assert_rel_eq(computed, certified, rtol, &format!("{solver:?} {name}"));
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_without_fit_returns_error() {
        let model: LinearRegression<f64, f64, DenseMatrix<f64>, Vec<f64>> = LinearRegression::new();
        let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0]]).unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 3.0];

        let result = model.summary(&x, &y);

        assert_eq!(
            result.err(),
            Some(Failed::predict(
                "'fit' should be called before calling 'summary'"
            ))
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_without_residual_degrees_of_freedom_returns_error() {
        // n_samples == n_features + 1: the fit is exact and the error variance is undefined.
        let x = DenseMatrix::from_2d_array(&[&[1.0, 2.0], &[2.0, 1.0], &[3.0, 3.0]]).unwrap();
        let y: Vec<f64> = vec![6.0, 5.0, 10.0];
        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();

        assert!(lr.summary(&x, &y).is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_mismatched_dimensions_returns_error() {
        let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0]]).unwrap();
        let y: Vec<f64> = vec![1.1, 1.9, 3.2, 3.9];
        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();

        let short_y: Vec<f64> = vec![1.1, 1.9, 3.2];
        assert!(lr.summary(&x, &short_y).is_err());

        let wide_x =
            DenseMatrix::from_2d_array(&[&[1.0, 0.0], &[2.0, 1.0], &[3.0, 0.0], &[4.0, 1.0]])
                .unwrap();
        assert!(lr.summary(&wide_x, &y).is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_collinear_features_returns_error() {
        // The second feature is two times the first one, so X^T X is singular and the
        // standard errors are not defined. The SVD solver still returns a fit.
        let x = DenseMatrix::from_2d_array(&[
            &[1.0, 2.0],
            &[2.0, 4.0],
            &[3.0, 6.0],
            &[4.0, 8.0],
            &[5.0, 10.0],
        ])
        .unwrap();
        let y: Vec<f64> = vec![1.1, 1.9, 3.2, 3.9, 5.2];
        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();

        assert!(lr.summary(&x, &y).is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_does_not_depend_on_feature_units() {
        let x = test_data::x();
        let y = test_data::Y.to_vec();
        let reference = LinearRegression::fit(&x, &y, Default::default())
            .and_then(|lr| lr.summary(&x, &y))
            .unwrap();

        // Without column scaling, the smallest unit is below the rank cutoff.
        // The squares of the last two units underflow or overflow.
        for units in [[1.0, 1e-10, 1e8], [1e-170; 3], [1e160; 3]] {
            let scaled_x = DenseMatrix::from_iterator(
                test_data::X
                    .iter()
                    .flat_map(|row| row.iter().zip(units).map(|(v, unit)| v * unit)),
                8,
                3,
                0,
            );
            let scaled = LinearRegression::fit(&scaled_x, &y, Default::default())
                .and_then(|lr| lr.summary(&scaled_x, &y))
                .unwrap();

            for (j, unit) in units.iter().enumerate() {
                assert_rel_eq(
                    scaled.standard_errors()[j] * unit,
                    reference.standard_errors()[j],
                    1e-9,
                    "standard error",
                );
                assert_rel_eq(
                    scaled.t_statistics()[j],
                    reference.t_statistics()[j],
                    1e-9,
                    "t-statistic",
                );
            }
            assert_rel_eq(
                scaled.f_statistic(),
                reference.f_statistic(),
                1e-9,
                "F-statistic",
            );
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_f32_features_and_integer_targets() {
        // The sum of these targets overflows u8, so the sums must not use the type of `y`
        let y_u8: Vec<u8> = vec![200, 212, 219, 231, 238, 252];
        let y_f64: Vec<f64> = y_u8.iter().map(|&v| f64::from(v)).collect();
        let x_f32 =
            DenseMatrix::from_2d_array(&[&[1.0_f32], &[2.0], &[3.0], &[4.0], &[5.0], &[6.0]])
                .unwrap();
        let x_f64 =
            DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0], &[5.0], &[6.0]]).unwrap();

        let summary = LinearRegression::fit(&x_f32, &y_u8, Default::default())
            .and_then(|lr| lr.summary(&x_f32, &y_u8))
            .unwrap();
        let expected = LinearRegression::fit(&x_f64, &y_f64, Default::default())
            .and_then(|lr| lr.summary(&x_f64, &y_f64))
            .unwrap();

        let rtol = 1e-4;
        assert_rel_eq(
            f64::from(summary.standard_errors()[0]),
            expected.standard_errors()[0],
            rtol,
            "standard error",
        );
        assert_rel_eq(
            f64::from(summary.adjusted_r2()),
            expected.adjusted_r2(),
            rtol,
            "adjusted R^2",
        );
        assert_rel_eq(
            f64::from(summary.f_statistic()),
            expected.f_statistic(),
            rtol,
            "F-statistic",
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_constant_target_or_exact_fit_returns_error() {
        let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[5.0]]).unwrap();
        for (y, error) in [
            // The computed mean of these values is not exactly 0.1
            (vec![0.1; 4], FailedError::ParametersError),
            (vec![2.0, 4.0, 6.0, 10.0], FailedError::SolutionFailed),
        ] {
            let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();
            assert_eq!(lr.summary(&x, &y).unwrap_err().error(), error);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_multiple_targets_returns_error() {
        let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0]]).unwrap();
        let y = DenseMatrix::from_2d_array(&[&[1.1, 0.2], &[1.9, 0.1], &[3.2, 0.4], &[3.9, 0.3]])
            .unwrap();
        let model = LinearRegression::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit_matrix(
            &x,
            &y,
            Default::default(),
        )
        .unwrap();

        assert_eq!(
            model.summary(&x, &vec![1.1, 1.9, 3.2, 3.9]).err(),
            Some(Failed::input(
                "'summary' supports only models with one target"
            ))
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_constant_feature_or_non_finite_value_returns_error() {
        let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0], &[4.0]]).unwrap();
        let y: Vec<f64> = vec![1.1, 1.9, 3.2, 3.9];
        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();

        for constant in [0.0, 7.0] {
            let constant_x = DenseMatrix::from_iterator(core::iter::repeat_n(constant, 4), 4, 1, 0);
            assert_eq!(
                lr.summary(&constant_x, &y).unwrap_err().error(),
                FailedError::SolutionFailed
            );
        }

        for value in [f64::NAN, f64::INFINITY] {
            let bad_x = DenseMatrix::from_2d_array(&[&[1.0], &[value], &[3.0], &[4.0]]).unwrap();
            assert_eq!(
                lr.summary(&bad_x, &y).unwrap_err().error(),
                FailedError::ParametersError
            );
            let bad_y = vec![1.1, value, 3.2, 3.9];
            assert_eq!(
                lr.summary(&x, &bad_y).unwrap_err().error(),
                FailedError::ParametersError
            );
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_dependent_columns_and_many_rows_returns_error() {
        // Rounding errors grow with the number of rows, so a small data set does not test the
        // rank cutoff
        for n in [30, 3000, 30000] {
            // The columns of a full one-hot encoding sum to the intercept column
            let one_hot = DenseMatrix::from_iterator(
                (0..n).flat_map(|i| (0..3).map(move |j| if i % 3 == j { 1.0 } else { 0.0 })),
                n,
                3,
                0,
            );
            let y: Vec<f64> = (0..n)
                .map(|i| (i % 3) as f64 + ((i * 7) % 11) as f64 / 10.0)
                .collect();
            let lr = LinearRegression::fit(&one_hot, &y, Default::default()).unwrap();
            let message = lr.summary(&one_hot, &y).unwrap_err().to_string();
            assert!(message.contains("linearly dependent"), "{message}");

            // The same timestamps with two different origins
            let timestamps = DenseMatrix::from_iterator(
                (0..n).flat_map(|i| {
                    let t = 1e8 + (i % 10) as f64;
                    [t, t + 2e8]
                }),
                n,
                2,
                0,
            );
            let lr = LinearRegression::fit(&timestamps, &y, Default::default()).unwrap();
            let message = lr.summary(&timestamps, &y).unwrap_err().to_string();
            assert!(message.contains("linearly dependent"), "{message}");

            // The third column is a combination of the others, rounded to f32
            let combination = DenseMatrix::from_iterator(
                (0..n).flat_map(|i| {
                    let a = ((i * 37) % 101) as f32 / 7.0;
                    let b = ((i * 53) % 97) as f32 / 9.0;
                    [a, b, 0.3 + 0.7 * a + 1.7 * b]
                }),
                n,
                3,
                0,
            );
            let lr = LinearRegression::fit(&combination, &y, Default::default()).unwrap();
            let message = lr.summary(&combination, &y).unwrap_err().to_string();
            assert!(message.contains("linearly dependent"), "{message}");

            // Two features that are almost equal, but independent in f64
            let almost_equal = DenseMatrix::from_iterator(
                (0..n).flat_map(|i| {
                    let a = ((i * 37) % 101) as f64;
                    [a, a + 1e-6 * ((i * 53) % 97) as f64]
                }),
                n,
                2,
                0,
            );
            let lr = LinearRegression::fit(&almost_equal, &y, Default::default()).unwrap();
            assert!(lr.summary(&almost_equal, &y).is_ok());
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_large_offset() {
        // Timestamps in seconds, with a range of 100 seconds
        let t: Vec<f64> = (0..20).map(|i| 100.0 * f64::from(i) / 19.0).collect();
        let y: Vec<f64> = (0..20)
            .map(|i| 5.0 + 300.0 * f64::from(i) / 19.0 + if i % 2 == 0 { 10.0 } else { -10.0 })
            .collect();
        let fit_summary = |offset: f64| {
            let x = DenseMatrix::from_iterator(t.iter().map(|v| v + offset), 20, 1, 0);
            let parameters =
                LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR);
            LinearRegression::fit(&x, &y, parameters)
                .and_then(|lr| lr.summary(&x, &y))
                .unwrap()
        };

        let expected = fit_summary(0.0);
        let actual = fit_summary(1.7e9);

        // An offset of the feature changes only the intercept
        let rtol = 1e-5;
        assert_rel_eq(
            actual.standard_errors()[0],
            expected.standard_errors()[0],
            rtol,
            "standard error",
        );
        assert_rel_eq(
            actual.t_statistics()[0],
            expected.t_statistics()[0],
            rtol,
            "t-statistic",
        );
        assert_rel_eq(
            actual.f_statistic(),
            expected.f_statistic(),
            rtol,
            "F-statistic",
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_other_solution_returns_error() {
        let x = test_data::x();
        let y = test_data::Y.to_vec();
        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();
        let sigma = lr.summary(&x, &y).unwrap().residual_standard_error();

        // A shift of y changes the fitted values by an error of length shift * sqrt(n)
        let shifted_summary = |error: f64| {
            let shift = error / 8f64.sqrt();
            let shifted_y: Vec<f64> = y.iter().map(|v| v + shift).collect();
            lr.summary(&x, &shifted_y)
        };
        assert!(shifted_summary(0.09 * sigma).is_ok());
        assert_eq!(
            shifted_summary(0.11 * sigma).unwrap_err().error(),
            FailedError::SolutionFailed
        );

        let weighted =
            LinearRegression::fit_with_weights(&x, &y, &test_data::WEIGHTS, Default::default())
                .unwrap();
        assert_eq!(
            weighted.summary(&x, &y).unwrap_err().error(),
            FailedError::SolutionFailed
        );

        // A large offset or a large effect of one feature must not hide a wrong slope. In f32, the
        // sum of squares of the noise is very small compared to the sum of squares of y.
        let x = DenseMatrix::from_iterator(
            (0..100).flat_map(|i| [(i % 10) as f32, (i / 10) as f32]),
            100,
            2,
            0,
        );
        let target = |offset: f32, b_0: f32, b_1: f32| -> Vec<f32> {
            (0..100)
                .map(|i| {
                    let noise = ((i * 7919 % 101) as f32 - 50.0) / 50.0;
                    offset + b_0 * (i % 10) as f32 + b_1 * (i / 10) as f32 + noise
                })
                .collect()
        };
        for (offset, b_0) in [(1e5, 1.0), (0.0, 1e5)] {
            let parameters =
                LinearRegressionParameters::default().with_solver(LinearRegressionSolverName::QR);
            let lr = LinearRegression::fit(&x, &target(offset, b_0, 0.0), parameters).unwrap();
            assert_eq!(
                lr.summary(&x, &target(offset, b_0, 2.0))
                    .unwrap_err()
                    .error(),
                FailedError::SolutionFailed
            );
        }

        // The tolerance for f32 must not become too large for a good fit with many rows
        let n = 10_000;
        let x = DenseMatrix::from_iterator((0..n).map(|i| (i % 100) as f32), n, 1, 0);
        let y: Vec<f32> = (0..n)
            .map(|i| 100.0 + (i % 100) as f32 + ((i * 7919 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let lr = LinearRegression::fit(&x, &y, Default::default()).unwrap();
        assert!(lr.summary(&x, &y).is_ok());
        let shifted_y: Vec<f32> = y.iter().map(|v| v + 0.01).collect();
        assert_eq!(
            lr.summary(&x, &shifted_y).unwrap_err().error(),
            FailedError::SolutionFailed
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_f_statistic_with_weak_signal() {
        // TSS = 6 + 2 * d^2 and RSS = 6 have the same f64 value, so TSS - RSS gives 0
        let d = 1e-9;
        let x = DenseMatrix::from_2d_array(&[&[-1.0], &[0.0], &[1.0]]).unwrap();
        let y: Vec<f64> = vec![1.0 - d, -2.0, 1.0 + d];
        for solver in [
            LinearRegressionSolverName::QR,
            LinearRegressionSolverName::SVD,
        ] {
            let parameters = LinearRegressionParameters::default().with_solver(solver);
            let summary = LinearRegression::fit(&x, &y, parameters)
                .and_then(|lr| lr.summary(&x, &y))
                .unwrap();
            // With one feature, F is the square of the t-statistic of the coefficient
            let t = summary.t_statistics()[0];
            assert_rel_eq(summary.f_statistic(), t * t, 1e-12, "F and t^2");
            assert_rel_eq(summary.f_statistic(), d * d / 3.0, 1e-6, "F-statistic");
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn summary_with_large_target_offset() {
        // x and y are orthogonal, so R^2 and F are 0. An error of the mean of y increases them.
        let n = 65536;
        let x_values = (0..n).map(|i| if (i / 2) % 2 == 0 { -1.0 } else { 1.0 });
        let x: DenseMatrix<f64> = DenseMatrix::from_iterator(x_values, n, 1, 0);
        let amplitude = 0.0085889022295891;
        let y: Vec<f64> = (0..n)
            .map(|i| 123456789.3 + if i % 2 == 0 { amplitude } else { -amplitude })
            .collect();
        let summary = LinearRegression::fit(&x, &y, Default::default())
            .and_then(|lr| lr.summary(&x, &y))
            .unwrap();

        assert!(summary.r2().abs() < 1e-6);
        assert!(summary.f_statistic() < 1e-2);
    }
}
