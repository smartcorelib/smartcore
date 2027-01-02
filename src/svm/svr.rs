//! # Epsilon-Support Vector Regression.
//!
//! Support Vector Regression (SVR) is a popular algorithm used for regression that uses the same principle as SVM.
//!
//! Just like [SVC](../svc/index.html) SVR finds optimal decision boundary, \\(f(x)\\) that separates all training instances with the largest margin.
//! Unlike SVC, in \\(\epsilon\\)-SVR regression the goal is to find a function \\(f(x)\\) that has at most \\(\epsilon\\) deviation from the
//! known targets \\(y_i\\) for all the training data. To find this function, we need to find solution to this optimization problem:
//!
//! \\[\underset{w, \zeta}{minimize} \space \space \frac{1}{2} \lVert \vec{w} \rVert^2 + C\sum_{i=1}^m \zeta_i \\]
//!
//! subject to:
//!
//! \\[\lvert y_i - \langle\vec{w}, \vec{x}_i \rangle - b \rvert \leq \epsilon + \zeta_i \\]
//! \\[\lvert \langle\vec{w}, \vec{x}_i \rangle + b - y_i \rvert \leq \epsilon + \zeta_i \\]
//! \\[\zeta_i \geq 0 for \space any \space i = 1, ... , m\\]
//!
//! Where \\( m \\) is a number of training samples, \\( y_i \\) is a target value and \\(\langle\vec{w}, \vec{x}_i \rangle + b\\) is a decision boundary.
//!
//! The parameter `C` > 0 determines the trade-off between the flatness of \\(f(x)\\) and the amount up to which deviations larger than \\(\epsilon\\) are tolerated
//!
//! Example:
//!
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::linear_regression::*;
//! use smartcore::svm::Kernels;
//! use smartcore::svm::svr::{SVR, SVRParameters};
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
//! let knl = Kernels::linear();
//! let params = &SVRParameters::default().with_eps(2.0).with_c(10.0).with_kernel(knl);
//! let svr = SVR::fit(&x, &y, params).unwrap();
//!
//! let y_hat = svr.predict(&x).unwrap();
//! ```
//!
//! ## References:
//!
//! * ["Support Vector Machines", Kowalczyk A., 2017](https://www.svm-tutorial.com/2017/10/support-vector-machines-succinctly-released/)
//! * ["A Fast Algorithm for Training Support Vector Machines", Platt J.C., 1998](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-98-14.pdf)
//! * ["Working Set Selection Using Second Order Information for Training Support Vector Machines", Rong-En Fan et al., 2005](https://www.jmlr.org/papers/volume6/fan05a/fan05a.pdf)
//! * ["A tutorial on support vector regression", Smola A.J., Scholkopf B., 2003](https://alex.smola.org/papers/2004/SmoSch04.pdf)
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

use core::cell::{Ref, RefCell};
use core::fmt::Debug;
use core::marker::PhantomData;

use num::Bounded;
use num_traits::float::Float;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{PredictorBorrow, SupervisedEstimatorBorrow};
use crate::error::{Failed, FailedError};
use crate::linalg::basic::arrays::{Array1, Array2};
use crate::numbers::basenum::Number;
use crate::numbers::floatnum::FloatNumber;

use crate::svm::svc::step_budget;
use crate::svm::{Kernel, Kernels, check_features};

/// SVR Parameters
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
#[must_use]
pub struct SVRParameters<T: Number + FloatNumber + PartialOrd> {
    /// Epsilon in the epsilon-SVR model.
    pub eps: T,
    /// Regularization parameter.
    pub c: T,
    /// Tolerance for stopping criterion.
    pub tol: T,
    /// The kernel function.
    pub kernel: Option<Kernels>,
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
/// Epsilon-Support Vector Regression
///
/// A fitted model borrows nothing, so it can be kept as `SVR<'static, ..>`.
pub struct SVR<'a, T: Number + FloatNumber + PartialOrd, X: Array2<T>, Y: Array1<T>> {
    instances: Option<Vec<Vec<f64>>>,
    parameters: Option<SVRParameters<T>>,
    w: Option<Vec<T>>,
    b: T,
    phantom: PhantomData<(&'a T, X, Y)>,
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
struct SupportVector<T> {
    index: usize,
    x: Vec<f64>,
    alpha: [T; 2],
    grad: [T; 2],
    k: f64,
}

/// Sequential Minimal Optimization algorithm
struct Optimizer<'a, T: Number + FloatNumber + PartialOrd> {
    tol: T,
    c: T,
    kernel: &'a Kernels,
    svmin: usize,
    svmax: usize,
    gmin: T,
    gmax: T,
    gminindex: usize,
    gmaxindex: usize,
    tau: T,
    sv: Vec<SupportVector<T>>,
    /// avoid infinite loop if SMO does not converge
    max_iterations: usize,
}

struct Cache<T: Clone> {
    data: Vec<RefCell<Option<Vec<T>>>>,
}

impl<T: Number + FloatNumber + PartialOrd> SVRParameters<T> {
    /// Epsilon in the epsilon-SVR model.
    pub fn with_eps(mut self, eps: T) -> Self {
        self.eps = eps;
        self
    }
    /// Regularization parameter.
    pub fn with_c(mut self, c: T) -> Self {
        self.c = c;
        self
    }
    /// Tolerance for stopping criterion.
    pub fn with_tol(mut self, tol: T) -> Self {
        self.tol = tol;
        self
    }
    /// The kernel function.
    pub fn with_kernel(mut self, kernel: Kernels) -> Self {
        self.kernel = Some(kernel);
        self
    }
}

impl<T: Number + FloatNumber + PartialOrd> Default for SVRParameters<T> {
    fn default() -> Self {
        SVRParameters {
            eps: T::from_f64(0.1).unwrap(),
            c: T::one(),
            tol: T::from_f64(1e-3).unwrap(),
            kernel: Option::None,
        }
    }
}

impl<'a, T: Number + FloatNumber + PartialOrd, X: Array2<T>, Y: Array1<T>>
    SupervisedEstimatorBorrow<'a, X, Y, SVRParameters<T>> for SVR<'a, T, X, Y>
{
    fn new() -> Self {
        Self {
            instances: Option::None,
            parameters: Option::None,
            w: Option::None,
            b: T::zero(),
            phantom: PhantomData,
        }
    }
    fn fit(x: &'a X, y: &'a Y, parameters: &'a SVRParameters<T>) -> Result<Self, Failed> {
        SVR::fit(x, y, parameters)
    }
}

impl<'a, T: Number + FloatNumber + PartialOrd, X: Array2<T>, Y: Array1<T>> PredictorBorrow<'a, X, T>
    for SVR<'a, T, X, Y>
{
    fn predict(&self, x: &'a X) -> Result<Vec<T>, Failed> {
        self.predict(x)
    }
}

impl<'a, T: Number + FloatNumber + PartialOrd, X: Array2<T>, Y: Array1<T>> SVR<'a, T, X, Y> {
    /// Fits SVR to your data.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target values
    /// * `kernel` - the kernel function
    /// * `parameters` - optional parameters, use `Default::default()` to set parameters to default values.
    pub fn fit(x: &X, y: &Y, parameters: &SVRParameters<T>) -> Result<SVR<'a, T, X, Y>, Failed> {
        let (n, _) = x.shape();

        if n != y.shape() {
            return Err(Failed::fit(
                "Number of rows of X doesn\'t match number of rows of Y",
            ));
        }

        let kernel = parameters.kernel.as_ref().ok_or_else(|| {
            Failed::because(
                FailedError::ParametersError,
                "kernel should be defined at this point, please use `with_kernel()`",
            )
        })?;

        let optimizer = Optimizer::new(x, y, parameters, kernel)?;

        let (support_vectors, weight, b) = optimizer.smo()?;

        Ok(SVR {
            instances: Some(support_vectors),
            parameters: Some(parameters.clone()),
            w: Some(weight),
            b,
            phantom: PhantomData,
        })
    }

    /// Predict target values from `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict(&self, x: &'a X) -> Result<Vec<T>, Failed> {
        let (Some(instances), Some(w)) = (&self.instances, &self.w) else {
            return Err(Failed::predict(
                "'fit' should be called before calling 'predict'",
            ));
        };
        let kernel = self
            .parameters
            .as_ref()
            .and_then(|parameters| parameters.kernel.as_ref())
            .ok_or_else(|| {
                Failed::predict("the model was saved without its kernel, fit it again")
            })?;
        check_features(x.shape(), instances)?;

        let (n, _) = x.shape();
        let mut y_hat = Vec::with_capacity(n);
        for i in 0..n {
            let row = x
                .get_row(i)
                .iterator(0)
                .map(|e| e.to_f64().unwrap())
                .collect();
            let mut f = self.b;
            for (instance, &w) in instances.iter().zip(w) {
                f += w * T::from(kernel.apply(&row, instance)?).unwrap();
            }
            y_hat.push(f);
        }

        Ok(y_hat)
    }
}

impl<T: Number + FloatNumber + PartialOrd, X: Array2<T>, Y: Array1<T>> PartialEq
    for SVR<'_, T, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        if (self.b - other.b).abs() > T::epsilon() * T::two()
            || self.w.as_ref().unwrap().len() != other.w.as_ref().unwrap().len()
            || self.instances.as_ref().unwrap().len() != other.instances.as_ref().unwrap().len()
        {
            false
        } else {
            for i in 0..self.w.as_ref().unwrap().len() {
                if (self.w.as_ref().unwrap()[i] - other.w.as_ref().unwrap()[i]).abs() > T::epsilon()
                {
                    return false;
                }
            }
            for i in 0..self.instances.as_ref().unwrap().len() {
                if !self.instances.as_ref().unwrap()[i]
                    .approximate_eq(&other.instances.as_ref().unwrap()[i], f64::epsilon())
                {
                    return false;
                }
            }
            true
        }
    }
}

impl<T: Number + FloatNumber + PartialOrd> SupportVector<T> {
    fn new(i: usize, x: Vec<f64>, y: T, eps: T, k: f64) -> SupportVector<T> {
        SupportVector {
            index: i,
            x,
            grad: [eps + y, eps - y],
            k,
            alpha: [T::zero(), T::zero()],
        }
    }
}

impl<'a, T: Number + FloatNumber + PartialOrd> Optimizer<'a, T> {
    fn new<X: Array2<T>, Y: Array1<T>>(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVRParameters<T>,
        kernel: &'a Kernels,
    ) -> Result<Optimizer<'a, T>, Failed> {
        let (n, m) = x.shape();

        let mut support_vectors: Vec<SupportVector<T>> = Vec::with_capacity(n);

        // initialize support vectors with kernel value k = K(x_i, x_i)
        for i in 0..n {
            let x_i = Vec::from_iterator(x.get_row(i).iterator(0).map(|e| e.to_f64().unwrap()), m);
            let k = kernel.apply(&x_i, &x_i)?;
            support_vectors.push(SupportVector::<T>::new(
                i,
                x_i,
                T::from(*y.get(i)).unwrap(),
                parameters.eps,
                k,
            ));
        }

        Ok(Optimizer {
            tol: parameters.tol,
            c: parameters.c,
            kernel,
            svmin: 0,
            svmax: 0,
            gmin: <T as Bounded>::max_value(),
            gmax: <T as Bounded>::min_value(),
            gminindex: 0,
            gmaxindex: 0,
            tau: T::from_f64(1e-12).unwrap(),
            sv: support_vectors,
            max_iterations: step_budget(n),
        })
    }

    fn find_min_max_gradient(&mut self) {
        self.gmin = <T as Bounded>::max_value();
        self.gmax = <T as Bounded>::min_value();

        for i in 0..self.sv.len() {
            let v = &self.sv[i];
            let g = -v.grad[0];
            let a = v.alpha[0];
            if g < self.gmin && a > T::zero() {
                self.gmin = g;
                self.gminindex = 0;
                self.svmin = i;
            }
            if g > self.gmax && a < self.c {
                self.gmax = g;
                self.gmaxindex = 0;
                self.svmax = i;
            }

            let g = v.grad[1];
            let a = v.alpha[1];
            if g < self.gmin && a < self.c {
                self.gmin = g;
                self.gminindex = 1;
                self.svmin = i;
            }
            if g > self.gmax && a > T::zero() {
                self.gmax = g;
                self.gmaxindex = 1;
                self.svmax = i;
            }
        }
    }

    /// Solves the quadratic programming (QP) problem that arises during the training of support-vector machines (SVM) algorithm.
    /// Returns:
    /// * support vectors (computed with f64)
    /// * hyperplane parameters: w and b (computed with T)
    fn smo(mut self) -> Result<(Vec<Vec<f64>>, Vec<T>, T), Failed> {
        let cache: Cache<f64> = Cache::new(self.sv.len());
        let mut n_iteration = 0usize;
        self.find_min_max_gradient();

        while self.gmax - self.gmin > self.tol {
            if n_iteration >= self.max_iterations {
                break;
            }
            let v1 = self.svmax;
            let i = self.gmaxindex;
            let old_alpha_i = self.sv[v1].alpha[i];

            let k1 = cache.get(self.sv[v1].index, || {
                self.sv
                    .iter()
                    .map(|vi| self.kernel.apply(&self.sv[v1].x, &vi.x))
                    .collect()
            })?;

            let mut v2 = self.svmin;
            let mut j = self.gminindex;
            let mut old_alpha_j = self.sv[v2].alpha[j];

            let mut best = T::zero();
            let gi = if i == 0 {
                -self.sv[v1].grad[0]
            } else {
                self.sv[v1].grad[1]
            };
            for jj in 0..self.sv.len() {
                let v = &self.sv[jj];
                let mut curv = self.sv[v1].k + v.k - 2f64 * k1[v.index];
                if curv <= 0f64 {
                    curv = self.tau.to_f64().unwrap();
                }

                let mut gj = -v.grad[0];
                if v.alpha[0] > T::zero() && gj < gi {
                    let gain = -((gi - gj) * (gi - gj)) / T::from(curv).unwrap();
                    if gain < best {
                        best = gain;
                        v2 = jj;
                        j = 0;
                        old_alpha_j = self.sv[v2].alpha[0];
                    }
                }

                gj = v.grad[1];
                if v.alpha[1] < self.c && gj < gi {
                    let gain = -((gi - gj) * (gi - gj)) / T::from(curv).unwrap();
                    if gain < best {
                        best = gain;
                        v2 = jj;
                        j = 1;
                        old_alpha_j = self.sv[v2].alpha[1];
                    }
                }
            }

            let k2 = cache.get(self.sv[v2].index, || {
                self.sv
                    .iter()
                    .map(|vi| self.kernel.apply(&self.sv[v2].x, &vi.x))
                    .collect()
            })?;

            let mut curv = self.sv[v1].k + self.sv[v2].k - 2f64 * k1[self.sv[v2].index];
            if curv <= 0f64 {
                curv = self.tau.to_f64().unwrap();
            }

            if i != j {
                let delta = (-self.sv[v1].grad[i] - self.sv[v2].grad[j]) / T::from(curv).unwrap();
                let diff = self.sv[v1].alpha[i] - self.sv[v2].alpha[j];
                self.sv[v1].alpha[i] += delta;
                self.sv[v2].alpha[j] += delta;

                if diff > T::zero() {
                    if self.sv[v2].alpha[j] < T::zero() {
                        self.sv[v2].alpha[j] = T::zero();
                        self.sv[v1].alpha[i] = diff;
                    }
                } else if self.sv[v1].alpha[i] < T::zero() {
                    self.sv[v1].alpha[i] = T::zero();
                    self.sv[v2].alpha[j] = -diff;
                }

                if diff > T::zero() {
                    if self.sv[v1].alpha[i] > self.c {
                        self.sv[v1].alpha[i] = self.c;
                        self.sv[v2].alpha[j] = self.c - diff;
                    }
                } else if self.sv[v2].alpha[j] > self.c {
                    self.sv[v2].alpha[j] = self.c;
                    self.sv[v1].alpha[i] = self.c + diff;
                }
            } else {
                let delta = (self.sv[v1].grad[i] - self.sv[v2].grad[j]) / T::from(curv).unwrap();
                let sum = self.sv[v1].alpha[i] + self.sv[v2].alpha[j];
                self.sv[v1].alpha[i] -= delta;
                self.sv[v2].alpha[j] += delta;

                if sum > self.c {
                    if self.sv[v1].alpha[i] > self.c {
                        self.sv[v1].alpha[i] = self.c;
                        self.sv[v2].alpha[j] = sum - self.c;
                    }
                } else if self.sv[v2].alpha[j] < T::zero() {
                    self.sv[v2].alpha[j] = T::zero();
                    self.sv[v1].alpha[i] = sum;
                }

                if sum > self.c {
                    if self.sv[v2].alpha[j] > self.c {
                        self.sv[v2].alpha[j] = self.c;
                        self.sv[v1].alpha[i] = sum - self.c;
                    }
                } else if self.sv[v1].alpha[i] < T::zero() {
                    self.sv[v1].alpha[i] = T::zero();
                    self.sv[v2].alpha[j] = sum;
                }
            }

            let delta_alpha_i = self.sv[v1].alpha[i] - old_alpha_i;
            let delta_alpha_j = self.sv[v2].alpha[j] - old_alpha_j;

            let si = T::two() * T::from_usize(i).unwrap() - T::one();
            let sj = T::two() * T::from_usize(j).unwrap() - T::one();
            for v in self.sv.iter_mut() {
                v.grad[0] -= si * T::from(k1[v.index]).unwrap() * delta_alpha_i
                    + sj * T::from(k2[v.index]).unwrap() * delta_alpha_j;
                v.grad[1] += si * T::from(k1[v.index]).unwrap() * delta_alpha_i
                    + sj * T::from(k2[v.index]).unwrap() * delta_alpha_j;
            }

            self.find_min_max_gradient();
            n_iteration += 1;
        }

        let b = -(self.gmax + self.gmin) / T::two();

        let mut support_vectors: Vec<Vec<f64>> = Vec::new();
        let mut w: Vec<T> = Vec::new();

        for v in self.sv {
            if v.alpha[0] != v.alpha[1] {
                support_vectors.push(v.x);
                w.push(v.alpha[1] - v.alpha[0]);
            }
        }

        Ok((support_vectors, w, b))
    }
}

impl<T: Clone> Cache<T> {
    fn new(n: usize) -> Cache<T> {
        Cache {
            data: vec![RefCell::new(None); n],
        }
    }

    fn get<F: Fn() -> Result<Vec<T>, Failed>>(
        &self,
        i: usize,
        or: F,
    ) -> Result<Ref<'_, Vec<T>>, Failed> {
        if self.data[i].borrow().is_none() {
            self.data[i].replace(Some(or()?));
        }
        Ok(Ref::map(self.data[i].borrow(), |v| v.as_ref().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::metrics::mean_squared_error;
    use crate::svm::Kernels;
    use crate::svm::search::svr_params::SVRSearchParameters;

    #[test]
    fn search_parameters() {
        let parameters: SVRSearchParameters<f64, DenseMatrix<f64>> = SVRSearchParameters {
            eps: vec![0., 1.],
            kernel: vec![Kernels::linear()],
            ..Default::default()
        };
        let mut iter = parameters.into_iter();
        let next = iter.next().unwrap();
        assert_eq!(next.eps, 0.);
        // assert_eq!(next.kernel, LinearKernel {});
        // let next = iter.next().unwrap();
        // assert_eq!(next.eps, 1.);
        // assert_eq!(next.kernel, LinearKernel {});
        // assert!(iter.next().is_none());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svr_trains_until_optimal_with_unscaled_features() {
        // y is linear in x and c is large enough, so the optimal model is within eps of every sample
        let rows: Vec<Vec<f64>> = (0..20)
            .map(|i| vec![f64::from(i % 5), f64::from(i * 7 % 20) * 30.0])
            .collect();
        let y: Vec<f64> = rows.iter().map(|r| 3.0 * r[0] + 0.02 * r[1]).collect();
        let x = DenseMatrix::from_2d_vec(&rows).unwrap();

        let params = SVRParameters::default()
            .with_eps(0.1)
            .with_c(10.0)
            .with_kernel(Kernels::linear());
        let y_hat = SVR::fit(&x, &y, &params)
            .and_then(|svr| svr.predict(&x))
            .unwrap();

        for (predicted, expected) in y_hat.iter().zip(&y) {
            assert!((predicted - expected).abs() < 0.102);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svr_fit_predict() {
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

        let knl: Kernels = Kernels::linear();
        let y_hat = SVR::fit(
            &x,
            &y,
            &SVRParameters::default()
                .with_eps(2.0)
                .with_c(10.0)
                .with_kernel(knl),
        )
        .and_then(|lr| lr.predict(&x))
        .unwrap();

        let t = mean_squared_error(&y_hat, &y);
        println!("{t:?}");
        assert!(t < 2.5);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svr_fit_uses_each_rows_own_diagonal_kernel() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0], &[7.0, 6.0]])
            .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 6.0, 7.0];
        let p = SVRParameters::default().with_kernel(Kernels::linear());
        let y_hat = SVR::fit(&x, &y, &p).unwrap().predict(&x).unwrap();

        // Reference values from scikit-learn's SVR(kernel="linear", C=1, epsilon=0.1)
        let expected = [1.1002, 1.9008, 6.0996, 6.9002];
        assert_eq!(y_hat.len(), expected.len());
        for (got, want) in y_hat.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-3,
                "expected predictions close to {expected:?}, got {y_hat:?}"
            );
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svr_outlives_its_training_data() {
        fn fit() -> SVR<'static, f64, DenseMatrix<f64>, Vec<f64>> {
            let x = DenseMatrix::from_2d_array(&[&[1.0], &[2.0], &[3.0]]).unwrap();
            let parameters = SVRParameters::default().with_kernel(Kernels::linear());
            SVR::fit(&x, &vec![1.0, 2.0, 3.0], &parameters).unwrap()
        }

        let x = DenseMatrix::from_2d_array(&[&[2.0]]).unwrap();
        let y_hat = fit().predict(&x).unwrap();
        assert!((y_hat[0] - 2.0).abs() < 0.2);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn svr_serde() {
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

        let knl = Kernels::rbf().with_gamma(0.7);
        let params = SVRParameters::default().with_kernel(knl);

        let svr = SVR::fit(&x, &y, &params).unwrap();

        let from_json: SVR<'_, f64, DenseMatrix<f64>, _> =
            serde_json::from_str(&serde_json::to_string(&svr).unwrap()).unwrap();
        let from_postcard: SVR<'_, f64, DenseMatrix<f64>, _> =
            postcard::from_bytes(&postcard::to_allocvec(&svr).unwrap()).unwrap();

        for loaded in [from_json, from_postcard] {
            assert_eq!(svr, loaded);
            assert_eq!(svr.predict(&x).unwrap(), loaded.predict(&x).unwrap());
        }

        for part in [
            "/instances",
            "/w",
            "/parameters",
            "/parameters/kernel",
            "/parameters/kernel/RBF/gamma",
        ] {
            let mut json = serde_json::to_value(&svr).unwrap();
            json.pointer_mut(part).unwrap().take();
            let incomplete: SVR<'_, f64, DenseMatrix<f64>, Vec<f64>> =
                serde_json::from_value(json).unwrap();
            assert!(incomplete.predict(&x).is_err(), "without {part}");
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_fit_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let svr: SVR<'_, f64, DenseMatrix<f64>, Vec<f64>> = SVR::new();
        let yhat = svr.predict(&x);
        assert!(yhat.is_err());
        let msg = "'fit' should be called before calling 'predict'";
        assert_eq!(yhat.err(), Some(Failed::predict(msg)));
    }

    /// SVR's support vectors keep every feature too: with 8 rows and 16
    /// features, predicting on one full-width row used to panic (issue #575).
    #[test]
    fn svr_predicts_with_more_features_than_rows() {
        let (n, m) = (8usize, 16usize);
        let mut data = vec![0.0_f64; n * m];
        let y: Vec<f64> = (0..n).map(|i| i as f64 - 4.0).collect();
        for r in 0..n {
            data[r * m + 12] = y[r];
        }
        let x = DenseMatrix::new(n, m, data, false).unwrap();
        let parameters = SVRParameters::default()
            .with_kernel(Kernels::linear())
            .with_c(100.0)
            .with_eps(0.01);
        let model = SVR::fit(&x, &y, &parameters).unwrap();

        let q = DenseMatrix::new(1, m, vec![1.0_f64; m], false).unwrap();
        let y_hat = model.predict(&q).expect("predict on a 1 x 16 row");
        assert_eq!(y_hat.len(), 1);
        assert!(y_hat[0].is_finite());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_kernel_parameter_not_set_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0], &[7.0, 6.0]])
            .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 6.0, 7.0];
        let kernels = [
            (Kernels::rbf(), "gamma not set"),
            (Kernels::polynomial(), "degree not set"),
            (Kernels::polynomial().with_gamma(0.5), "degree not set"),
            (Kernels::polynomial().with_degree(2.0), "gamma not set"),
            (Kernels::sigmoid(), "gamma not set"),
        ];
        for (kernel, msg) in kernels {
            let parameters = SVRParameters::default().with_kernel(kernel);
            let expected = Failed::because(FailedError::ParametersError, msg);
            assert_eq!(SVR::fit(&x, &y, &parameters).err(), Some(expected));
        }
    }

    /// `y = x_0` exactly, so the fit should keep every point within `eps`
    /// (plus the stopping tolerance) of its target. The optimizer used the
    /// first values of the whole matrix for K(x_i, x_i), and predicted 4.0
    /// for every row.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svr_fit_keeps_points_in_the_epsilon_tube() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0], &[7.0, 6.0]])
            .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 6.0, 7.0];
        let parameters = SVRParameters::default()
            .with_kernel(Kernels::linear())
            .with_eps(0.1)
            .with_c(10.0);
        let y_hat = SVR::fit(&x, &y, &parameters)
            .and_then(|svr| svr.predict(&x))
            .unwrap();
        for (p, t) in y_hat.iter().zip(y.iter()) {
            assert!((p - t).abs() <= 0.1 + 1e-2, "predicted {p} for target {t}");
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_with_wrong_number_of_features_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0], &[7.0, 6.0]])
            .unwrap();
        let y: Vec<f64> = vec![1.0, 2.0, 6.0, 7.0];
        for kernel in [Kernels::linear(), Kernels::rbf().with_gamma(0.5)] {
            let parameters = SVRParameters::default().with_kernel(kernel);
            let svr = SVR::fit(&x, &y, &parameters).unwrap();
            for m in [1, 3] {
                let wrong = DenseMatrix::new(2, m, vec![1.0; 2 * m], false).unwrap();
                let expected = Some(Failed::predict(&format!(
                    "Invalid number of features: {m}, expected: 2"
                )));
                assert_eq!(svr.predict(&wrong).err(), expected);
            }
            // Without rows there is nothing to predict.
            let empty = DenseMatrix::new(0, 0, vec![], false).unwrap();
            assert_eq!(svr.predict(&empty), Ok(vec![]));
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_support_vectors_should_accept_any_number_of_features() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0]]).unwrap();
        let y: Vec<f64> = vec![3.0; 3];
        let parameters = SVRParameters::default().with_kernel(Kernels::linear());
        let svr = SVR::fit(&x, &y, &parameters).unwrap();
        assert!(svr.instances.as_ref().unwrap().is_empty());
        for m in [1, 2, 3] {
            let other = DenseMatrix::new(2, m, vec![1.0; 2 * m], false).unwrap();
            assert_eq!(svr.predict(&other), Ok(vec![3.0; 2]));
        }
    }
}
