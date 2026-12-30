#![expect(clippy::suspicious_operation_groupings)]

// TODO: Add documentation
use core::default::Default;
use core::fmt::Debug;

use crate::linalg::basic::arrays::Array1;
use crate::numbers::floatnum::FloatNumber;
use crate::numbers::realnum::RealNumber;
use crate::optimization::first_order::{FirstOrderOptimizer, OptimizerResult};
use crate::optimization::line_search::LineSearchMethod;
use crate::optimization::{DF, F};

/// Limited-memory BFGS optimization algorithm
pub struct LBFGS {
    /// Maximum number of iterations
    pub max_iter: usize,
    /// TODO: Add documentation
    pub g_rtol: f64,
    /// TODO: Add documentation
    pub g_atol: f64,
    /// TODO: Add documentation
    pub x_atol: f64,
    /// TODO: Add documentation
    pub x_rtol: f64,
    /// TODO: Add documentation
    pub f_abstol: f64,
    /// TODO: Add documentation
    pub f_reltol: f64,
    /// TODO: Add documentation
    pub successive_f_tol: usize,
    /// TODO: Add documentation
    pub m: usize,
}

impl Default for LBFGS {
    fn default() -> Self {
        LBFGS {
            max_iter: 1000,
            g_rtol: 1e-8,
            g_atol: 1e-8,
            x_atol: 0f64,
            x_rtol: 0f64,
            f_abstol: 0f64,
            f_reltol: 0f64,
            successive_f_tol: 1,
            m: 10,
        }
    }
}

impl LBFGS {
    fn two_loops<T: FloatNumber + RealNumber, X: Array1<T>>(&self, state: &mut LBFGSState<T, X>) {
        let lower = state.iteration.max(self.m) - self.m;
        let upper = state.iteration;

        state.twoloop_q.copy_from(&state.x_df);

        for index in (lower..upper).rev() {
            let i = index.rem_euclid(self.m);
            let dgi = &state.dg_history[i];
            let dxi = &state.dx_history[i];
            state.twoloop_alpha[i] = state.rho[i] * dxi.dot(&state.twoloop_q);
            state
                .twoloop_q
                .sub_mut(&dgi.mul_scalar(state.twoloop_alpha[i]));
        }

        if state.iteration > 0 {
            let i = (upper - 1).rem_euclid(self.m);
            let dxi = &state.dx_history[i];
            let dgi = &state.dg_history[i];
            let mut div = dgi.abs();
            div.pow_mut(RealNumber::two());
            let scaling = dxi.dot(dgi) / div.sum();
            state.s.copy_from(&state.twoloop_q.mul_scalar(scaling));
        } else {
            state.s.copy_from(&state.twoloop_q);
        }

        for index in lower..upper {
            let i = index.rem_euclid(self.m);
            let dgi = &state.dg_history[i];
            let dxi = &state.dx_history[i];
            let beta = state.rho[i] * dgi.dot(&state.s);
            state
                .s
                .add_mut(&dxi.mul_scalar(state.twoloop_alpha[i] - beta));
        }

        state.s.mul_scalar_mut(-T::one());
    }

    fn init_state<T: FloatNumber + RealNumber, X: Array1<T>>(&self, x: &X) -> LBFGSState<T, X> {
        LBFGSState {
            x: x.clone(),
            x_prev: x.clone(),
            x_f: T::nan(),
            x_f_prev: T::nan(),
            x_df: x.clone(),
            x_df_prev: x.clone(),
            rho: vec![T::zero(); self.m],
            dx_history: vec![x.clone(); self.m],
            dg_history: vec![x.clone(); self.m],
            dx: x.clone(),
            dg: x.clone(),

            twoloop_q: x.clone(),
            twoloop_alpha: vec![T::zero(); self.m],
            iteration: 0,
            counter_f_tol: 0,
            s: x.clone(),
            alpha: T::one(),
        }
    }

    fn update_state<'a, T: FloatNumber + RealNumber, X: Array1<T>, LS: LineSearchMethod<T>>(
        &self,
        f: &'a F<'_, T, X>,
        df: &'a DF<'_, X>,
        ls: &'a LS,
        state: &mut LBFGSState<T, X>,
    ) {
        self.two_loops(state);

        state.x_df_prev.copy_from(&state.x_df);
        state.x_f_prev = state.x_f;
        state.x_prev.copy_from(&state.x);

        let df0 = state.x_df.dot(&state.s);

        let f_alpha = |alpha: T| -> T {
            let mut dx = state.s.clone();
            dx.mul_scalar_mut(alpha);
            dx.add_mut(&state.x);
            f(&dx) // f(x) = f(x .+ gvec .* alpha)
        };

        let df_alpha = |alpha: T| -> T {
            let mut dx = state.s.clone();
            let mut dg = state.x_df.clone();
            dx.mul_scalar_mut(alpha);
            dx.add_mut(&state.x);
            df(&mut dg, &dx); //df(x) = df(x .+ gvec .* alpha)
            state.x_df.dot(&dg)
        };

        let ls_r = ls.search(&f_alpha, &df_alpha, T::one(), state.x_f_prev, df0);
        state.alpha = ls_r.alpha;

        state.s.mul_scalar_mut(state.alpha);
        state.dx.copy_from(&state.s);
        state.x.add_mut(&state.dx);
        state.x_f = ls_r.f_x;
        df(&mut state.x_df, &state.x);
    }

    fn assess_convergence<T: FloatNumber, X: Array1<T>>(
        &self,
        state: &mut LBFGSState<T, X>,
    ) -> bool {
        let (mut x_converged, mut g_converged) = (false, false);

        if state.x.max_diff(&state.x_prev) <= T::from_f64(self.x_atol).unwrap() {
            x_converged = true;
        }

        if state.x.max_diff(&state.x_prev)
            <= T::from_f64(self.x_rtol * state.x.norm(f64::INFINITY)).unwrap()
        {
            x_converged = true;
        }

        if (state.x_f - state.x_f_prev).abs() <= T::from_f64(self.f_abstol).unwrap() {
            state.counter_f_tol += 1;
        }

        if (state.x_f - state.x_f_prev).abs()
            <= T::from_f64(self.f_reltol).unwrap() * state.x_f.abs()
        {
            state.counter_f_tol += 1;
        }

        if state.x_df.norm(f64::INFINITY) <= self.g_atol {
            g_converged = true;
        }

        g_converged || x_converged || state.counter_f_tol > self.successive_f_tol
    }

    fn update_hessian<T: FloatNumber, X: Array1<T>>(
        &self,
        _: &DF<'_, X>,
        state: &mut LBFGSState<T, X>,
    ) {
        state.dg = state.x_df.sub(&state.x_df_prev);
        let rho_iteration = T::one() / state.dx.dot(&state.dg);
        if !rho_iteration.is_infinite() {
            let idx = state.iteration.rem_euclid(self.m);
            state.dx_history[idx].copy_from(&state.dx);
            state.dg_history[idx].copy_from(&state.dg);
            state.rho[idx] = rho_iteration;
        }
    }
}

#[derive(Debug)]
struct LBFGSState<T: FloatNumber, X: Array1<T>> {
    x: X,
    x_prev: X,
    x_f: T,
    x_f_prev: T,
    x_df: X,
    x_df_prev: X,
    rho: Vec<T>,
    dx_history: Vec<X>,
    dg_history: Vec<X>,
    dx: X,
    dg: X,
    twoloop_q: X,
    twoloop_alpha: Vec<T>,
    iteration: usize,
    counter_f_tol: usize,
    s: X,
    alpha: T,
}

impl<T: FloatNumber + RealNumber> FirstOrderOptimizer<T> for LBFGS {
    fn optimize<'a, X: Array1<T>, LS: LineSearchMethod<T>>(
        &self,
        f: &F<'_, T, X>,
        df: &'a DF<'_, X>,
        x0: &X,
        ls: &'a LS,
    ) -> OptimizerResult<T, X> {
        let mut state = self.init_state(x0);

        state.x_f = f(x0);
        df(&mut state.x_df, x0);

        let g_converged = state.x_df.norm(f64::INFINITY) < self.g_atol;
        let mut converged = g_converged;
        let stopped = false;

        while !converged && !stopped && state.iteration < self.max_iter {
            self.update_state(f, df, ls, &mut state);

            converged = self.assess_convergence(&mut state);

            if !converged {
                self.update_hessian(df, &mut state);
            }

            state.iteration += 1;
        }

        OptimizerResult {
            x: state.x,
            f_x: state.x_f,
            iterations: state.iteration,
            converged,
        }
    }
}

/// Correction pairs `(s, y)` of [`LBFGS::optimize_bounded`] in a ring buffer.
/// The oldest pair is at `start`.
struct CorrectionPairs<T: FloatNumber, X: Array1<T>> {
    s: Vec<X>,
    y: Vec<X>,
    rho: Vec<T>,
    start: usize,
    stored: usize,
}

impl<T: FloatNumber + RealNumber, X: Array1<T>> CorrectionPairs<T, X> {
    fn new(x: &X, m: usize) -> Self {
        CorrectionPairs {
            s: vec![x.clone(); m],
            y: vec![x.clone(); m],
            rho: vec![T::zero(); m],
            start: 0,
            stored: 0,
        }
    }

    /// Index of the `k`-th oldest stored pair.
    fn index(&self, k: usize) -> usize {
        (self.start + k) % self.s.len()
    }

    /// Stores the pair if `s^T y` is positive. When the buffer is full, the pair replaces
    /// the oldest pair. A rejected pair does not change the buffer. Returns true if the
    /// pair is stored.
    fn push(&mut self, s: &X, y: &X) -> bool {
        let m = self.s.len();
        let sy = s.dot(y);
        // false also when sy or y^T y is NaN
        let positive_curvature = sy > T::epsilon() * y.dot(y);
        if m == 0 || !positive_curvature {
            return false;
        }
        let j = (self.start + self.stored) % m;
        self.s[j].copy_from(s);
        self.y[j].copy_from(y);
        self.rho[j] = T::one() / sy;
        if self.stored < m {
            self.stored += 1;
        } else {
            self.start = (self.start + 1) % m;
        }
        true
    }

    fn clear(&mut self) {
        self.start = 0;
        self.stored = 0;
    }
}

impl LBFGS {
    /// Minimizes `f` with the box constraint `lower <= x <= upper`, element by element.
    /// Use infinite values in `lower` and `upper` for unbounded elements.
    /// `lower` and `upper` must have the same length as `x0`, must not contain NaN,
    /// and `lower[i] <= upper[i]` must be true for all `i`. Debug builds check these conditions.
    ///
    /// This is a projected L-BFGS method. The step is projected onto the box, and an element
    /// that is on a bound with a gradient that points out of the box is fixed for that iteration.
    /// The step length is found with Armijo backtracking along the projected path,
    /// and a correction pair is stored only when it has positive curvature.
    ///
    /// The method uses `max_iter`, `m`, `g_atol` and `f_reltol`. It stops when the largest
    /// absolute value of the projected gradient is <= `g_atol`, or when the relative decrease
    /// of `f` in one iteration is <= `f_reltol`. In these two cases `converged` is true,
    /// also when this occurs in iteration `max_iter`.
    /// It also stops after `max_iter` iterations, or when the line search does not find a
    /// smaller value of `f`. In these two cases `converged` is false.
    ///
    /// `LBFGS::default()` sets `f_reltol` to 0. With this value, the second criterion stops
    /// the method only when `f` does not decrease in an iteration, thus the method usually
    /// stops on the projected gradient. To stop on a small relative decrease of `f`,
    /// set `f_reltol`, for example to `2.2e-9`, the default of scipy L-BFGS-B.
    ///
    /// ```
    /// use smartcore::optimization::first_order::lbfgs::LBFGS;
    ///
    /// // minimize (x0 - 3)^2 + (x1 + 1)^2 with x0 <= 1 and x1 >= 0
    /// let f = |x: &Vec<f64>| (x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2);
    /// let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
    ///     g[0] = 2.0 * (x[0] - 3.0);
    ///     g[1] = 2.0 * (x[1] + 1.0);
    /// };
    /// let lower = vec![f64::NEG_INFINITY, 0.0];
    /// let upper = vec![1.0, f64::INFINITY];
    /// let result = LBFGS::default().optimize_bounded(&f, &df, &vec![0.0, 0.5], &lower, &upper);
    /// assert!(result.converged);
    /// assert!((result.x[0] - 1.0).abs() < 1e-8);
    /// assert!(result.x[1].abs() < 1e-8);
    /// ```
    pub fn optimize_bounded<T: FloatNumber + RealNumber, X: Array1<T>>(
        &self,
        f: &F<'_, T, X>,
        df: &DF<'_, X>,
        x0: &X,
        lower: &X,
        upper: &X,
    ) -> OptimizerResult<T, X> {
        let n = x0.shape();
        debug_assert_eq!(lower.shape(), n, "lower should have the same length as x0");
        debug_assert_eq!(upper.shape(), n, "upper should have the same length as x0");
        debug_assert!(
            (0..n).all(|i| {
                let (l, u) = (*lower.get(i), *upper.get(i));
                !l.is_nan() && !u.is_nan() && l <= u
            }),
            "bounds should not be NaN and lower should be <= upper"
        );

        let c1 = T::from_f64(1e-4).unwrap();
        let half = T::from_f64(0.5).unwrap();
        let g_atol = T::from_f64(self.g_atol).unwrap();
        let f_reltol = T::from_f64(self.f_reltol).unwrap();
        let project = |x: &mut X| {
            for i in 0..n {
                let v = x.get(i).max(*lower.get(i)).min(*upper.get(i));
                x.set(i, v);
            }
        };
        // v = v + alpha * u, without a new allocation
        let axpy = |v: &mut X, alpha: T, u: &X| {
            for i in 0..n {
                v.set(i, *v.get(i) + alpha * *u.get(i));
            }
        };
        // true if element i is on a bound and the gradient points out of the box
        let is_fixed = |x: &X, g: &X, i: usize| {
            (*x.get(i) <= *lower.get(i) && *g.get(i) > T::zero())
                || (*x.get(i) >= *upper.get(i) && *g.get(i) < T::zero())
        };
        // writes the projected gradient to pg and returns its largest absolute value
        let projected_gradient = |x: &X, g: &X, pg: &mut X| {
            let mut pg_max = T::zero();
            for i in 0..n {
                let pg_i = if is_fixed(x, g, i) {
                    T::zero()
                } else {
                    *g.get(i)
                };
                pg.set(i, pg_i);
                pg_max = pg_max.max(pg_i.abs());
            }
            pg_max
        };

        let mut x = x0.clone();
        project(&mut x);
        let mut x_f = f(&x);
        let mut g = x.clone();
        df(&mut g, &x);
        let mut x_new = x.clone();
        let mut g_new = x.clone();
        let mut s_new = x.clone();
        let mut y_new = x.clone();
        let mut d = x.clone();
        let mut pairs = CorrectionPairs::new(&x, self.m);
        let mut a = vec![T::zero(); self.m];

        let mut iterations = 0;
        let mut pg_max = projected_gradient(&x, &g, &mut d);
        let mut converged = pg_max <= g_atol;

        while !converged && iterations < self.max_iter {
            iterations += 1;

            // two-loop recursion on the projected gradient, which is in d
            for k in (0..pairs.stored).rev() {
                let j = pairs.index(k);
                a[j] = pairs.rho[j] * pairs.s[j].dot(&d);
                axpy(&mut d, -a[j], &pairs.y[j]);
            }
            let gamma = if pairs.stored > 0 {
                let j = pairs.index(pairs.stored - 1);
                T::one() / (pairs.rho[j] * pairs.y[j].dot(&pairs.y[j]))
            } else {
                T::one() / pg_max
            };
            d.mul_scalar_mut(gamma);
            for k in 0..pairs.stored {
                let j = pairs.index(k);
                let b = pairs.rho[j] * pairs.y[j].dot(&d);
                axpy(&mut d, a[j] - b, &pairs.s[j]);
            }
            d.mul_scalar_mut(-T::one());
            for i in 0..n {
                if is_fixed(&x, &g, i) {
                    d.set(i, T::zero());
                }
            }
            if g.dot(&d) >= T::zero() {
                // not a descent direction, restart from the steepest descent
                pairs.clear();
                projected_gradient(&x, &g, &mut d);
                d.mul_scalar_mut(-T::one() / pg_max);
            }

            // Armijo backtracking along the projected path
            let mut t = T::one();
            let mut f_new = None;
            for _ in 0..60 {
                x_new.copy_from(&x);
                axpy(&mut x_new, t, &d);
                project(&mut x_new);
                let f_t = f(&x_new);
                let mut decrease = T::zero();
                for i in 0..n {
                    decrease += *g.get(i) * (*x_new.get(i) - *x.get(i));
                }
                if f_t <= x_f + c1 * decrease {
                    f_new = Some(f_t);
                    break;
                }
                t *= half;
            }
            let Some(f_new) = f_new else {
                break;
            };
            df(&mut g_new, &x_new);

            let f_scale = x_f.abs().max(f_new.abs()).max(T::one());
            let f_converged = x_f - f_new <= f_reltol * f_scale;

            s_new.copy_from(&x_new);
            s_new.sub_mut(&x);
            y_new.copy_from(&g_new);
            y_new.sub_mut(&g);
            pairs.push(&s_new, &y_new);

            x.copy_from(&x_new);
            g.copy_from(&g_new);
            x_f = f_new;
            pg_max = projected_gradient(&x, &g, &mut d);
            converged = f_converged || pg_max <= g_atol;
        }

        OptimizerResult {
            x,
            f_x: x_f,
            iterations,
            converged,
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::RefCell;

    use super::*;
    use crate::optimization::FunctionOrder;
    use crate::optimization::line_search::Backtracking;

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs() {
        let x0 = vec![0., 0.];
        let f = |x: &Vec<f64>| (1.0 - x[0]).powf(2.) + 100.0 * (x[1] - x[0].powf(2.)).powf(2.);

        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            g[0] = -2. * (1. - x[0]) - 400. * (x[1] - x[0].powf(2.)) * x[0];
            g[1] = 200. * (x[1] - x[0].powf(2.));
        };
        let ls: Backtracking<f64> = Backtracking::<f64> {
            order: FunctionOrder::THIRD,
            ..Default::default()
        };
        let optimizer: LBFGS = Default::default();

        let result = optimizer.optimize(&f, &df, &x0, &ls);

        assert!((result.f_x - 0.0).abs() < f64::EPSILON);
        assert!((result.x[0] - 1.0).abs() < 1e-8);
        assert!((result.x[1] - 1.0).abs() < 1e-8);
        assert!(result.iterations <= 24);

        // without a step, the loss is the one at the start point
        let optimizer = LBFGS {
            max_iter: 0,
            ..Default::default()
        };
        assert_eq!(optimizer.optimize(&f, &df, &x0, &ls).f_x, 1.0);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs_evaluates_each_point_once() {
        let (f_points, df_points) = (RefCell::new(vec![]), RefCell::new(vec![]));
        let f = |x: &Vec<f64>| {
            f_points.borrow_mut().push(x.clone());
            (1.0 - x[0]).powf(2.) + 100.0 * (x[1] - x[0].powf(2.)).powf(2.)
        };
        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            df_points.borrow_mut().push(x.clone());
            g[0] = -2. * (1. - x[0]) - 400. * (x[1] - x[0].powf(2.)) * x[0];
            g[1] = 200. * (x[1] - x[0].powf(2.));
        };

        LBFGS::default().optimize(&f, &df, &vec![0., 0.], &Backtracking::default());

        for points in [f_points.into_inner(), df_points.into_inner()] {
            for (i, x) in points.iter().enumerate() {
                assert!(!points[..i].contains(x), "evaluated twice at {x:?}");
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs_bounded_inactive_bounds() {
        let x0 = vec![0., 0.];
        let f = |x: &Vec<f64>| (1.0 - x[0]).powf(2.) + 100.0 * (x[1] - x[0].powf(2.)).powf(2.);
        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            g[0] = -2. * (1. - x[0]) - 400. * (x[1] - x[0].powf(2.)) * x[0];
            g[1] = 200. * (x[1] - x[0].powf(2.));
        };
        let lower = vec![-5., -5.];
        let upper = vec![5., 5.];
        let optimizer = LBFGS {
            g_atol: 1e-10,
            ..Default::default()
        };
        let result = optimizer.optimize_bounded(&f, &df, &x0, &lower, &upper);
        assert!(result.converged);
        assert!((result.x[0] - 1.0).abs() < 1e-6);
        assert!((result.x[1] - 1.0).abs() < 1e-6);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs_bounded_active_bounds() {
        // the unconstrained minimum is outside the box
        let f = |x: &Vec<f64>| {
            (x[0] - 3.).powi(2) + (x[1] + 1.).powi(2) + (x[2] - 2.).powi(2) + x[0] * x[1]
        };
        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            g[0] = 2. * (x[0] - 3.) + x[1];
            g[1] = 2. * (x[1] + 1.) + x[0];
            g[2] = 2. * (x[2] - 2.);
        };
        let lower = vec![f64::NEG_INFINITY, 0., f64::NEG_INFINITY];
        let upper = vec![1., f64::INFINITY, f64::INFINITY];
        let x0 = vec![5., 5., 5.];
        let result = LBFGS::default().optimize_bounded(&f, &df, &x0, &lower, &upper);
        assert!(result.converged);
        assert!((result.x[0] - 1.).abs() < 1e-8);
        assert!(result.x[1].abs() < 1e-8);
        assert!((result.x[2] - 2.).abs() < 1e-6);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs_bounded_max_iter() {
        let f = |x: &Vec<f64>| (1.0 - x[0]).powf(2.) + 100.0 * (x[1] - x[0].powf(2.)).powf(2.);
        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            g[0] = -2. * (1. - x[0]) - 400. * (x[1] - x[0].powf(2.)) * x[0];
            g[1] = 200. * (x[1] - x[0].powf(2.));
        };
        let bound = vec![f64::INFINITY; 2];
        let lower = vec![f64::NEG_INFINITY; 2];
        let optimizer = LBFGS {
            max_iter: 2,
            ..Default::default()
        };
        let result = optimizer.optimize_bounded(&f, &df, &vec![0., 0.], &lower, &bound);
        assert!(!result.converged);
        assert_eq!(result.iterations, 2);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs_bounded_converged_on_last_iteration() {
        let f = |x: &Vec<f64>| (x[0] - 1.).powi(2) + 10. * (x[1] + 2.).powi(2);
        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            g[0] = 2. * (x[0] - 1.);
            g[1] = 20. * (x[1] + 2.);
        };
        let lower = vec![f64::NEG_INFINITY; 2];
        let upper = vec![f64::INFINITY; 2];
        let result = LBFGS::default().optimize_bounded(&f, &df, &vec![0., 0.], &lower, &upper);
        assert!(result.converged);
        assert!(result.iterations > 1);

        let optimizer = LBFGS {
            max_iter: result.iterations,
            ..Default::default()
        };
        let last = optimizer.optimize_bounded(&f, &df, &vec![0., 0.], &lower, &upper);
        assert!(last.converged);
        assert_eq!(last.iterations, result.iterations);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn correction_pairs_reject_with_full_buffer() {
        let mut pairs: CorrectionPairs<f64, Vec<f64>> = CorrectionPairs::new(&vec![0., 0.], 2);
        assert!(pairs.push(&vec![1., 0.], &vec![2., 0.]));
        assert!(pairs.push(&vec![0., 1.], &vec![0., 3.]));
        assert_eq!(pairs.stored, 2);

        // negative curvature, the buffer must not change
        assert!(!pairs.push(&vec![1., 1.], &vec![-1., -1.]));
        assert_eq!(pairs.stored, 2);
        let oldest = pairs.index(0);
        assert_eq!(pairs.s[oldest], vec![1., 0.]);
        assert_eq!(pairs.y[oldest], vec![2., 0.]);
        assert_eq!(pairs.rho[oldest], 0.5);

        // a new pair replaces the oldest pair
        assert!(pairs.push(&vec![1., 1.], &vec![1., 1.]));
        assert_eq!(pairs.s[pairs.index(0)], vec![0., 1.]);
        assert_eq!(pairs.s[pairs.index(1)], vec![1., 1.]);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn lbfgs_bounded_nonconvex() {
        // concave near x0 = 0, so some correction pairs have negative curvature
        let f = |x: &Vec<f64>| x[0].powi(4) - 2. * x[0].powi(2) + (x[1] - 0.5).powi(2);
        let df = |g: &mut Vec<f64>, x: &Vec<f64>| {
            g[0] = 4. * x[0].powi(3) - 4. * x[0];
            g[1] = 2. * (x[1] - 0.5);
        };
        let lower = vec![-2., -2.];
        let upper = vec![2., 2.];
        let optimizer = LBFGS {
            m: 2,
            g_atol: 1e-10,
            ..Default::default()
        };
        let result = optimizer.optimize_bounded(&f, &df, &vec![0.1, -1.], &lower, &upper);
        assert!(result.converged);
        assert!((result.x[0] - 1.).abs() < 1e-6);
        assert!((result.x[1] - 0.5).abs() < 1e-6);
    }
}
