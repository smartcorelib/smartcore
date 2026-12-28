//! # Euclidian Metric Distance
//!
//! The Euclidean distance (L2) between two points \\( x \\) and \\( y \\) in n-space is defined as
//!
//! \\[ d(x, y) = \sqrt{\sum_{i=1}^n (x-y)^2} \\]
//!
//! Example:
//!
//! ```
//! use smartcore::metrics::distance::Distance;
//! use smartcore::metrics::distance::euclidian::Euclidian;
//!
//! let x = vec![1., 1.];
//! let y = vec![2., 2.];
//!
//! let l2: f64 = Euclidian::new().distance(&x, &y);
//! ```
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
use core::marker::PhantomData;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::linalg::basic::arrays::ArrayView1;
use crate::numbers::basenum::Number;

use super::Distance;

/// Euclidean distance is a measure of the true straight line distance between two points in Euclidean n-space.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
pub struct Euclidian<T> {
    _t: PhantomData<T>,
}

impl<T: Number> Default for Euclidian<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Number> Euclidian<T> {
    /// instatiate the initial structure
    #[must_use]
    pub fn new() -> Euclidian<T> {
        Euclidian { _t: PhantomData }
    }

    /// return sum of squared distances
    #[inline]
    pub(crate) fn squared_distance<A: ArrayView1<T>>(x: &A, y: &A) -> f64 {
        if x.shape() != y.shape() {
            panic!("Input vector sizes are different.");
        }

        let sum: f64 = x
            .iterator(0)
            .zip(y.iterator(0))
            .map(|(&a, &b)| {
                let r = a.to_f64().unwrap() - b.to_f64().unwrap();
                r * r
            })
            .sum();

        sum
    }
}

impl<T: Number, A: ArrayView1<T>> Distance<A> for Euclidian<T> {
    fn distance(&self, x: &A, y: &A) -> f64 {
        Euclidian::squared_distance(x, y).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn squared_distance() {
        let a = vec![1, 2, 3];
        let b = vec![4, 5, 6];

        let l2: f64 = Euclidian::new().distance(&a, &b);

        assert!((l2 - 5.19615242).abs() < 1e-8);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn euclidean_distance_zero_for_identical_points() {
        use proptest::prelude::*;

        proptest!(
            |(a in proptest::collection::vec(-100.0f64..100.0, 1..=10))|
            {
                let dist: f64 = Euclidian::new().distance(&a, &a);
                prop_assert!(dist.abs() < 1e-10, "d(a,a)={dist}");
            }
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn euclidean_distance_symmetric() {
        use proptest::prelude::*;

        proptest!( |(len in 1usize..=10,
                   a_vals in proptest::collection::vec(-100.0f64..100.0, 10),
                   b_vals in proptest::collection::vec(-100.0f64..100.0, 10))| {
            let a: Vec<f64> = a_vals[..len].to_vec();
            let b: Vec<f64> = b_vals[..len].to_vec();
            let d_ab: f64 = Euclidian::new().distance(&a, &b);
            let d_ba: f64 = Euclidian::new().distance(&b, &a);
            prop_assert!((d_ab - d_ba).abs() < 1e-10, "d(a,b)={}, d(b,a)={}", d_ab, d_ba);
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn euclidean_distance_triangle_inequality() {
        use proptest::prelude::*;

        proptest!( |(len in 1usize..=8,
                   a_vals in proptest::collection::vec(-50.0f64..50.0, 8),
                   b_vals in proptest::collection::vec(-50.0f64..50.0, 8),
                   c_vals in proptest::collection::vec(-50.0f64..50.0, 8))| {
            let a: Vec<f64> = a_vals[..len].to_vec();
            let b: Vec<f64> = b_vals[..len].to_vec();
            let c: Vec<f64> = c_vals[..len].to_vec();
            let d_ab: f64 = Euclidian::new().distance(&a, &b);
            let d_bc: f64 = Euclidian::new().distance(&b, &c);
            let d_ac: f64 = Euclidian::new().distance(&a, &c);
            prop_assert!(d_ac <= d_ab + d_bc + 1e-9,
                "triangle inequality violated: d(a,c)={}, d(a,b)+d(b,c)={}",
                d_ac, d_ab + d_bc);
        });
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn euclidian_distance_integers() {
        let d: f64 = Euclidian::new().distance(&vec![0u8, 10], &vec![20u8, 0]);
        assert!((d - 500f64.sqrt()).abs() < 1e-8);

        let d: f64 = Euclidian::new().distance(&vec![-100i8, 100], &vec![100i8, -100]);
        assert!((d - 80000f64.sqrt()).abs() < 1e-8);
    }
}
