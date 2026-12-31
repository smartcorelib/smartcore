//! # Cosine Distance Metric
//!
//! The cosine distance between two points \\( x \\) and \\( y \\) in n-space is defined as:
//!
//! \\[ d(x, y) = 1 - \frac{x \cdot y}{||x|| ||y||} \\]
//!
//! where \\( x \cdot y \\) is the dot product of the vectors, and \\( ||x|| \\) and \\( ||y|| \\)
//! are their respective magnitudes (Euclidean norms).
//!
//! Cosine distance measures the angular dissimilarity between vectors, ranging from 0 to 2.
//! A value of 0 indicates identical direction (parallel vectors), while larger values indicate
//! greater angular separation.
//!
//! The cosine distance does not follow the triangle inequality, but its square root does: for two vectors of
//! length 1, \\( \sqrt{2 d(x, y)} \\) is the Euclidean distance between them.
//!
//! Example:
//!
//! ```
//! use smartcore::metrics::distance::Distance;
//! use smartcore::metrics::distance::cosine::Cosine;
//!
//! let x = vec![1., 1.];
//! let y = vec![2., 2.];
//!
//! let cosine_dist: f64 = Cosine::new().distance(&x, &y);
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

/// Margin for the rounding error of a cosine distance. Near 0, the square root makes this error much larger: an error
/// of 1e-16 in the distance becomes 1e-8. The square root of `d + margin` follows the triangle inequality if the margin
/// is at least 3 times the error. For `n` columns, plain sums have an error of at most about `n * f64::EPSILON`: one
/// half comes from the dot product and one quarter from each norm. So this margin is enough up to `MAX_PLAIN_SUM`
/// columns.
const ROUNDING_MARGIN: f64 = 1e-11;

/// Longer rows use a compensated sum. Its error does not grow with `n`, but it is about 3 times slower.
pub(crate) const MAX_PLAIN_SUM: usize = 10_000;

const _: () = assert!(3.0 * MAX_PLAIN_SUM as f64 * f64::EPSILON <= ROUNDING_MARGIN);

/// Neumaier's compensated sum: error `eps |sum|` plus `O(n eps^2) sum |v_i|`, instead of the `n eps sum |v_i|` of a
/// sequential sum. Chosen over pairwise summation because the bound does not depend on `n`.
fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut lost = 0.0_f64;
    for v in values {
        let t = sum + v;
        lost += if sum.abs() >= v.abs() {
            (sum - t) + v
        } else {
            (v - t) + sum
        };
        sum = t;
    }
    if sum.is_finite() { sum + lost } else { sum }
}

/// Cosine distance is a measure of the angular dissimilarity between two non-zero vectors in n-space.
/// It is defined as 1 minus the cosine similarity of the vectors.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
pub struct Cosine<T> {
    _t: PhantomData<T>,
}

impl<T: Number> Default for Cosine<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Number> Cosine<T> {
    /// Instantiate the initial structure
    #[must_use]
    pub fn new() -> Cosine<T> {
        Cosine { _t: PhantomData }
    }

    /// Calculate the dot product of two vectors using smartcore's ArrayView1 trait
    #[inline]
    pub(crate) fn dot_product<A: ArrayView1<T>>(x: &A, y: &A) -> f64 {
        if x.shape() != y.shape() {
            panic!("Input vector sizes are different.");
        }

        let products = x
            .iterator(0)
            .zip(y.iterator(0))
            .map(|(&a, &b)| a.to_f64().unwrap() * b.to_f64().unwrap());
        if x.shape() <= MAX_PLAIN_SUM {
            products.sum()
        } else {
            compensated_sum(products)
        }
    }

    /// Calculate the squared magnitude (norm squared) of a vector
    #[inline]
    pub(crate) fn squared_magnitude<A: ArrayView1<T>>(x: &A) -> f64 {
        compensated_sum(x.iterator(0).map(|&a| {
            let val = a.to_f64().unwrap();
            val * val
        }))
    }

    /// Calculate the magnitude (Euclidean norm) of a vector
    #[inline]
    pub(crate) fn magnitude<A: ArrayView1<T>>(x: &A) -> f64 {
        if x.shape() <= MAX_PLAIN_SUM {
            x.norm2()
        } else {
            Self::squared_magnitude(x).sqrt()
        }
    }

    /// Calculate cosine similarity between two vectors
    #[inline]
    pub(crate) fn cosine_similarity<A: ArrayView1<T>>(x: &A, y: &A) -> f64 {
        let dot_product = Self::dot_product(x, y);
        let magnitude_x = Self::magnitude(x);
        let magnitude_y = Self::magnitude(y);

        if magnitude_x == 0.0 || magnitude_y == 0.0 {
            return f64::MIN;
        }

        dot_product / (magnitude_x * magnitude_y)
    }
}

impl<T: Number, A: ArrayView1<T>> Distance<A> for Cosine<T> {
    fn distance(&self, x: &A, y: &A) -> f64 {
        let similarity = Cosine::cosine_similarity(x, y);
        1.0 - similarity
    }

    fn to_metric(&self, distance: f64) -> f64 {
        (distance.max(0.0) + ROUNDING_MARGIN).sqrt()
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
    fn cosine_distance_identical_vectors() {
        let a = vec![1, 2, 3];
        let b = vec![1, 2, 3];

        let dist: f64 = Cosine::new().distance(&a, &b);

        assert!((dist - 0.0).abs() < 1e-8);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_distance_orthogonal_vectors() {
        let a = vec![1, 0];
        let b = vec![0, 1];

        let dist: f64 = Cosine::new().distance(&a, &b);

        assert!((dist - 1.0).abs() < 1e-8);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_distance_opposite_vectors() {
        let a = vec![1, 2, 3];
        let b = vec![-1, -2, -3];

        let dist: f64 = Cosine::new().distance(&a, &b);

        assert!((dist - 2.0).abs() < 1e-8);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_distance_general_case() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![2.0, 1.0, 3.0];

        let dist: f64 = Cosine::new().distance(&a, &b);

        // Expected cosine similarity: (1*2 + 2*1 + 3*3) / (sqrt(1+4+9) * sqrt(4+1+9))
        // = (2 + 2 + 9) / (sqrt(14) * sqrt(14)) = 13/14 ≈ 0.9286
        // So cosine distance = 1 - 13/14 = 1/14 ≈ 0.0714
        let expected_dist = 1.0 - (13.0 / 14.0);
        assert!((dist - expected_dist).abs() < 1e-8);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[should_panic(expected = "Input vector sizes are different.")]
    fn cosine_distance_different_sizes() {
        let a = vec![1, 2];
        let b = vec![1, 2, 3];

        let _dist: f64 = Cosine::new().distance(&a, &b);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_distance_zero_vector() {
        let a = vec![0, 0, 0];
        let b = vec![1, 2, 3];

        let dist: f64 = Cosine::new().distance(&a, &b);
        assert!(dist > 1e300)
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_distance_float_precision() {
        let a = vec![1.0f32, 2.0, 3.0];
        let b = vec![4.0f32, 5.0, 6.0];

        let dist: f64 = Cosine::new().distance(&a, &b);

        // Calculate expected value manually
        let dot_product = 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0; // = 32
        let mag_a = (1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0_f64).sqrt(); // = sqrt(14)
        let mag_b = (4.0 * 4.0 + 5.0 * 5.0 + 6.0 * 6.0_f64).sqrt(); // = sqrt(77)
        let expected_similarity = dot_product / (mag_a * mag_b);
        let expected_distance = 1.0 - expected_similarity;

        assert!((dist - expected_distance).abs() < 1e-6);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_distance_integers() {
        let dist: f64 = Cosine::new().distance(&vec![16u8, 16], &vec![16u8, 16]);
        assert!(dist.abs() < 1e-8);

        let dist: f64 = Cosine::new().distance(&vec![16i8, 16], &vec![-16i8, -16]);
        assert!((dist - 2.0).abs() < 1e-8);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_to_metric_follows_triangle_inequality() {
        // The grid contains the zero vector and vectors with the same direction.
        let points: Vec<Vec<i32>> = (0..49).map(|i| vec![i / 7 - 3, i % 7 - 3]).collect();
        let cosine = Cosine::new();
        let metric = |a, b| {
            let d: f64 = cosine.distance(a, b);
            Distance::<Vec<i32>>::to_metric(&cosine, d)
        };

        for a in &points {
            for b in &points {
                for c in &points {
                    assert!(
                        metric(a, c) <= metric(a, b) + metric(b, c),
                        "{a:?} {b:?} {c:?}"
                    );
                }
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn only_long_rows_use_a_compensated_sum() {
        // 1e16 + 1 rounds to 1e16, so a plain sum loses the small values.
        let row = |start: [f64; 3], n: usize| {
            let mut v = vec![0.0; n];
            v[..3].copy_from_slice(&start);
            v
        };
        let dot = |n| Cosine::dot_product(&row([1e16, 1.0, -1e16], n), &vec![1.0; n]);
        let norm = |n| Cosine::magnitude(&row([1e8, 1.0, 1.0], n));

        assert_eq!((0.0, 1e8), (dot(MAX_PLAIN_SUM), norm(MAX_PLAIN_SUM)));
        assert_eq!(1.0, dot(MAX_PLAIN_SUM + 1));
        assert!(norm(MAX_PLAIN_SUM + 1) > 1e8);
    }

    // The vectors of the review on #693: for 100001 values, plain sums lose about 1e-11.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cosine_to_metric_follows_triangle_inequality_for_long_vectors() {
        for n in [MAX_PLAIN_SUM, MAX_PLAIN_SUM + 1, 100_001] {
            let long = |tail: f64| {
                let mut v = vec![tail; n];
                v[0] = 1.0;
                v
            };
            let points = [long(1e-8), long(-1e-8), long(0.0)];
            let cosine = Cosine::new();
            let metric = |a: &Vec<f64>, b: &Vec<f64>| {
                let d: f64 = cosine.distance(a, b);
                Distance::<Vec<f64>>::to_metric(&cosine, d)
            };

            for a in &points {
                for b in &points {
                    for c in &points {
                        assert!(metric(a, c) <= metric(a, b) + metric(b, c), "{n} columns");
                    }
                }
            }
        }
    }
}
