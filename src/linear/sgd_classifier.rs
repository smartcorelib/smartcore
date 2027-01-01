//! # Stochastic Gradient Descent Classifier
//!
//! Linear classifier fitted by stochastic gradient descent (SGD).
//! SGD updates model weights one sample at a time, which makes this estimator
//! useful for incremental learning on data that does not fit in memory.
//!
//! The model minimizes a regularized training objective:
//!
//! \\[E(w, b) = \frac{1}{N}\sum_{i=1}^{N} L(y_i, f(x_i)) + \frac{\alpha}{2}\lVert w \rVert^2\\]
//!
//! where \\(L\\) is the selected loss function, \\(\alpha\\) controls L2
//! regularization, and \\(f(x)=w^Tx+b\\) is the linear decision function.
//!
//! Example:
//!
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::linear::sgd_classifier::*;
//!
//! // Iris data
//! let x = DenseMatrix::from_2d_array(&[
//!     &[5.1, 3.5, 1.4, 0.2],
//!     &[4.9, 3.0, 1.4, 0.2],
//!     &[4.7, 3.2, 1.3, 0.2],
//!     &[4.6, 3.1, 1.5, 0.2],
//!     &[5.0, 3.6, 1.4, 0.2],
//!     &[5.4, 3.9, 1.7, 0.4],
//!     &[4.6, 3.4, 1.4, 0.3],
//!     &[5.0, 3.4, 1.5, 0.2],
//!     &[4.4, 2.9, 1.4, 0.2],
//!     &[4.9, 3.1, 1.5, 0.1],
//!     &[7.0, 3.2, 4.7, 1.4],
//!     &[6.4, 3.2, 4.5, 1.5],
//!     &[6.9, 3.1, 4.9, 1.5],
//!     &[5.5, 2.3, 4.0, 1.3],
//!     &[6.5, 2.8, 4.6, 1.5],
//!     &[5.7, 2.8, 4.5, 1.3],
//!     &[6.3, 3.3, 4.7, 1.6],
//!     &[4.9, 2.4, 3.3, 1.0],
//!     &[6.6, 2.9, 4.6, 1.3],
//!     &[5.2, 2.7, 3.9, 1.4],
//! ]).unwrap();
//! let y: Vec<i32> = vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
//!
//! let clf = SGDClassifier::fit(
//!     &x,
//!     &y,
//!     SGDClassifierParameters::default()
//!         .with_alpha(0.001)
//!         .with_learning_rate(0.01)
//!         .with_max_iter(200)
//!         .with_seed(42),
//! )
//! .unwrap();
//!
//! let y_hat = clf.predict(&x).unwrap();
//! assert_eq!(y_hat, y);
//! ```
//!
//! ## Notes:
//!
//! * For more than two classes, `LogLoss` trains a joint softmax model, while
//!   `Hinge` trains a one-vs-rest model. This differs from scikit-learn, where
//!   `SGDClassifier` is one-vs-rest for every loss.
//! * The learning rate is constant: there is no decay schedule and no feature
//!   scaling. Results depend strongly on feature scale, so standardize the
//!   input when needed.
//! * `partial_fit` makes a single pass over the supplied batch. The first batch
//!   must contain at least two classes; later batches may only use classes seen
//!   in that first batch.
//!
//! ## References:
//!
//! * ["Stochastic Gradient Descent", L. Bottou, in *Advanced Lectures on Machine Learning*, 2012](https://leon.bottou.org/publications/pdf/online-1998.pdf)
//! * ["An Introduction to Statistical Learning", James G., Witten D., Hastie T., Tibshirani R., 4. Classification](http://faculty.marshall.usc.edu/gareth-james/ISL/)
//!
use core::fmt::Debug;
use core::marker::PhantomData;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use rand::seq::SliceRandom;

use crate::api::{Predictor, SupervisedEstimator};
use crate::error::Failed;
use crate::linalg::basic::arrays::{Array1, Array2, MutArrayView1};
use crate::numbers::basenum::Number;
use crate::numbers::floatnum::FloatNumber;
use crate::numbers::realnum::RealNumber;
use crate::rand_custom::get_rng_impl;

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, Eq, PartialEq, Copy)]
/// Loss function used by [`SGDClassifier`].
pub enum SGDLoss {
    /// Logistic regression loss for classification.
    LogLoss,
    /// Linear Support Vector Machine loss.
    Hinge,
}

/// Parameters for [`SGDClassifier`].
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct SGDClassifierParameters<T: Number + FloatNumber + RealNumber> {
    /// L2 regularization parameter.
    pub alpha: T,
    /// Whether to fit an intercept term.
    pub fit_intercept: bool,
    /// Number of passes over the training data.
    pub max_iter: usize,
    /// Stopping tolerance on epoch loss change.
    pub tol: T,
    /// Step size used for weight updates.
    pub learning_rate: T,
    /// Seed for sample shuffling. When `None`, the crate RNG is used.
    pub seed: Option<u64>,
    /// Loss function to optimize.
    pub loss: SGDLoss,
}

impl<T: Number + FloatNumber + RealNumber> Default for SGDClassifierParameters<T> {
    fn default() -> Self {
        Self {
            alpha: T::from_f64(0.0001).unwrap(),
            fit_intercept: true,
            max_iter: 1000,
            tol: T::from_f64(1e-3).unwrap(),
            learning_rate: T::from_f64(0.01).unwrap(),
            seed: None,
            loss: SGDLoss::LogLoss,
        }
    }
}

impl<T: Number + FloatNumber + RealNumber> SGDClassifierParameters<T> {
    /// L2 regularization parameter.
    pub fn with_alpha(mut self, alpha: T) -> Self {
        self.alpha = alpha;
        self
    }

    /// Whether to fit an intercept term.
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Number of passes over the training data.
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Stopping tolerance on epoch loss change.
    pub fn with_tol(mut self, tol: T) -> Self {
        self.tol = tol;
        self
    }

    /// Step size used for weight updates.
    pub fn with_learning_rate(mut self, learning_rate: T) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Seed for sample shuffling.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Loss function to optimize.
    pub fn with_loss(mut self, loss: SGDLoss) -> Self {
        self.loss = loss;
        self
    }
}

/// Search parameters for [`SGDClassifier`].
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[derive(Debug, Clone)]
#[must_use]
pub struct SGDClassifierSearchParameters<T: Number + FloatNumber + RealNumber> {
    /// L2 regularization parameter.
    pub alpha: Vec<T>,
    /// Whether to fit an intercept term.
    pub fit_intercept: Vec<bool>,
    /// Number of passes over the training data.
    pub max_iter: Vec<usize>,
    /// Stopping tolerance on epoch loss change.
    pub tol: Vec<T>,
    /// Step size used for weight updates.
    pub learning_rate: Vec<T>,
    /// Seed for sample shuffling.
    pub seed: Vec<Option<u64>>,
    /// Loss function to optimize.
    pub loss: Vec<SGDLoss>,
}

impl<T: Number + FloatNumber + RealNumber> Default for SGDClassifierSearchParameters<T> {
    fn default() -> Self {
        let default_params = SGDClassifierParameters::<T>::default();
        Self {
            alpha: vec![default_params.alpha],
            fit_intercept: vec![default_params.fit_intercept],
            max_iter: vec![default_params.max_iter],
            tol: vec![default_params.tol],
            learning_rate: vec![default_params.learning_rate],
            seed: vec![default_params.seed],
            loss: vec![default_params.loss],
        }
    }
}

impl<T: Number + FloatNumber + RealNumber> SGDClassifierSearchParameters<T> {
    /// Grid values for the L2 regularization parameter.
    pub fn with_alpha(mut self, alpha: Vec<T>) -> Self {
        self.alpha = alpha;
        self
    }
    /// Grid values for whether to fit an intercept term.
    pub fn with_fit_intercept(mut self, fit_intercept: Vec<bool>) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }
    /// Grid values for the number of passes over the training data.
    pub fn with_max_iter(mut self, max_iter: Vec<usize>) -> Self {
        self.max_iter = max_iter;
        self
    }
    /// Grid values for the stopping tolerance.
    pub fn with_tol(mut self, tol: Vec<T>) -> Self {
        self.tol = tol;
        self
    }
    /// Grid values for the step size.
    pub fn with_learning_rate(mut self, learning_rate: Vec<T>) -> Self {
        self.learning_rate = learning_rate;
        self
    }
    /// Grid values for the shuffle seed.
    pub fn with_seed(mut self, seed: Vec<Option<u64>>) -> Self {
        self.seed = seed;
        self
    }
    /// Grid values for the loss function.
    pub fn with_loss(mut self, loss: Vec<SGDLoss>) -> Self {
        self.loss = loss;
        self
    }
}

/// Iterator over [`SGDClassifierSearchParameters`].
pub struct SGDClassifierSearchParametersIterator<T: Number + FloatNumber + RealNumber> {
    params: SGDClassifierSearchParameters<T>,
    lengths: [usize; 7],
    total: usize,
    current: usize,
}

impl<T: Number + FloatNumber + RealNumber> IntoIterator for SGDClassifierSearchParameters<T> {
    type Item = SGDClassifierParameters<T>;
    type IntoIter = SGDClassifierSearchParametersIterator<T>;

    fn into_iter(self) -> Self::IntoIter {
        let lengths = [
            self.alpha.len(),
            self.fit_intercept.len(),
            self.max_iter.len(),
            self.tol.len(),
            self.learning_rate.len(),
            self.seed.len(),
            self.loss.len(),
        ];
        let total = lengths.iter().copied().product();
        SGDClassifierSearchParametersIterator {
            params: self,
            lengths,
            total,
            current: 0,
        }
    }
}

impl<T: Number + FloatNumber + RealNumber> Iterator for SGDClassifierSearchParametersIterator<T> {
    type Item = SGDClassifierParameters<T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current >= self.total {
            return None;
        }
        let mut rem = self.current;
        let i_loss = rem % self.lengths[6];
        rem /= self.lengths[6];
        let i_seed = rem % self.lengths[5];
        rem /= self.lengths[5];
        let i_lr = rem % self.lengths[4];
        rem /= self.lengths[4];
        let i_tol = rem % self.lengths[3];
        rem /= self.lengths[3];
        let i_max = rem % self.lengths[2];
        rem /= self.lengths[2];
        let i_fit = rem % self.lengths[1];
        rem /= self.lengths[1];
        let i_alpha = rem % self.lengths[0];

        let item = SGDClassifierParameters {
            alpha: self.params.alpha[i_alpha],
            fit_intercept: self.params.fit_intercept[i_fit],
            max_iter: self.params.max_iter[i_max],
            tol: self.params.tol[i_tol],
            learning_rate: self.params.learning_rate[i_lr],
            seed: self.params.seed[i_seed],
            loss: self.params.loss[i_loss],
        };
        self.current += 1;
        Some(item)
    }
}

/// Stochastic Gradient Descent classifier.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
pub struct SGDClassifier<
    TX: Number + FloatNumber + RealNumber,
    TY: Number + Ord,
    X: Array2<TX>,
    Y: Array1<TY>,
> {
    coefficients: Option<X>,
    intercept: Option<X>,
    classes: Option<Vec<TY>>,
    num_attributes: usize,
    num_classes: usize,
    _phantom_tx: PhantomData<TX>,
    _phantom_y: PhantomData<Y>,
}

impl<TX: Number + FloatNumber + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    PartialEq for SGDClassifier<TX, TY, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        if self.classes.is_none() || other.classes.is_none() {
            return self.classes.is_none()
                && other.classes.is_none()
                && self.coefficients.is_none()
                && other.coefficients.is_none()
                && self.intercept.is_none()
                && other.intercept.is_none()
                && self.num_classes == other.num_classes
                && self.num_attributes == other.num_attributes;
        }
        if self.num_classes != other.num_classes
            || self.num_attributes != other.num_attributes
            || self.classes().len() != other.classes().len()
        {
            false
        } else {
            for i in 0..self.classes().len() {
                if self.classes()[i] != other.classes()[i] {
                    return false;
                }
            }
            self.coefficients()
                .iterator(0)
                .zip(other.coefficients().iterator(0))
                .all(|(&a, &b)| (a - b).abs() <= TX::epsilon())
                && self
                    .intercept()
                    .iterator(0)
                    .zip(other.intercept().iterator(0))
                    .all(|(&a, &b)| (a - b).abs() <= TX::epsilon())
        }
    }
}

impl<TX: Number + FloatNumber + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    SupervisedEstimator<X, Y, SGDClassifierParameters<TX>> for SGDClassifier<TX, TY, X, Y>
{
    fn new() -> Self {
        Self {
            coefficients: Option::None,
            intercept: Option::None,
            classes: Option::None,
            num_attributes: 0,
            num_classes: 0,
            _phantom_tx: PhantomData,
            _phantom_y: PhantomData,
        }
    }

    fn fit(x: &X, y: &Y, parameters: SGDClassifierParameters<TX>) -> Result<Self, Failed> {
        SGDClassifier::fit(x, y, parameters)
    }
}

impl<TX: Number + FloatNumber + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    Predictor<X, Y> for SGDClassifier<TX, TY, X, Y>
{
    fn predict(&self, x: &X) -> Result<Y, Failed> {
        self.predict(x)
    }
}

impl<TX: Number + FloatNumber + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    SGDClassifier<TX, TY, X, Y>
{
    /// Fits SGD classifier to your data.
    /// * `x` - _NxM_ matrix with _N_ observations and _M_ features in each observation.
    /// * `y` - target class values
    /// * `parameters` - hyperparameters
    pub fn fit(
        x: &X,
        y: &Y,
        parameters: SGDClassifierParameters<TX>,
    ) -> Result<SGDClassifier<TX, TY, X, Y>, Failed> {
        let epochs = parameters.max_iter;
        let mut model = Self::new();
        model.train(x, y, parameters, epochs)?;
        Ok(model)
    }

    fn validate_parameters(parameters: &SGDClassifierParameters<TX>) -> Result<(), Failed> {
        if parameters.max_iter == 0 {
            return Err(Failed::fit("max_iter should be positive"));
        }
        if !parameters.learning_rate.is_finite() || parameters.learning_rate <= TX::zero() {
            return Err(Failed::fit("learning_rate should be finite and positive"));
        }
        if !parameters.alpha.is_finite() || parameters.alpha < TX::zero() {
            return Err(Failed::fit("alpha should be finite and non-negative"));
        }
        if !parameters.tol.is_finite() || parameters.tol < TX::zero() {
            return Err(Failed::fit("tol should be finite and non-negative"));
        }
        Ok(())
    }

    fn train(
        &mut self,
        x: &X,
        y: &Y,
        parameters: SGDClassifierParameters<TX>,
        epochs: usize,
    ) -> Result<(), Failed> {
        Self::validate_parameters(&parameters)?;

        let (x_nrows, num_attributes) = x.shape();
        let y_nrows = y.shape();

        if x_nrows != y_nrows {
            return Err(Failed::fit(
                "Number of rows of X doesn't match number of rows of Y",
            ));
        }
        if x_nrows == 0 {
            return Err(Failed::fit("Number of rows of X should be positive"));
        }

        // Finite data check.
        for i in 0..x_nrows {
            for j in 0..num_attributes {
                if !x.get((i, j)).is_finite() {
                    return Err(Failed::fit("X and y should only contain finite values"));
                }
            }
            if let Some(value) = TX::from(*y.get(i)) {
                if !value.is_finite() {
                    return Err(Failed::fit("X and y should only contain finite values"));
                }
            }
        }

        let classes = match &self.classes {
            None => {
                let classes = y.unique();
                let k = classes.len();
                if k < 2 {
                    return Err(Failed::fit(&format!(
                        "incorrect number of classes: {k}. Should be >= 2."
                    )));
                }
                let n_classes_out = if k == 2 { 1 } else { k };
                // Validate malformed state before modifying.
                if let Some(coeffs) = &self.coefficients {
                    let (r, c) = coeffs.shape();
                    if r != n_classes_out || c != num_attributes {
                        return Err(Failed::fit(
                            "coefficients shape does not match model metadata",
                        ));
                    }
                }
                if let Some(intercept) = &self.intercept {
                    let (r, c) = intercept.shape();
                    if r != n_classes_out || c != 1 {
                        return Err(Failed::fit("intercept shape does not match model metadata"));
                    }
                }
                // Defer all model-state mutations until training succeeds.
                classes
            }
            Some(known) => {
                if num_attributes != self.num_attributes {
                    return Err(Failed::fit(&format!(
                        "Number of features of X ({num_attributes}) doesn't match number of features of training data ({}).",
                        self.num_attributes
                    )));
                }
                for i in 0..y_nrows {
                    let yc = y.get(i);
                    if !known.iter().any(|c| c == yc) {
                        return Err(Failed::fit("y contains unknown class label"));
                    }
                }
                known.clone()
            }
        };

        let k = classes.len();
        let mut yi: Vec<usize> = vec![0; y_nrows];
        for (i, yi_i) in yi.iter_mut().enumerate().take(y_nrows) {
            let yc = y.get(i);
            *yi_i = classes
                .iter()
                .position(|c| yc == c)
                .ok_or_else(|| Failed::fit("Failed to map class label"))?;
        }

        let n_classes_out = if k == 2 { 1 } else { k };
        let mut w: Vec<TX> = match &self.coefficients {
            Some(coeffs) => coeffs.iterator(0).copied().collect(),
            None => vec![TX::zero(); n_classes_out * num_attributes],
        };
        let mut b: Vec<TX> = match &self.intercept {
            Some(intercept) => intercept.iterator(0).copied().collect(),
            None => vec![TX::zero(); n_classes_out],
        };
        if w.len() != n_classes_out * num_attributes {
            return Err(Failed::fit(
                "coefficients shape does not match model metadata",
            ));
        }
        if b.len() != n_classes_out {
            return Err(Failed::fit("intercept shape does not match model metadata"));
        }

        let mut rng = get_rng_impl(parameters.seed);
        let mut indices: Vec<usize> = (0..x_nrows).collect();
        let mut prev_loss = TX::infinity();
        let mut scores = vec![TX::zero(); k];

        for epoch in 0..epochs {
            indices.shuffle(&mut rng);
            for &idx in &indices {
                Self::sgd_step(
                    x,
                    idx,
                    yi[idx],
                    k,
                    num_attributes,
                    &parameters,
                    &mut w,
                    &mut b,
                    &mut scores,
                );
            }

            if parameters.tol > TX::zero() {
                let loss = Self::epoch_loss(x, &yi, k, num_attributes, &parameters, &w, &b);
                let change = (prev_loss - loss).abs();
                if epoch > 0 && change <= parameters.tol {
                    break;
                }
                prev_loss = loss;
            }
        }

        if w.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
            return Err(Failed::fit("The fitted weights are not finite"));
        }

        self.coefficients = Some(X::from_iterator(
            w.into_iter(),
            n_classes_out,
            num_attributes,
            0,
        ));
        self.intercept = Some(X::from_iterator(b.into_iter(), n_classes_out, 1, 0));
        self.num_attributes = num_attributes;
        self.num_classes = k;
        self.classes = Some(classes);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sgd_step(
        x: &X,
        row: usize,
        y_idx: usize,
        n_classes: usize,
        n_features: usize,
        parameters: &SGDClassifierParameters<TX>,
        w: &mut [TX],
        b: &mut [TX],
        scores: &mut Vec<TX>,
    ) {
        let lr = parameters.learning_rate;
        let alpha = parameters.alpha;
        if n_classes == 2 {
            let score = Self::dot_row(x, row, 0, n_features, w) + b[0];
            match parameters.loss {
                SGDLoss::LogLoss => {
                    let y = if y_idx == 1 { TX::one() } else { TX::zero() };
                    let p = RealNumber::sigmoid(score);
                    let d = p - y;
                    Self::apply_update(
                        x,
                        row,
                        0,
                        n_features,
                        lr,
                        alpha,
                        d,
                        w,
                        b,
                        parameters.fit_intercept,
                    );
                }
                SGDLoss::Hinge => {
                    let y = if y_idx == 1 { TX::one() } else { -TX::one() };
                    let margin = y * score;
                    if margin < TX::one() {
                        // dL/dscore = -y, so gradient contribution is -y*x
                        Self::apply_update(
                            x,
                            row,
                            0,
                            n_features,
                            lr,
                            alpha,
                            -y,
                            w,
                            b,
                            parameters.fit_intercept,
                        );
                    } else {
                        // only regularization
                        Self::apply_regularization(0, n_features, lr, alpha, w);
                    }
                }
            }
        } else {
            // multiclass
            match parameters.loss {
                SGDLoss::LogLoss => {
                    for score_c in scores.iter_mut().take(n_classes) {
                        *score_c = TX::zero();
                    }
                    for (c, score_c) in scores.iter_mut().enumerate().take(n_classes) {
                        *score_c = Self::dot_row(x, row, c, n_features, w) + b[c];
                    }
                    scores.softmax_mut();
                    for (c, &score_c) in scores.iter().enumerate().take(n_classes) {
                        let indicator = if y_idx == c { TX::one() } else { TX::zero() };
                        let d = score_c - indicator;
                        Self::apply_update(
                            x,
                            row,
                            c,
                            n_features,
                            lr,
                            alpha,
                            d,
                            w,
                            b,
                            parameters.fit_intercept,
                        );
                    }
                }
                SGDLoss::Hinge => {
                    // One-vs-rest hinge
                    for c in 0..n_classes {
                        let score = Self::dot_row(x, row, c, n_features, w) + b[c];
                        let y = if y_idx == c { TX::one() } else { -TX::one() };
                        let margin = y * score;
                        if margin < TX::one() {
                            Self::apply_update(
                                x,
                                row,
                                c,
                                n_features,
                                lr,
                                alpha,
                                -y,
                                w,
                                b,
                                parameters.fit_intercept,
                            );
                        } else {
                            Self::apply_regularization(c, n_features, lr, alpha, w);
                        }
                    }
                }
            }
        }
    }

    fn dot_row(x: &X, row: usize, class_idx: usize, n_features: usize, w: &[TX]) -> TX {
        let mut sum = TX::zero();
        let offset = class_idx * n_features;
        for j in 0..n_features {
            sum += *x.get((row, j)) * w[offset + j];
        }
        sum
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_update(
        x: &X,
        row: usize,
        class_idx: usize,
        n_features: usize,
        lr: TX,
        alpha: TX,
        d: TX,
        w: &mut [TX],
        b: &mut [TX],
        fit_intercept: bool,
    ) {
        let offset = class_idx * n_features;
        for j in 0..n_features {
            let grad = d * *x.get((row, j)) + alpha * w[offset + j];
            w[offset + j] -= lr * grad;
        }
        if fit_intercept {
            b[class_idx] -= lr * d;
        }
    }

    fn apply_regularization(class_idx: usize, n_features: usize, lr: TX, alpha: TX, w: &mut [TX]) {
        if alpha <= TX::zero() {
            return;
        }
        let offset = class_idx * n_features;
        for j in 0..n_features {
            w[offset + j] -= lr * alpha * w[offset + j];
        }
    }

    fn epoch_loss(
        x: &X,
        y_idx: &[usize],
        n_classes: usize,
        n_features: usize,
        parameters: &SGDClassifierParameters<TX>,
        w: &[TX],
        b: &[TX],
    ) -> TX {
        let n = y_idx.len();
        let n_as_t = TX::from_usize(n).unwrap();
        let mut loss = TX::zero();
        for (i, &yi) in y_idx.iter().enumerate().take(n) {
            match parameters.loss {
                SGDLoss::LogLoss => {
                    if n_classes == 2 {
                        let score = Self::dot_row(x, i, 0, n_features, w) + b[0];
                        let yy = if yi == 1 { TX::one() } else { TX::zero() };
                        // log(1+exp(score)) - y*score
                        loss += RealNumber::ln_1pe(score) - yy * score;
                    } else {
                        let mut scores = vec![TX::zero(); n_classes];
                        for (c, score_c) in scores.iter_mut().enumerate().take(n_classes) {
                            *score_c = Self::dot_row(x, i, c, n_features, w) + b[c];
                        }
                        // stable softmax log loss: log(sum exp(scores)) - score_y
                        let max_score = scores
                            .iter()
                            .copied()
                            .fold(TX::neg_infinity(), |a, b| if a > b { a } else { b });
                        let mut sum_exp = TX::zero();
                        for &s in &scores {
                            sum_exp += (s - max_score).exp();
                        }
                        loss += max_score + sum_exp.ln() - scores[yi];
                    }
                }
                SGDLoss::Hinge => {
                    if n_classes == 2 {
                        let score = Self::dot_row(x, i, 0, n_features, w) + b[0];
                        let y = if yi == 1 { TX::one() } else { -TX::one() };
                        let margin = TX::one() - y * score;
                        if margin > TX::zero() {
                            loss += margin;
                        }
                    } else {
                        for (c, &b_c) in b.iter().enumerate().take(n_classes) {
                            let score = Self::dot_row(x, i, c, n_features, w) + b_c;
                            let y = if yi == c { TX::one() } else { -TX::one() };
                            let margin = TX::one() - y * score;
                            if margin > TX::zero() {
                                loss += margin;
                            }
                        }
                    }
                }
            }
        }
        loss /= n_as_t;

        if parameters.alpha > TX::zero() {
            let mut reg = TX::zero();
            let n_out = if n_classes == 2 { 1 } else { n_classes };
            for c in 0..n_out {
                let offset = c * n_features;
                for j in 0..n_features {
                    let ww = w[offset + j];
                    reg += ww * ww;
                }
            }
            loss += TX::from_f64(0.5).unwrap() * parameters.alpha * reg;
        }
        loss
    }

    /// Predict class labels for samples in `x`.
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict(&self, x: &X) -> Result<Y, Failed> {
        match (&self.coefficients, &self.intercept, &self.classes) {
            (Some(coefficients), Some(intercept), Some(classes)) => {
                let (n, p) = x.shape();
                if p != self.num_attributes {
                    return Err(Failed::predict(&format!(
                        "Number of features of X ({p}) doesn't match number of features of training data ({}).",
                        self.num_attributes
                    )));
                }
                let mut result = Y::zeros(n);
                if self.num_classes == 2 {
                    let y_hat = x.ab(false, coefficients, true);
                    let b0 = *intercept.get((0, 0));
                    for (i, y_hat_i) in y_hat.iterator(0).enumerate().take(n) {
                        let cls_idx = usize::from(*y_hat_i + b0 > TX::zero());
                        result.set(i, classes[cls_idx]);
                    }
                } else {
                    let mut y_hat = x.matmul(&coefficients.transpose());
                    for r in 0..n {
                        for c in 0..self.num_classes {
                            y_hat.set((r, c), *y_hat.get((r, c)) + *intercept.get((c, 0)));
                        }
                    }
                    let class_idxs = y_hat.argmax(1);
                    for (i, class_i) in class_idxs.iter().enumerate().take(n) {
                        result.set(i, classes[*class_i]);
                    }
                }
                Ok(result)
            }
            _ => Err(Failed::predict(
                "'fit' should be called before calling 'predict'",
            )),
        }
    }

    /// Get regression coefficients.
    pub fn coefficients(&self) -> &X {
        self.coefficients.as_ref().unwrap()
    }

    /// Get intercept values.
    pub fn intercept(&self) -> &X {
        self.intercept.as_ref().unwrap()
    }

    /// Get known class labels.
    pub fn classes(&self) -> &Vec<TY> {
        self.classes.as_ref().unwrap()
    }

    /// Continue training on a new batch of data (incremental learning).
    ///
    /// If the model was not fitted before, classes are inferred from `y`.
    /// If the model was fitted before, `y` must contain only known classes.
    pub fn partial_fit(
        &mut self,
        x: &X,
        y: &Y,
        parameters: SGDClassifierParameters<TX>,
    ) -> Result<(), Failed> {
        // `partial_fit` makes a single pass over the supplied batch.
        self.train(x, y, parameters, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::basic::arrays::Array;
    use crate::linalg::basic::matrix::DenseMatrix;

    fn binary_data() -> (DenseMatrix<f64>, Vec<i32>) {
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

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_predict_binary() {
        let (x, y) = binary_data();
        let clf = SGDClassifier::fit(
            &x,
            &y,
            SGDClassifierParameters::default()
                .with_alpha(0.001)
                .with_learning_rate(0.05)
                .with_max_iter(300)
                .with_seed(42),
        )
        .unwrap();
        let y_hat = clf.predict(&x).unwrap();
        let correct = y.iter().zip(y_hat.iter()).filter(|(a, b)| a == b).count();
        assert!(correct >= 19);
        assert_eq!(clf.classes(), &vec![0, 1]);
        assert_eq!(clf.coefficients().shape(), (1, 4));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn partial_fit_updates_model() {
        let (x, y) = binary_data();
        let mut clf = SGDClassifier::fit(
            &x,
            &y,
            SGDClassifierParameters::default()
                .with_alpha(0.001)
                .with_learning_rate(0.05)
                .with_max_iter(50)
                .with_seed(7),
        )
        .unwrap();
        let y_hat1 = clf.predict(&x).unwrap();
        let correct1 = y.iter().zip(y_hat1.iter()).filter(|(a, b)| a == b).count();
        clf.partial_fit(
            &x,
            &y,
            SGDClassifierParameters::default()
                .with_alpha(0.001)
                .with_learning_rate(0.05)
                .with_max_iter(200)
                .with_seed(7),
        )
        .unwrap();
        let y_hat2 = clf.predict(&x).unwrap();
        let correct2 = y.iter().zip(y_hat2.iter()).filter(|(a, b)| a == b).count();
        assert!(correct1 >= 10);
        assert!(correct2 >= correct1);
    }

    #[test]
    fn search_parameters() {
        let parameters = SGDClassifierSearchParameters {
            alpha: vec![0.0, 0.1],
            max_iter: vec![10, 100],
            ..Default::default()
        };
        let items: Vec<_> = parameters.into_iter().collect();
        assert_eq!(items.len(), 4);
        assert_eq!(items[0].alpha, 0.0);
        assert_eq!(items[0].max_iter, 10);
        assert_eq!(items[1].alpha, 0.0);
        assert_eq!(items[1].max_iter, 100);
        assert_eq!(items[2].alpha, 0.1);
        assert_eq!(items[2].max_iter, 10);
        assert_eq!(items[3].alpha, 0.1);
        assert_eq!(items[3].max_iter, 100);
    }
}
