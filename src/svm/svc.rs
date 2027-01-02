//! # Support Vector Classifier.
//!
//! Support Vector Classifier (SVC) is a binary classifier that uses an optimal hyperplane to separate the points in the input variable space by their class.
//!
//! During training, SVC chooses a Maximal-Margin hyperplane that can separate all training instances with the largest margin.
//! The margin is calculated as the perpendicular distance from the boundary to only the closest points. Hence, only these points are relevant in defining
//! the hyperplane and in the construction of the classifier. These points are called the support vectors.
//!
//! While SVC selects a hyperplane with the largest margin it allows some points in the training data to violate the separating boundary.
//! The parameter `C` > 0 gives you control over how SVC will handle violating points. The bigger the value of this parameter the more we penalize the algorithm
//! for incorrectly classified points. In other words, setting this parameter to a small value will result in a classifier that allows for a big number
//! of misclassified samples. Mathematically, SVC optimization problem can be defined as:
//!
//! \\[\underset{w, \zeta}{minimize} \space \space \frac{1}{2} \lVert \vec{w} \rVert^2 + C\sum_{i=1}^m \zeta_i \\]
//!
//! subject to:
//!
//! \\[y_i(\langle\vec{w}, \vec{x}_i \rangle + b) \geq 1 - \zeta_i \\]
//! \\[\zeta_i \geq 0 for \space any \space i = 1, ... , m\\]
//!
//! Where \\( m \\) is a number of training samples, \\( y_i \\) is a label value (either 1 or -1) and \\(\langle\vec{w}, \vec{x}_i \rangle + b\\) is a decision boundary.
//!
//! To solve this optimization problem, `smartcore` uses [LASVM](https://leon.bottou.org/projects/lasvm).
//! The optimizer first makes a number of passes through the training examples, which you can choose with the `epoch` parameter of the classifier.
//! Then it continues until the solution is optimal within `tol`, for all training examples.
//!
//! The number of optimization steps in a pass has a limit, so that training always ends. If the optimizer reaches the limit, the model is an approximation that can break `tol`, and `epoch` can change it.
//! This can occur when the features have large values and the kernel is linear or polynomial, or when `C` is large. Scale the features in this case, for example with
//! [`StandardScaler`](crate::preprocessing::numerical::StandardScaler). This also makes training faster.
//!
//! Example:
//!
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::svm::Kernels;
//! use smartcore::svm::svc::{SVC, SVCParameters};
//!
//! // Iris dataset
//! let x = DenseMatrix::from_2d_array(&[
//!            &[5.1, 3.5, 1.4, 0.2],
//!            &[4.9, 3.0, 1.4, 0.2],
//!            &[4.7, 3.2, 1.3, 0.2],
//!            &[4.6, 3.1, 1.5, 0.2],
//!            &[5.0, 3.6, 1.4, 0.2],
//!            &[5.4, 3.9, 1.7, 0.4],
//!            &[4.6, 3.4, 1.4, 0.3],
//!            &[5.0, 3.4, 1.5, 0.2],
//!            &[4.4, 2.9, 1.4, 0.2],
//!            &[4.9, 3.1, 1.5, 0.1],
//!            &[7.0, 3.2, 4.7, 1.4],
//!            &[6.4, 3.2, 4.5, 1.5],
//!            &[6.9, 3.1, 4.9, 1.5],
//!            &[5.5, 2.3, 4.0, 1.3],
//!            &[6.5, 2.8, 4.6, 1.5],
//!            &[5.7, 2.8, 4.5, 1.3],
//!            &[6.3, 3.3, 4.7, 1.6],
//!            &[4.9, 2.4, 3.3, 1.0],
//!            &[6.6, 2.9, 4.6, 1.3],
//!            &[5.2, 2.7, 3.9, 1.4],
//!         ]).unwrap();
//! let y = vec![ -1, -1, -1, -1, -1, -1, -1, -1,
//!            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
//!
//! let knl = Kernels::linear();
//! let parameters = &SVCParameters::default().with_c(200.0).with_kernel(knl);
//! let svc = SVC::fit(&x, &y, parameters).unwrap();
//!
//! let y_hat = svc.predict(&x).unwrap();
//!
//! ```
//!
//! ## References:
//!
//! * ["Support Vector Machines", Kowalczyk A., 2017](https://www.svm-tutorial.com/2017/10/support-vector-machines-succinctly-released/)
//! * ["Fast Kernel Classifiers with Online and Active Learning", Bordes A., Ertekin S., Weston J., Bottou L., 2005](https://www.jmlr.org/papers/volume6/bordes05a/bordes05a.pdf)
//!
//! <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
//! <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

use core::cmp::Reverse;
use core::fmt::Debug;
use core::marker::PhantomData;
use std::collections::HashMap;

use rand::seq::SliceRandom;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::api::{PredictorBorrow, SupervisedEstimatorBorrow};
use crate::error::{Failed, FailedError};
use crate::linalg::basic::arrays::{Array, Array1, Array2, MutArray};
use crate::numbers::basenum::Number;
use crate::numbers::realnum::RealNumber;
use crate::rand_custom::get_rng_impl;
use crate::svm::{Kernel, Kernels, check_features};

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
/// Configuration for a multi-class Support Vector Machine (SVM) classifier.
/// This struct holds the indices of the data points relevant to a specific binary
/// classification problem within a multi-class context, and the two classes
/// being discriminated.
struct MultiClassConfig<TY: Number + Ord> {
    /// The indices of the data points from the original dataset that belong to the two `classes`.
    indices: Vec<usize>,
    /// A tuple representing the two classes that this configuration is designed to distinguish.
    classes: (TY, TY),
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    SupervisedEstimatorBorrow<'a, X, Y, SVCParameters<TX, TY, X, Y>>
    for MultiClassSVC<'a, TX, TY, X, Y>
{
    /// Creates a new, empty `MultiClassSVC` instance.
    fn new() -> Self {
        Self {
            classifiers: Option::None,
        }
    }

    /// Fits the `MultiClassSVC` model to the provided data and parameters.
    ///
    /// This method delegates the fitting process to the inherent `MultiClassSVC::fit` method.
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array).
    /// * `y` - A reference to the target labels (1D array).
    /// * `parameters` - A reference to the `SVCParameters` controlling the SVM training.
    ///
    /// # Returns
    /// A `Result` indicating success (`Self`) or failure (`Failed`).
    fn fit(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
    ) -> Result<Self, Failed> {
        MultiClassSVC::fit(x, y, parameters)
    }
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    PredictorBorrow<'a, X, TX> for MultiClassSVC<'a, TX, TY, X, Y>
{
    /// Predicts the class labels for new data points.
    ///
    /// This method delegates the prediction process to the inherent `MultiClassSVC::predict` method.
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array) for which to make predictions.
    ///
    /// # Returns
    /// A `Result` containing a `Vec` of predicted class labels (`TX`) or a `Failed` error.
    fn predict(&self, x: &'a X) -> Result<Vec<TX>, Failed> {
        self.predict(x)
    }
}

/// A multi-class Support Vector Machine (SVM) classifier.
///
/// This struct implements a multi-class SVM using the "one-vs-one" strategy,
/// where a separate binary SVC classifier is trained for every pair of classes.
///
/// # Type Parameters
/// * `'a` - Lifetime parameter for borrowed data.
/// * `TX` - The numeric type of the input features (must implement `Number` and `RealNumber`).
/// * `TY` - The numeric type of the target labels (must implement `Number` and `Ord`).
/// * `X` - The type representing the 2D array of input features (e.g., a matrix).
/// * `Y` - The type representing the 1D array of target labels (e.g., a vector).
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MultiClassSVC<
    'a,
    TX: Number + RealNumber,
    TY: Number + Ord,
    X: Array2<TX>,
    Y: Array1<TY>,
> {
    /// An optional vector of binary `SVC` classifiers.
    classifiers: Option<Vec<SVC<'a, TX, TY, X, Y>>>,
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    MultiClassSVC<'a, TX, TY, X, Y>
{
    /// Fits the `MultiClassSVC` model to the provided data using a one-vs-one strategy.
    ///
    /// This method identifies all unique classes in the target labels `y` and then
    /// trains a binary `SVC` for every unique pair of classes. For each pair, it
    /// extracts the relevant data points and their labels, and then trains a
    /// specialized `SVC` for that binary classification task.
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array).
    /// * `y` - A reference to the target labels (1D array).
    /// * `parameters` - A reference to the `SVCParameters` controlling the SVM training for each individual binary classifier.
    ///
    ///
    /// # Returns
    /// A `Result` indicating success (`MultiClassSVC`) or failure (`Failed`).
    pub fn fit(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
    ) -> Result<MultiClassSVC<'a, TX, TY, X, Y>, Failed> {
        let unique_classes = y.unique();
        let mut classifiers = Vec::new();
        // Iterate through all unique pairs of classes (one-vs-one strategy)
        for i in 0..unique_classes.len() {
            for j in i..unique_classes.len() {
                if i == j {
                    continue;
                }
                let class0 = unique_classes[j];
                let class1 = unique_classes[i];

                let mut indices = Vec::new();
                // Collect indices of data points belonging to the current pair of classes
                for (index, v) in y.iterator(0).enumerate() {
                    if *v == class0 || *v == class1 {
                        indices.push(index)
                    }
                }
                let classes = (class0, class1);
                let multiclass_config = MultiClassConfig { classes, indices };
                // Fit a binary SVC for the current pair of classes
                let svc = SVC::multiclass_fit(x, y, parameters, multiclass_config)?;
                classifiers.push(svc);
            }
        }
        Ok(Self {
            classifiers: Some(classifiers),
        })
    }

    /// Predicts the class labels for new data points using the trained multi-class SVM.
    ///
    /// This method uses a "voting" scheme (majority vote) among all the binary
    /// classifiers to determine the final prediction for each data point.
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array) for which to make predictions.
    ///
    /// # Returns
    /// A `Result` containing a `Vec` of predicted class labels (`TX`) or a `Failed` error.
    ///
    pub fn predict(&self, x: &X) -> Result<Vec<TX>, Failed> {
        match &self.classifiers {
            Some(classifiers) => {
                // Initialize a HashMap for each data point to store votes for each class
                let mut polls = vec![HashMap::new(); x.shape().0];

                // Iterate through each binary classifier
                for svc in classifiers {
                    let predictions = svc.predict(x)?; // call SVC::predict for each binary classifier

                    // For each prediction from the current binary classifier
                    for (j, prediction) in predictions.iter().enumerate() {
                        let prediction = prediction.to_i32().unwrap();
                        let poll = polls.get_mut(j).unwrap(); // Get the poll for the current data point
                        // Increment the vote for the predicted class
                        if let Some(count) = poll.get_mut(&prediction) {
                            *count += 1
                        } else {
                            poll.insert(prediction, 1);
                        }
                    }
                }

                // Determine the final prediction for each data point based on majority vote.
                // A poll stays empty when fit() ran on data with fewer than two classes.
                polls
                    .iter()
                    .map(|v| {
                        // Find the class with the maximum votes for each data point.
                        // When classes have the same number of votes, take the smallest label.
                        let (class, _) = v
                            .iter()
                            .max_by_key(|(class, count)| (**count, Reverse(**class)))
                            .ok_or_else(|| {
                                Failed::because(
                                    FailedError::PredictFailed,
                                    "MultiClassSVC must be fitted on at least two classes",
                                )
                            })?;
                        Ok(TX::from(*class).unwrap())
                    })
                    .collect()
            }
            None => Err(Failed::predict(
                "'fit' should be called before calling 'predict'",
            )),
        }
    }
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
/// SVC Parameters
#[must_use]
pub struct SVCParameters<TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>> {
    /// Number of passes through the training data before the final optimization. It has an effect
    /// on the training time. The solution is optimal within `tol` when the optimizer reaches
    /// `tol` before its step limit; then `epoch` does not change the accuracy of the solution.
    /// If the limit is reached first, the result is an approximation that can break `tol`,
    /// and it can depend on `epoch`.
    pub epoch: usize,
    /// Regularization parameter.
    pub c: TX,
    /// Tolerance for stopping criterion. The optimizer stops when no pair of training rows breaks
    /// the optimality conditions by more than this value.
    pub tol: TX,
    /// The kernel function.
    #[cfg_attr(
        all(feature = "serde", target_arch = "wasm32"),
        serde(skip_serializing, skip_deserializing)
    )]
    pub kernel: Option<Box<dyn Kernel>>,
    /// Unused parameter.
    m: PhantomData<(X, Y, TY)>,
    /// Controls the pseudo random number generation for shuffling the data for probability estimates
    seed: Option<u64>,
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "TX: Serialize, TY: Serialize, X: Serialize, Y: Serialize",
        deserialize = "TX: Deserialize<'de>, TY: Deserialize<'de>, X: Deserialize<'de>, Y: Deserialize<'de>",
    ))
)]
/// Support Vector Classifier
///
/// With the `serde` feature, a fitted model can be saved if its kernel is one of the [`Kernels`].
/// A loaded model borrows nothing, so it can be kept as `SVC<'static, ..>`.
pub struct SVC<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>> {
    classes: Option<(TY, TY)>,
    instances: Option<Vec<Vec<TX>>>,
    #[cfg_attr(feature = "serde", serde(skip))]
    parameters: Option<&'a SVCParameters<TX, TY, X, Y>>,
    w: Option<Vec<TX>>,
    b: Option<TX>,
    phantomdata: PhantomData<(X, Y)>,
    /// Saved with the model. `None` for a custom kernel, and in models saved up to 0.10.1.
    #[cfg_attr(feature = "serde", serde(default))]
    kernel: Option<Kernels>,
}

#[derive(Debug)]
struct SupportVector {
    index: usize,
    x: Vec<f64>,
    alpha: f64,
    grad: f64,
    cmin: f64,
    cmax: f64,
    k: f64,
}

/// Smallest limit for the number of steps in one pass through the data, and in the final
/// optimization. The limit is `100 * n` for more than 10,000 rows, as in LIBSVM.
const MAX_STEPS: usize = 1_000_000;

/// Returns the limit for the number of steps in one pass, for `n` rows. `100 * n` saturates,
/// because it can overflow `usize` on 32-bit targets (from 42,949,673 rows).
pub(super) fn step_budget(n: usize) -> usize {
    MAX_STEPS.max(n.saturating_mul(100))
}

/// Limit for the number of kernel values that the optimizer keeps (64 MiB).
const MAX_KERNEL_VALUES: usize = 1 << 23;

/// The kernel values of a support vector with each support vector.
struct KernelRow {
    values: Vec<f64>,
    last_step: u64,
}

struct Optimizer<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>> {
    x: &'a X,
    y: &'a Y,
    indices: Option<Vec<usize>>,
    parameters: &'a SVCParameters<TX, TY, X, Y>,
    kernel: &'a dyn Kernel,
    classes: &'a (TY, TY),
    svmin: usize,
    svmax: usize,
    gmin: f64,
    gmax: f64,
    tau: f64,
    sv: Vec<SupportVector>,
    recalculate_minmax_grad: bool,
    /// Rows of kernel values, by position in `sv`. A change of `sv` clears them.
    kernel_rows: HashMap<usize, KernelRow>,
    max_kernel_values: usize,
    /// Clock of `KernelRow::last_step`. It is not part of the step limit.
    steps: u64,
    max_steps: usize,
    /// Steps left in the current pass. `smo` takes no more steps when this is zero.
    remaining: usize,
}

impl<TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    SVCParameters<TX, TY, X, Y>
{
    /// Number of epochs.
    pub fn with_epoch(mut self, epoch: usize) -> Self {
        self.epoch = epoch;
        self
    }
    /// Regularization parameter.
    pub fn with_c(mut self, c: TX) -> Self {
        self.c = c;
        self
    }
    /// Tolerance for stopping criterion.
    pub fn with_tol(mut self, tol: TX) -> Self {
        self.tol = tol;
        self
    }

    /// The kernel function.
    pub fn with_kernel<K: Kernel + 'static>(mut self, kernel: K) -> Self {
        self.kernel = Some(Box::new(kernel));
        self
    }
    /// Seed for the pseudo random number generator.
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }
}

impl<TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>> Default
    for SVCParameters<TX, TY, X, Y>
{
    fn default() -> Self {
        SVCParameters {
            epoch: 2,
            c: TX::one(),
            tol: TX::from_f64(1e-3).unwrap(),
            kernel: Option::None,
            m: PhantomData,
            seed: Option::None,
        }
    }
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    SupervisedEstimatorBorrow<'a, X, Y, SVCParameters<TX, TY, X, Y>> for SVC<'a, TX, TY, X, Y>
{
    fn new() -> Self {
        Self {
            classes: Option::None,
            instances: Option::None,
            parameters: Option::None,
            w: Option::None,
            b: Option::None,
            phantomdata: PhantomData,
            kernel: Option::None,
        }
    }
    fn fit(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
    ) -> Result<Self, Failed> {
        SVC::fit(x, y, parameters)
    }
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    PredictorBorrow<'a, X, TX> for SVC<'a, TX, TY, X, Y>
{
    fn predict(&self, x: &'a X) -> Result<Vec<TX>, Failed> {
        self.predict(x)
    }
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX> + 'a, Y: Array1<TY> + 'a>
    SVC<'a, TX, TY, X, Y>
{
    /// Fits a binary Support Vector Classifier (SVC) to the provided data.
    ///
    /// This is the primary `fit` method for a standalone binary SVC. It expects
    /// the target labels `y` to contain exactly two unique classes. If more or
    /// fewer than two classes are found, it returns an error. It then extracts
    /// these two classes and proceeds to optimize and fit the SVC model.
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array) of the training data.
    /// * `y` - A reference to the target labels (1D array) of the training data. `y` must contain exactly two unique class labels.
    /// * `parameters` - A reference to the `SVCParameters` controlling the training process.
    ///
    /// # Returns
    /// A `Result` which is:
    /// - `Ok(SVC<'a, TX, TY, X, Y>)`: A new, fitted binary SVC instance.
    /// - `Err(Failed)`: If the number of unique classes in `y` is not exactly two, if `C` is not > 0,
    ///   if the kernel returns an error (for example, `Kernels::rbf()` without `with_gamma()`),
    ///   or if the underlying optimization fails.
    pub fn fit(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
    ) -> Result<SVC<'a, TX, TY, X, Y>, Failed> {
        let classes = y.unique();
        // Validate that there are exactly two unique classes in the target labels.
        if classes.len() != 2 {
            return Err(Failed::fit(&format!(
                "Incorrect number of classes: {}. A binary SVC requires exactly two classes.",
                classes.len()
            )));
        }
        let classes = (classes[0], classes[1]);
        Self::optimize_and_fit(x, y, parameters, classes, None)
    }

    /// Fits a binary Support Vector Classifier (SVC) specifically for multi-class scenarios.
    ///
    /// This function is intended to be called by a multi-class strategy (e.g., one-vs-one)
    /// to train individual binary SVCs. It takes a `MultiClassConfig` which specifies
    /// the two classes this SVC should discriminate and the subset of data indices
    /// relevant to these classes. It then delegates the actual optimization and fitting
    /// to `optimize_and_fit`.
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array) of the training data.
    /// * `y` - A reference to the target labels (1D array) of the training data.
    /// * `parameters` - A reference to the `SVCParameters` controlling the training process (e.g., kernel, C-value, tolerance).
    /// * `multiclass_config` - A `MultiClassConfig` struct containing:
    ///     - `classes`: A tuple `(class0, class1)` specifying the two classes this SVC should distinguish.
    ///     - `indices`: A `Vec<usize>` containing the indices of the data points in `x` and `y that belong to either `class0` or `class1`.`
    ///
    /// # Returns
    /// A `Result` which is:
    /// - `Ok(SVC<'a, TX, TY, X, Y>)`: A new, fitted binary SVC instance.
    /// - `Err(Failed)`: If the fitting process encounters an error (e.g., invalid parameters).
    fn multiclass_fit(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
        multiclass_config: MultiClassConfig<TY>,
    ) -> Result<SVC<'a, TX, TY, X, Y>, Failed> {
        let classes = multiclass_config.classes;
        let indices = multiclass_config.indices;
        Self::optimize_and_fit(x, y, parameters, classes, Some(indices))
    }

    /// Internal function to optimize and fit the Support Vector Classifier.
    ///
    /// This is the core logic for training a binary SVC. It performs several checks
    /// (e.g., kernel presence, data shape consistency) and then initializes an
    /// `Optimizer` to find the support vectors, weights (`w`), and bias (`b`).
    ///
    /// # Arguments
    /// * `x` - A reference to the input features (2D array) of the training data.
    /// * `y` - A reference to the target labels (1D array) of the training data.
    /// * `parameters` - A reference to the `SVCParameters` defining the SVM model's configuration.
    /// * `classes` - A tuple `(class0, class1)` representing the two distinct class labels that the SVC will learn to separate.
    /// * `indices` - An `Option<Vec<usize>>`. If `Some`, it contains the specific indices of data points from `x` and `y` that should be used for training this binary classifier. If `None`, all data points in `x` and `y` are considered.
    /// # Returns
    /// A `Result` which is:
    /// - `Ok(SVC<'a, TX, TY, X, Y>)`: A new `SVC` instance populated with the learned model components (support vectors, weights, bias).
    /// - `Err(Failed)`: If any of the validation checks fail (e.g., missing kernel, mismatched data shapes), or if the optimization process fails.
    fn optimize_and_fit(
        x: &'a X,
        y: &'a Y,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
        classes: (TY, TY),
        indices: Option<Vec<usize>>,
    ) -> Result<SVC<'a, TX, TY, X, Y>, Failed> {
        let (n_samples, _) = x.shape();

        // Validate that a kernel has been defined in the parameters.
        let kernel = parameters.kernel.as_deref().ok_or_else(|| {
            Failed::because(
                FailedError::ParametersError,
                "kernel should be defined at this point, please use `with_kernel()`",
            )
        })?;

        // Validate that the regularization parameter is positive.
        if parameters.c.is_nan() || parameters.c <= TX::zero() {
            return Err(Failed::because(
                FailedError::ParametersError,
                "C should be > 0",
            ));
        }

        // Validate that the number of samples in X matches the number of labels in Y.
        if n_samples != y.shape() {
            return Err(Failed::fit(
                "Number of rows of X doesn't match number of rows of Y",
            ));
        }

        let optimizer: Optimizer<'_, TX, TY, X, Y> =
            Optimizer::new(x, y, indices, parameters, kernel, &classes);

        // Perform the optimization to find the support vectors, weight vector, and bias.
        // This is where the core SVM algorithm (e.g., SMO) would run.
        let (support_vectors, weight, b) = optimizer.optimize()?;

        // Construct and return the fitted SVC model.
        Ok(SVC::<'a> {
            classes: Some(classes), // Store the two classes the SVC was trained on.
            instances: Some(support_vectors), // Store the data points that are support vectors.
            parameters: Some(parameters), // Reference to the parameters used for fitting.
            w: Some(weight),        // The learned weight vector (for linear kernels).
            b: Some(b),             // The learned bias term.
            phantomdata: PhantomData, // Placeholder for type parameters not directly stored.
            kernel: kernel.as_builtin().cloned(),
        })
    }
    /// Predicts estimated class labels from `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn predict(&self, x: &'a X) -> Result<Vec<TX>, Failed> {
        match &self.classes {
            Some(classes) => {
                let mut y_hat: Vec<TX> = self.decision_function(x)?;

                for i in 0..y_hat.len() {
                    let cls_idx = match *y_hat.get(i) > TX::zero() {
                        false => TX::from(classes.0).unwrap(),
                        true => TX::from(classes.1).unwrap(),
                    };

                    y_hat.set(i, cls_idx);
                }

                Ok(y_hat)
            }
            None => Err(Failed::predict(
                "'fit' should be called before calling 'predict'",
            )),
        }
    }

    /// Evaluates the decision function for the rows in `x`
    /// * `x` - _KxM_ data where _K_ is number of observations and _M_ is number of features.
    pub fn decision_function(&self, x: &'a X) -> Result<Vec<TX>, Failed> {
        let (Some(instances), Some(w), Some(b)) = (&self.instances, &self.w, self.b) else {
            return Err(Failed::predict(
                "'fit' should be called before calling 'decision_function'",
            ));
        };
        let kernel = self.kernel()?;
        check_features(x.shape(), instances)?;

        let (n, _) = x.shape();
        let mut y_hat = Vec::with_capacity(n);
        for i in 0..n {
            let row: Vec<_> = x
                .get_row(i)
                .iterator(0)
                .map(|e| e.to_f64().unwrap())
                .collect();
            let mut f = b;
            for (instance, &w) in instances.iter().zip(w) {
                let instance: Vec<_> = instance.iter().map(|e| e.to_f64().unwrap()).collect();
                f += w * TX::from(kernel.apply(&row, &instance)?).unwrap();
            }
            y_hat.push(f);
        }

        Ok(y_hat)
    }

    fn kernel(&self) -> Result<&dyn Kernel, Failed> {
        self.kernel
            .as_ref()
            .map(|kernel| kernel as &dyn Kernel)
            .or_else(|| self.parameters?.kernel.as_deref())
            .ok_or_else(|| Failed::predict("the model was saved without its kernel, fit it again"))
    }
}

impl<TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>> PartialEq
    for SVC<'_, TX, TY, X, Y>
{
    fn eq(&self, other: &Self) -> bool {
        if (self.b.unwrap().sub(other.b.unwrap())).abs() > TX::epsilon() * TX::two()
            || self.w.as_ref().unwrap().len() != other.w.as_ref().unwrap().len()
            || self.instances.as_ref().unwrap().len() != other.instances.as_ref().unwrap().len()
        {
            false
        } else {
            if !self
                .w
                .as_ref()
                .unwrap()
                .approximate_eq(other.w.as_ref().unwrap(), TX::epsilon())
            {
                return false;
            }
            for i in 0..self.w.as_ref().unwrap().len() {
                if (self.w.as_ref().unwrap()[i].sub(other.w.as_ref().unwrap()[i])).abs()
                    > TX::epsilon()
                {
                    return false;
                }
            }
            for i in 0..self.instances.as_ref().unwrap().len() {
                if !(self.instances.as_ref().unwrap()[i] == other.instances.as_ref().unwrap()[i]) {
                    return false;
                }
            }
            true
        }
    }
}

impl SupportVector {
    fn new(i: usize, x: Vec<f64>, y: f64, g: f64, c: f64, k_v: f64) -> SupportVector {
        let (cmin, cmax) = if y > 0f64 { (0f64, c) } else { (-c, 0f64) };
        SupportVector {
            index: i,
            x,
            grad: g,
            k: k_v,
            alpha: 0f64,
            cmin,
            cmax,
        }
    }
}

impl<'a, TX: Number + RealNumber, TY: Number + Ord, X: Array2<TX>, Y: Array1<TY>>
    Optimizer<'a, TX, TY, X, Y>
{
    fn new(
        x: &'a X,
        y: &'a Y,
        indices: Option<Vec<usize>>,
        parameters: &'a SVCParameters<TX, TY, X, Y>,
        kernel: &'a dyn Kernel,
        classes: &'a (TY, TY),
    ) -> Optimizer<'a, TX, TY, X, Y> {
        let (n, _) = x.shape();

        Optimizer {
            x,
            y,
            indices,
            parameters,
            kernel,
            classes,
            svmin: 0,
            svmax: 0,
            gmin: f64::MAX,
            gmax: f64::MIN,
            tau: 1e-12,
            sv: Vec::with_capacity(n),
            recalculate_minmax_grad: true,
            kernel_rows: HashMap::new(),
            max_kernel_values: MAX_KERNEL_VALUES,
            steps: 0,
            max_steps: step_budget(n),
            remaining: 0,
        }
    }

    fn optimize(mut self) -> Result<(Vec<Vec<TX>>, Vec<TX>, TX), Failed> {
        let (n, _) = self.x.shape();

        self.remaining = self.max_steps;
        self.initialize()?;

        let good_enough = 1000f64;

        for _ in 0..self.parameters.epoch {
            self.remaining = self.max_steps;
            for i in self.permutate(n) {
                let (x, y) = self.row(i);
                self.process(i, x, y)?;
                while self.reprocess()? && self.gmax - self.gmin >= good_enough {}
            }
        }

        self.remaining = self.max_steps;
        self.finish()?;

        let mut support_vectors: Vec<Vec<TX>> = Vec::new();
        let mut w: Vec<TX> = Vec::new();

        let b = TX::from(self.intercept()?).unwrap();

        for v in self.sv.iter().filter(|v| v.alpha != 0f64) {
            support_vectors.push(v.x.iter().map(|&e| TX::from(e).unwrap()).collect());
            w.push(TX::from(v.alpha).unwrap());
        }

        Ok((support_vectors, w, b))
    }

    fn initialize(&mut self) -> Result<(), Failed> {
        let (n, _) = self.x.shape();
        let few = 5;
        let mut cp = 0;
        let mut cn = 0;

        for i in self.permutate(n) {
            let (x, y) = self.row(i);
            if y == 1.0 && cp < few {
                if self.process(i, x, y)? {
                    cp += 1;
                }
            } else if y == -1.0 && cn < few && self.process(i, x, y)? {
                cn += 1;
            }

            if cp >= few && cn >= few {
                break;
            }
        }
        Ok(())
    }

    /// Returns a training row and its label, `1` or `-1`.
    fn row(&self, i: usize) -> (Vec<f64>, f64) {
        let x = self.x.get_row(i);
        let x = x.iterator(0).map(|e| e.to_f64().unwrap()).collect();
        let y = if *self.y.get(i) == self.classes.1 {
            1f64
        } else {
            -1f64
        };
        (x, y)
    }

    /// Returns the gradient of a training row that is not in `sv`.
    fn gradient(&self, x: &Vec<f64>, y: f64) -> Result<f64, Failed> {
        let mut g = y;
        for v in self.sv.iter().filter(|v| v.alpha != 0f64) {
            g -= v.alpha * self.kernel.apply(&v.x, x)?;
        }
        Ok(g)
    }

    /// Adds a training row to `sv`, with a weight of zero.
    fn insert(&mut self, i: usize, x: Vec<f64>, y: f64, g: f64) -> Result<(), Failed> {
        let k_v = self.kernel.apply(&x, &x)?;
        let c = self.parameters.c.to_f64().unwrap();
        self.sv.push(SupportVector::new(i, x, y, g, c, k_v));
        self.kernel_rows.clear();
        self.recalculate_minmax_grad = true;
        Ok(())
    }

    fn process(&mut self, i: usize, x: Vec<f64>, y: f64) -> Result<bool, Failed> {
        if self.sv.iter().any(|v| v.index == i) {
            return Ok(true);
        }

        let g = self.gradient(&x, y)?;

        self.find_min_max_gradient();

        if self.gmin < self.gmax && ((y > 0.0 && g < self.gmin) || (y < 0.0 && g > self.gmax)) {
            return Ok(false);
        }

        self.insert(i, x, y, g)?;

        let last = Some(self.sv.len() - 1);
        if y > 0.0 {
            self.smo(None, last)?;
        } else {
            self.smo(last, None)?;
        }

        Ok(true)
    }

    fn reprocess(&mut self) -> Result<bool, Failed> {
        let status = self.smo(None, None)?;
        self.clean();
        Ok(status)
    }

    /// Takes steps until no pair of training rows breaks the optimality
    /// conditions by more than `tol`, or until no steps are left.
    fn finish(&mut self) -> Result<(), Failed> {
        let tol = self.parameters.tol.to_f64().unwrap();

        loop {
            self.find_min_max_gradient();
            while self.gmax - self.gmin > tol && self.smo(None, None)? {}
            if !self.insert_violators(tol)? {
                return Ok(());
            }
        }
    }

    /// Adds the training rows that break the optimality conditions to `sv`.
    /// `process` and `clean` remove rows that can be necessary again after later steps.
    fn insert_violators(&mut self, tol: f64) -> Result<bool, Failed> {
        let (n, _) = self.x.shape();
        let mut candidates = self.permutate(n);
        candidates.retain(|&i| !self.sv.iter().any(|v| v.index == i));

        // two of these rows can also break the conditions together
        let (mut gmin, mut gmax) = (self.gmin, self.gmax);
        let mut rows = Vec::with_capacity(candidates.len());
        for i in candidates {
            let (x, y) = self.row(i);
            let g = self.gradient(&x, y)?;
            if y > 0.0 {
                gmax = gmax.max(g);
            } else {
                gmin = gmin.min(g);
            }
            rows.push((i, y, g));
        }
        rows.retain(|&(_, y, g)| (y > 0.0 && g - gmin > tol) || (y < 0.0 && gmax - g > tol));

        for &(i, y, g) in rows.iter() {
            let (x, _) = self.row(i);
            self.insert(i, x, y, g)?;
        }
        Ok(!rows.is_empty())
    }

    /// Returns the intercept that gives the smallest hinge loss of all the rows of this binary
    /// problem for the current weights, also the rows that are not in `sv`.
    ///
    /// The loss is convex and piecewise linear. Its slope starts at minus the number of
    /// positive rows, and it increases by one at the gradient of each row. The middle between
    /// `gmin` and `gmax` has the same loss when the optimizer reached `tol`. But when no steps
    /// were left, `gmin` and `gmax` can be far apart, and rows that `sv` does not have can
    /// move the minimum, so the gradients of all the rows are used.
    fn intercept(&self) -> Result<f64, Failed> {
        let (n, _) = self.x.shape();
        let rows = self.indices.clone().unwrap_or_else(|| (0..n).collect());
        let mut positive = 0;
        let mut grads = Vec::with_capacity(rows.len());
        for i in rows {
            let (x, y) = self.row(i);
            positive += usize::from(y > 0f64);
            grads.push(self.gradient(&x, y)?);
        }
        grads.sort_by(f64::total_cmp);
        // both classes are in the problem, so `0 < positive < grads.len()`
        Ok((grads[positive - 1] + grads[positive]) / 2f64)
    }

    fn find_min_max_gradient(&mut self) {
        if !self.recalculate_minmax_grad {
            return;
        }

        self.gmin = f64::MAX;
        self.gmax = f64::MIN;

        for i in 0..self.sv.len() {
            let v = &self.sv[i];
            let g = v.grad;
            let a = v.alpha;
            if g < self.gmin && a > v.cmin {
                self.gmin = g;
                self.svmin = i;
            }
            if g > self.gmax && a < v.cmax {
                self.gmax = g;
                self.svmax = i;
            }
        }

        self.recalculate_minmax_grad = false
    }

    fn clean(&mut self) {
        self.find_min_max_gradient();

        let gmax = self.gmax;
        let gmin = self.gmin;
        let n = self.sv.len();

        self.sv.retain(|v| {
            !(v.alpha == 0f64
                && ((v.grad >= gmax && 0f64 >= v.cmax) || (v.grad <= gmin && 0f64 <= v.cmin)))
        });

        if self.sv.len() < n {
            self.kernel_rows.clear();
            self.recalculate_minmax_grad = true;
            self.find_min_max_gradient();
        }
    }

    fn permutate(&self, n: usize) -> Vec<usize> {
        let mut rng = get_rng_impl(self.parameters.seed);
        let mut range = if let Some(indices) = self.indices.clone() {
            indices
        } else {
            (0..n).collect::<Vec<usize>>()
        };
        range.shuffle(&mut rng);
        range
    }

    /// Makes sure that `kernel_rows` has the row of the support vector `i`. If there is no space
    /// for a new row, it replaces the one with the oldest use. One step needs two rows.
    fn load_kernel_row(&mut self, i: usize) -> Result<(), Failed> {
        if let Some(row) = self.kernel_rows.get_mut(&i) {
            row.last_step = self.steps;
            return Ok(());
        }

        let rows = self.kernel_rows.len();
        if rows > 1 && (rows + 1) * self.sv.len() > self.max_kernel_values {
            let oldest = self.kernel_rows.iter().min_by_key(|(_, row)| row.last_step);
            if let Some(oldest) = oldest.map(|(&i, _)| i) {
                self.kernel_rows.remove(&oldest);
            }
        }

        let x = &self.sv[i].x;
        let values: Result<_, _> = self.sv.iter().map(|v| self.kernel.apply(x, &v.x)).collect();
        let row = KernelRow {
            values: values?,
            last_step: self.steps,
        };
        self.kernel_rows.insert(i, row);
        Ok(())
    }

    fn curvature(&self, v1: usize, v2: usize, k: f64) -> f64 {
        let curv = self.sv[v1].k + self.sv[v2].k - 2f64 * k;
        if curv <= 0f64 { self.tau } else { curv }
    }

    fn select_pair(
        &mut self,
        idx_1: Option<usize>,
        idx_2: Option<usize>,
    ) -> Result<Option<(usize, usize)>, Failed> {
        match (idx_1, idx_2) {
            (None, None) => {
                if self.gmax > -self.gmin {
                    self.select_pair(None, Some(self.svmax))
                } else {
                    self.select_pair(Some(self.svmin), None)
                }
            }
            (Some(idx_1), None) => {
                self.load_kernel_row(idx_1)?;
                let k = &self.kernel_rows[&idx_1].values;
                let mut pair = None;
                let mut best = 0f64;
                for (i, v) in self.sv.iter().enumerate() {
                    let z = v.grad - self.sv[idx_1].grad;
                    if (z > 0f64 && v.alpha < v.cmax) || (z < 0f64 && v.alpha > v.cmin) {
                        let gain = z * z / self.curvature(idx_1, i, k[i]);
                        if gain > best {
                            best = gain;
                            pair = Some((idx_1, i));
                        }
                    }
                }

                Ok(pair)
            }
            (None, Some(idx_2)) => {
                self.load_kernel_row(idx_2)?;
                let k = &self.kernel_rows[&idx_2].values;
                let mut pair = None;
                let mut best = 0f64;
                for (i, v) in self.sv.iter().enumerate() {
                    let z = self.sv[idx_2].grad - v.grad;
                    if (z > 0f64 && v.alpha > v.cmin) || (z < 0f64 && v.alpha < v.cmax) {
                        let gain = z * z / self.curvature(i, idx_2, k[i]);
                        if gain > best {
                            best = gain;
                            pair = Some((i, idx_2));
                        }
                    }
                }

                Ok(pair)
            }
            (Some(idx_1), Some(idx_2)) => Ok(Some((idx_1, idx_2))),
        }
    }

    /// Takes one step. Returns `false` if there is no step to take.
    fn smo(&mut self, idx_1: Option<usize>, idx_2: Option<usize>) -> Result<bool, Failed> {
        if self.remaining == 0 {
            return Ok(false);
        }
        self.remaining -= 1;
        self.steps += 1;

        let Some((idx_1, idx_2)) = self.select_pair(idx_1, idx_2)? else {
            return Ok(false);
        };
        self.load_kernel_row(idx_1)?;
        self.load_kernel_row(idx_2)?;

        let curv = self.curvature(idx_1, idx_2, self.kernel_rows[&idx_1].values[idx_2]);
        let mut step = (self.sv[idx_2].grad - self.sv[idx_1].grad) / curv;

        if step >= 0f64 {
            let mut ostep = self.sv[idx_1].alpha - self.sv[idx_1].cmin;
            if ostep < step {
                step = ostep;
            }
            ostep = self.sv[idx_2].cmax - self.sv[idx_2].alpha;
            if ostep < step {
                step = ostep;
            }
        } else {
            let mut ostep = self.sv[idx_2].cmin - self.sv[idx_2].alpha;
            if ostep > step {
                step = ostep;
            }
            ostep = self.sv[idx_1].alpha - self.sv[idx_1].cmax;
            if ostep > step {
                step = ostep;
            }
        }

        self.update(idx_1, idx_2, step);
        Ok(true)
    }

    fn update(&mut self, v1: usize, v2: usize, step: f64) {
        self.sv[v1].alpha -= step;
        self.sv[v2].alpha += step;

        let (k1, k2) = (&self.kernel_rows[&v1], &self.kernel_rows[&v2]);
        for (v, (k1, k2)) in self.sv.iter_mut().zip(k1.values.iter().zip(&k2.values)) {
            v.grad -= step * (k2 - k1);
        }

        self.recalculate_minmax_grad = true;
        self.find_min_max_gradient();
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use num::ToPrimitive;

    use super::*;
    use crate::linalg::basic::matrix::DenseMatrix;
    use crate::metrics::accuracy;
    use crate::svm::Kernels;

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_fit_predict() {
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

        let y: Vec<i32> = vec![
            -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];

        let knl = Kernels::linear();
        let parameters = SVCParameters::default()
            .with_c(200.0)
            .with_kernel(knl)
            .with_seed(Some(100));

        let y_hat = SVC::fit(&x, &y, &parameters)
            .and_then(|lr| lr.predict(&x))
            .unwrap();
        let acc = accuracy(&y, &(y_hat.iter().map(|e| e.to_i32().unwrap()).collect()));

        assert!(acc >= 0.9, "accuracy ({acc}) is not larger or equal to 0.9");
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_fit_decision_function() {
        let x = DenseMatrix::from_2d_array(&[&[4.0, 0.0], &[0.0, 4.0], &[8.0, 0.0], &[0.0, 8.0]])
            .unwrap();

        let x2 = DenseMatrix::from_2d_array(&[
            &[3.0, 3.0],
            &[4.0, 4.0],
            &[6.0, 6.0],
            &[10.0, 10.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
        ])
        .unwrap();

        let y: Vec<i32> = vec![-1, -1, 1, 1];

        let y_hat = SVC::fit(
            &x,
            &y,
            &SVCParameters::default()
                .with_c(200.0)
                .with_kernel(Kernels::linear()),
        )
        .and_then(|lr| lr.decision_function(&x2))
        .unwrap();

        // x can be classified by a straight line through [6.0, 0.0] and [0.0, 6.0],
        // so the score should increase as points get further away from that line
        assert!(y_hat[1] < y_hat[2]);
        assert!(y_hat[2] < y_hat[3]);

        // for negative scores the score should decrease
        assert!(y_hat[4] > y_hat[5]);

        // y_hat[0] is on the line, so its score should be close to 0
        assert!(num::Float::abs(y_hat[0]) <= 0.1);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_fit_predict_rbf() {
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

        let y: Vec<i32> = vec![
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];

        let y_hat = SVC::fit(
            &x,
            &y,
            &SVCParameters::default()
                .with_c(1.0)
                .with_kernel(Kernels::rbf().with_gamma(0.7)),
        )
        .and_then(|lr| lr.predict(&x))
        .unwrap();

        let acc = accuracy(&y, &(y_hat.iter().map(|e| e.to_i32().unwrap()).collect()));

        assert!(acc >= 0.9, "accuracy ({acc}) is not larger or equal to 0.9");
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_multiclass_fit_predict() {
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

        let y: Vec<i32> = vec![0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2];

        let knl = Kernels::linear();
        let parameters = SVCParameters::default()
            .with_c(200.0)
            .with_kernel(knl)
            .with_seed(Some(100));

        let y_hat = MultiClassSVC::fit(&x, &y, &parameters)
            .and_then(|lr| lr.predict(&x))
            .unwrap();

        let acc = accuracy(&y, &(y_hat.iter().map(|e| e.to_i32().unwrap()).collect()));

        assert!(
            acc >= 0.9,
            "Multiclass accuracy ({acc}) is not larger or equal to 0.9"
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_multiclass_predict_breaks_ties_with_the_smallest_label() {
        let x = DenseMatrix::from_2d_array(&[
            &[1., 0.],
            &[4., 2.],
            &[6., 6.],
            &[5., 2.],
            &[6., 2.],
            &[0., 1.],
        ])
        .unwrap();
        let y: Vec<i32> = vec![0, 0, 1, 1, 2, 2];
        let parameters = SVCParameters::default()
            .with_c(10.0)
            .with_epoch(20)
            .with_kernel(Kernels::linear())
            .with_seed(Some(100));
        let svc = MultiClassSVC::fit(&x, &y, &parameters).unwrap();

        // Each class gets one vote for this sample
        let sample = DenseMatrix::from_2d_array(&[&[0., 6.]]).unwrap();
        let mut votes: Vec<f64> = svc
            .classifiers
            .as_ref()
            .unwrap()
            .iter()
            .map(|c| c.predict(&sample).unwrap()[0])
            .collect();
        votes.sort_by(f64::total_cmp);
        assert_eq!(votes, vec![0., 1., 2.]);

        for _ in 0..20 {
            assert_eq!(svc.predict(&sample).unwrap(), vec![0.]);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn svc_serde() {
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

        let y: Vec<i32> = vec![
            -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];

        let knl = Kernels::rbf().with_gamma(0.7);
        let parameters = SVCParameters::default().with_kernel(knl);
        let svc = SVC::fit(&x, &y, &parameters).unwrap();

        let from_json: SVC<'_, f64, i32, _, _> =
            serde_json::from_str(&serde_json::to_string(&svc).unwrap()).unwrap();
        let from_postcard: SVC<'_, f64, i32, _, _> =
            postcard::from_bytes(&postcard::to_allocvec(&svc).unwrap()).unwrap();

        for loaded in [from_json, from_postcard] {
            assert_eq!(svc, loaded);
            assert_eq!(svc.predict(&x).unwrap(), loaded.predict(&x).unwrap());
        }

        for part in [
            "/classes",
            "/instances",
            "/w",
            "/b",
            "/kernel",
            "/kernel/RBF/gamma",
        ] {
            let mut json = serde_json::to_value(&svc).unwrap();
            json.pointer_mut(part).unwrap().take();
            let incomplete: SVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>> =
                serde_json::from_value(json).unwrap();
            assert!(incomplete.predict(&x).is_err(), "without {part}");
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn svc_multiclass_serde() {
        let x = DenseMatrix::from_2d_array(&[&[0.0], &[1.0], &[5.0], &[6.0], &[10.0], &[11.0]])
            .unwrap();
        let y = vec![0, 0, 1, 1, 2, 2];
        let parameters = SVCParameters::default().with_kernel(Kernels::rbf().with_gamma(0.7));
        let svc = MultiClassSVC::fit(&x, &y, &parameters).unwrap();

        let loaded: MultiClassSVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>> =
            postcard::from_bytes(&postcard::to_allocvec(&svc).unwrap()).unwrap();

        assert_eq!(loaded.predict(&x).unwrap(), [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]);
    }

    /// The linear kernel, but it fails after `calls` calls.
    #[derive(Debug)]
    #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
    struct CustomKernel {
        calls: Cell<usize>,
    }

    #[cfg_attr(all(feature = "serde", not(target_arch = "wasm32")), typetag::serde)]
    impl Kernel for CustomKernel {
        fn apply(&self, x_i: &Vec<f64>, x_j: &Vec<f64>) -> Result<f64, Failed> {
            let calls = self.calls.get().checked_sub(1);
            self.calls
                .set(calls.ok_or_else(|| Failed::fit("no calls left"))?);
            Kernels::Linear.apply(x_i, x_j)
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_custom_kernel_can_fail_at_any_call() {
        let x = DenseMatrix::from_2d_array(&[&[0.0], &[1.0], &[4.0], &[5.0]]).unwrap();
        let y = vec![-1, -1, 1, 1];

        for calls in (0..).map(Cell::new) {
            let parameters = SVCParameters::default()
                .with_kernel(CustomKernel { calls })
                .with_seed(Some(1));
            match SVC::fit(&x, &y, &parameters).and_then(|svc| svc.predict(&x)) {
                Err(error) => assert_eq!(error, Failed::fit("no calls left")),
                Ok(y_hat) => {
                    assert_eq!(y_hat, [-1.0, -1.0, 1.0, 1.0]);
                    break;
                }
            }
        }
    }

    /// Returns the training rows and labels of two groups that overlap.
    fn overlapping_groups() -> (DenseMatrix<f64>, Vec<i32>) {
        let mut state = 7u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(state >> 8) / f64::from(1u32 << 24)
        };
        let y: Vec<i32> = (0..80).map(|i| i % 2).collect();
        let rows: Vec<Vec<f64>> = y
            .iter()
            .map(|&label| (0..3).map(|_| f64::from(label) + 3.0 * random()).collect())
            .collect();
        (DenseMatrix::from_2d_vec(&rows).unwrap(), y)
    }

    /// Checks the optimality conditions for each training row: the margin `y * f(x)` is at least 1
    /// for a weight of 0, at most 1 for a weight of `C`, and 1 for the weights between them.
    fn assert_optimal<T: Number + RealNumber>(
        x: &DenseMatrix<T>,
        y: &Vec<i32>,
        parameters: &SVCParameters<T, i32, DenseMatrix<T>, Vec<i32>>,
        tol: f64,
    ) {
        let svc = SVC::fit(x, y, parameters).unwrap();
        let scores = svc.decision_function(x).unwrap();
        let instances = svc.instances.as_ref().unwrap();
        let (_, positive) = svc.classes.unwrap();
        let c = parameters.c.to_f64().unwrap();

        for (i, score) in scores.iter().enumerate() {
            let row: Vec<T> = x.get_row(i).iterator(0).copied().collect();
            let weight = instances
                .iter()
                .position(|v| *v == row)
                .map_or(0.0, |j| svc.w.as_ref().unwrap()[j].to_f64().unwrap().abs());
            let label = if y[i] == positive { 1.0 } else { -1.0 };
            let margin = label * score.to_f64().unwrap();

            // A weight can be one rounding step away from its bounds
            if weight < c * (1.0 - 1e-9) {
                assert!(margin >= 1.0 - tol, "C = {c}, row {i}: {margin}");
            }
            if weight > c * 1e-9 {
                assert!(margin <= 1.0 + tol, "C = {c}, row {i}: {margin}");
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_fit_is_optimal_for_all_training_rows() {
        let (x, y) = overlapping_groups();

        for c in [1e-4, 1.0, 100.0] {
            for kernel in [Kernels::linear(), Kernels::rbf().with_gamma(0.3)] {
                for epoch in [0, 2] {
                    let parameters = SVCParameters::default()
                        .with_c(c)
                        .with_epoch(epoch)
                        .with_kernel(kernel.clone())
                        .with_seed(Some(1));
                    assert_optimal(&x, &y, &parameters, 1.001e-3);
                }
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn svc_fit_is_optimal_for_f32() {
        let (x, y) = overlapping_groups();
        let x = DenseMatrix::from_iterator(x.iterator(0).map(|&v| v as f32), 80, 3, 0);

        for c in [1e-4, 1.0, 100.0] {
            let parameters = SVCParameters::default()
                .with_c(c)
                .with_kernel(Kernels::linear())
                .with_seed(Some(1));
            assert_optimal(&x, &y, &parameters, 2e-3);
        }
    }

    /// Reported in #157. The features are not scaled, so the optimizer reaches its step limit.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "datasets")]
    fn svc_fit_predict_breast_cancer() {
        let dataset = crate::dataset::breast_cancer::load_dataset();
        let x = DenseMatrix::from_iterator(
            dataset.data.iter().map(|&v| f64::from(v)),
            dataset.num_samples,
            dataset.num_features,
            0,
        );
        let y: Vec<i32> = dataset.target.iter().map(|&v| v as i32).collect();

        let parameters = SVCParameters::default()
            .with_c(10.0)
            .with_kernel(Kernels::linear())
            .with_seed(Some(1));
        let y_hat = SVC::fit(&x, &y, &parameters)
            .and_then(|svc| svc.predict(&x))
            .unwrap();
        let acc = accuracy(&y, &y_hat.iter().map(|&v| v as i32).collect());

        assert!(acc >= 0.9, "accuracy ({acc}) is not larger or equal to 0.9");
    }

    /// With `tol = 2` the optimizer leaves out rows that are still off by up to `tol`, so the
    /// rows of `sv` alone give another intercept than all the rows. With `tol = 0` it
    /// cannot stop before the limit.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn optimizer_stops_at_the_step_limit() {
        let (x, y) = overlapping_groups();
        let kernel = Kernels::linear();
        let mut sv_alone_is_worse = false;

        for tol in [0.0, 2.0] {
            let parameters = SVCParameters::default()
                .with_c(100.0)
                .with_tol(tol)
                .with_seed(Some(1));

            for max_steps in [0, 1, 5, 100, 1000] {
                let mut optimizer = Optimizer::new(&x, &y, None, &parameters, &kernel, &(0, 1));
                optimizer.remaining = max_steps;
                optimizer.initialize().unwrap();
                optimizer.finish().unwrap();
                if tol == 0.0 {
                    assert_eq!(optimizer.remaining, 0);
                    assert_eq!(optimizer.steps, max_steps as u64);
                }

                // All the 80 training rows, also those that the optimizer discarded
                let rows: Vec<(f64, f64)> = (0..80)
                    .map(|i| {
                        let (xi, yi) = optimizer.row(i);
                        (yi, optimizer.gradient(&xi, yi).unwrap())
                    })
                    .collect();
                let loss =
                    |b: f64| -> f64 { rows.iter().map(|&(y, g)| (y * (g - b)).max(0.0)).sum() };

                // No other intercept has a smaller loss over all the rows
                let best = loss(optimizer.intercept().unwrap());
                for &(_, g) in rows.iter() {
                    assert!(best <= loss(g) + 1e-9, "tol {tol}, {max_steps} steps");
                }

                // The intercept from `sv` alone
                let positive = optimizer.sv.iter().filter(|v| v.cmax > 0f64).count();
                let mut grads: Vec<f64> = optimizer.sv.iter().map(|v| v.grad).collect();
                grads.sort_by(f64::total_cmp);
                let from_sv = (grads[positive - 1] + grads[positive]) / 2.0;
                sv_alone_is_worse |= loss(from_sv) > best + 1e-6;
            }
        }
        assert!(sv_alone_is_worse);
    }

    /// Reported in #703: the budget must not overflow `usize` on 32-bit targets.
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn step_budget_does_not_overflow_near_the_integer_limits() {
        // the exact value in `u128`, saturated to the width of `usize`
        let expected = |n: usize| {
            let exact = (n as u128 * 100).min(usize::MAX as u128);
            exact.max(MAX_STEPS as u128) as usize
        };
        let limits = [
            0,
            1,
            10_000,
            10_001,
            42_949_672,
            42_949_673,
            u32::MAX as usize,
            usize::MAX / 100,
            usize::MAX / 100 + 1,
            usize::MAX,
        ];
        for n in limits {
            assert_eq!(step_budget(n), expected(n), "{n} rows");
        }
        assert_eq!(step_budget(usize::MAX), usize::MAX);
        assert_eq!(step_budget(0), MAX_STEPS);
        // 100 * n is exact when it fits, as in LIBSVM
        assert_eq!(step_budget(20_000), 2_000_000);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn optimizer_gives_the_same_result_with_less_memory() {
        let (x, y) = overlapping_groups();
        let parameters = SVCParameters::default().with_c(10.0).with_seed(Some(1));
        let kernel = Kernels::rbf().with_gamma(0.3);

        let optimize = |max_kernel_values| {
            let mut optimizer = Optimizer::new(&x, &y, None, &parameters, &kernel, &(0, 1));
            optimizer.max_kernel_values = max_kernel_values;
            optimizer.optimize().unwrap()
        };

        assert_eq!(optimize(0), optimize(MAX_KERNEL_VALUES));
        assert_eq!(optimize(1000), optimize(MAX_KERNEL_VALUES));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn predict_without_fit_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let svc: SVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>> = SVC::new();
        let yhat = svc.predict(&x);
        assert!(yhat.is_err());
        let msg = "'fit' should be called before calling 'predict'";
        assert_eq!(yhat.err(), Some(Failed::predict(msg)));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn multiclass_predict_without_fit_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let svc: MultiClassSVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>> = MultiClassSVC::new();
        let yhat = svc.predict(&x);
        assert!(yhat.is_err());
        let msg = "'fit' should be called before calling 'predict'";
        assert_eq!(yhat.err(), Some(Failed::predict(msg)));
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn decision_function_without_fit_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0f64]]).expect("Construction of x should work");
        let svc: SVC<'_, f64, i32, DenseMatrix<f64>, Vec<i32>> = SVC::new();
        let dec_fn = svc.decision_function(&x);
        assert!(dec_fn.is_err());
        let msg = "'fit' should be called before calling 'decision_function'";
        assert_eq!(dec_fn.err(), Some(Failed::predict(msg)));
    }

    /// A training row keeps every feature, even when there are more features
    /// than rows: the support vectors used to be cut to the row count, and
    /// predicting on a full-width row then panicked with "Can't take dot
    /// product. Arrays have different shapes" (issue #575).
    #[test]
    fn svc_predicts_with_more_features_than_rows() {
        let (n, m) = (8usize, 16usize);
        let mut data = vec![0.0_f64; n * m];
        let y: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { -1 } else { 1 }).collect();
        for r in 0..n {
            data[r * m + 12] = y[r] as f64;
        }
        let x = DenseMatrix::new(n, m, data, false).unwrap();
        let parameters = SVCParameters::default()
            .with_kernel(Kernels::linear())
            .with_c(100.0)
            .with_epoch(10);
        let model = SVC::fit(&x, &y, &parameters).unwrap();

        let q = DenseMatrix::new(1, m, vec![1.0_f64; m], false).unwrap();
        let y_hat = model.predict(&q).expect("predict on a 1 x 16 row");
        assert_eq!(y_hat.len(), 1);
    }

    /// With 8 rows and 16 features the informative feature is column 12.
    /// Cutting each row to its first 8 values drops it, and the classes stop
    /// being separable.
    #[test]
    fn svc_uses_features_past_the_row_count() {
        let (n, m) = (8usize, 16usize);
        let mut data = vec![0.0_f64; n * m];
        let y: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { -1 } else { 1 }).collect();
        for r in 0..n {
            data[r * m + 12] = y[r] as f64 * 2.0;
        }
        let x = DenseMatrix::new(n, m, data, false).unwrap();
        let parameters = SVCParameters::default()
            .with_kernel(Kernels::linear())
            .with_c(100.0)
            .with_epoch(10);
        let model = SVC::fit(&x, &y, &parameters).unwrap();

        let y_hat: Vec<i32> = model
            .predict(&x)
            .unwrap()
            .iter()
            .map(|e| e.to_i32().unwrap())
            .collect();
        assert_eq!(y_hat, y, "feature 12 was dropped from the support vectors");
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_kernel_parameter_not_set_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0], &[7.0, 6.0]])
            .unwrap();
        let y: Vec<i32> = vec![-1, -1, 1, 1];
        let kernels = [
            (Kernels::rbf(), "gamma not set"),
            (Kernels::polynomial(), "degree not set"),
            (Kernels::polynomial().with_gamma(0.5), "degree not set"),
            (Kernels::polynomial().with_degree(2.0), "gamma not set"),
            (Kernels::sigmoid(), "gamma not set"),
        ];
        for (kernel, msg) in kernels {
            let parameters = SVCParameters::default().with_kernel(kernel);
            let expected = Some(Failed::because(FailedError::ParametersError, msg));
            assert_eq!(SVC::fit(&x, &y, &parameters).err(), expected);
            assert_eq!(MultiClassSVC::fit(&x, &y, &parameters).err(), expected);
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn fit_with_c_not_positive_should_not_panic() {
        let x = DenseMatrix::from_2d_array(&[&[1.0, 1.0], &[2.0, 1.0], &[6.0, 6.0], &[7.0, 6.0]])
            .unwrap();
        let y: Vec<i32> = vec![-1, -1, 1, 1];
        for c in [0.0, -1.0, f64::NAN] {
            let parameters = SVCParameters::default()
                .with_c(c)
                .with_kernel(Kernels::linear());
            let expected = Some(Failed::because(
                FailedError::ParametersError,
                "C should be > 0",
            ));
            assert_eq!(SVC::fit(&x, &y, &parameters).err(), expected, "C = {c}");
            assert_eq!(MultiClassSVC::fit(&x, &y, &parameters).err(), expected);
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
        let y: Vec<i32> = vec![-1, -1, 1, 1];
        for kernel in [Kernels::linear(), Kernels::rbf().with_gamma(0.5)] {
            let parameters = SVCParameters::default().with_kernel(kernel);
            let svc = SVC::fit(&x, &y, &parameters).unwrap();
            let multiclass = MultiClassSVC::fit(&x, &y, &parameters).unwrap();
            for m in [1, 3] {
                let wrong = DenseMatrix::new(2, m, vec![1.0; 2 * m], false).unwrap();
                let expected = Some(Failed::predict(&format!(
                    "Invalid number of features: {m}, expected: 2"
                )));
                assert_eq!(svc.predict(&wrong).err(), expected);
                assert_eq!(svc.decision_function(&wrong).err(), expected);
                assert_eq!(multiclass.predict(&wrong).err(), expected);
            }
            // Without rows there is nothing to predict.
            let empty = DenseMatrix::new(0, 0, vec![], false).unwrap();
            assert_eq!(svc.predict(&empty), Ok(vec![]));
            assert_eq!(multiclass.predict(&empty), Ok(vec![]));
        }
    }
}
