# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- `metrics`, `svm`, `cluster`: the nearest neighbour, SVM and clustering models take less time, with the same results. The built-in kernels, `AgglomerativeClustering` and all distances except `Minkowski` compare rows without boxed iterators.
- `svm`: `Kernels::apply` returns an error if the two rows have different lengths. Before this change, it panicked.

### Fixed
- `svm`: `SVR::fit` can take 1,000,000 optimization steps, or `100 * n` for more than 10,000 rows, as `SVC::fit`. Before this change, the limit was 50,000, and `fit` could return a model that was far from the optimum, without an error, for example for a linear kernel with features that are not scaled. A fit that reached the old limit can take longer and give different predictions when you fit it again. A fit that reaches the new limit before `tol` is still approximate.

## [0.10.3] - 2027-01-02

### Changed
- `metrics`: `Cosine` uses plain sums again for rows of up to 10,000 columns, as before 0.10.2. Longer rows keep the compensated sums. `KNNClassifier`, `KNNRegressor` and `DBSCAN` with `Cosine` take less time than in 0.10.2. For the shorter rows, the distances are those of 0.10.1. They can differ from 0.10.2 in the last digits, so of two equally near rows, another one can be chosen.
### Fixed
- `metrics`: `Precision`, `Recall` and `F1` return the macro average when `y_true` has two classes and neither is `1`, for example `0` and `2`. Before this change, the score was always `0`, also for perfect predictions. Results for two classes that include the label `1`, and for other numbers of classes, do not change.
- `naive_bayes`: `CategoricalNB::predict` ignores only the feature whose category is above the largest one in the training data. Before this change, one such value made `predict` ignore all features of the sample and return the most frequent class.
- `svm`: `SVC::fit` and `MultiClassSVC::fit` continue until the solution is optimal within `tol`. Before this change, the final optimization did only as many steps as there were support vectors, so `fit` could return a model that was far from the optimum, without an error. The effect was largest for a linear kernel with a large `C`, and for features that are not scaled: on the Pima diabetes data with `C = 100`, the test accuracy was 0.39, and is now 0.76, as in scikit-learn. `fit` also checks the training rows that it removed in the first passes. Fitted values change for all models, and when the solution reaches `tol`, `epoch` has an effect only on the training time. The number of steps in each pass has a limit (`100 * n`, at least 1,000,000, without integer overflow on 32-bit targets), so `fit` always ends. If the limit is reached, the model is an approximation that can break `tol`, and then `epoch` can change it. The intercept then is the one with the smallest hinge loss over all the training rows of the binary problem. Training can take more time, mostly for a linear kernel and features that are not scaled. Fit saved models again to use this change.
- `cluster`: `DBSCAN::predict` counts only the core points within `eps`. Before this change, it also counted border points and noise, so a training sample that `fit` found to be noise could get the label of a cluster, and a sample in a cluster could get the label 0 or the label of a different cluster. The layout of saved models does not change.
  - **Migration:** models saved by earlier versions load and predict as before, so fit them again to get the correct labels. Earlier versions do not recognise the new marker for border points and noise, so a model fitted with this version can give different labels when one of them loads it.

### Added
- `linalg`: `Array2::gram` computes `self^T * self` over one triangle and mirrors off-diagonal entries. `InteriorPointOptimizer` (used by `Lasso` and `ElasticNet`) and `RidgeRegression` use it to build the Gram matrix. The change is additive and does not change fitted models (#667).

## [0.10.2] - 2026-12-31

### Added
- `metrics`: the `Distance` trait has the method `to_metric`, which converts a distance to a value that follows the triangle inequality. The default returns the distance unchanged, so existing implementations compile and give the same results. Override it for a distance that is not a metric, for example the squared Euclidean distance.
- `svm`: `Kernel::as_builtin` returns the kernel if it is one of the `Kernels`, and `SVRParameters` implements `Clone` (#267).

### Changed
- `optimization`: `LBFGS::optimize` no longer computes the loss and the gradient twice at the same point. `LogisticRegression::fit` takes about half the time on the digits, satimage and letter datasets. Fitted models do not change. `OptimizerResult::f_x` is the loss at the start point when no step is taken. Before this change, it was `NaN`.
- Updated the optional `lazymatrix` dependency from 0.16.2 to 0.17.0.
- Enabled all features for documentation builds on docs.rs.
- `svm`: a fitted `SVR` no longer borrows the training data and the parameters, so it can be returned from a function or kept in a struct. The change is additive. On `wasm32`, `SVRParameters` is now saved with its kernel.

### Fixed
- `algorithm`: `CoverTree::find` and `CoverTree::find_radius` return the correct neighbours for the `Cosine` distance. This distance does not follow the triangle inequality, so before this change the search could skip near points. `CoverTree` is the default search algorithm, so predictions of `KNNClassifier` and `KNNRegressor` and labels of `DBSCAN` can change for `Cosine`, and they now agree with `LinearSearch`. The search reads more points than before and takes more time. Results for the other distances do not change. Saved KNN models do not need a refit. A saved `DBSCAN` model keeps the clusters that it found in `fit`, so fit it again. The `Cosine` distance now uses compensated sums, so that its rounding error does not grow with the length of the vectors, which the search needs. Its values can differ from earlier ones in the last digits.
- `algorithm`: `CoverTree` returns an error when a distance is not finite, for example when a value is `NaN` or infinite, and when it gets no points. This is the default search of `KNNClassifier`, `KNNRegressor` and `DBSCAN`. Before this change, an infinite distance overflowed the stack in `fit`, which ended the program. No points made `fit` panic. A `NaN` made the `predict` of `KNNClassifier` and `KNNRegressor` panic or was ignored, and `DBSCAN::predict` returned noise for it (#691).
- `svm`: a saved `SVC`, `SVR` or `MultiClassSVC` can predict after loading, also on `wasm32`. Before this change, the kernel was not saved or not read back, so `predict` panicked for `SVC` and `SVR`, and `MultiClassSVC` could not be saved. An `SVR` saved by 0.4.2 or later now works. An older `SVC`, or an older `SVR` saved on `wasm32`, has no kernel, so loading it or `predict` returns an error: fit and save it again. A custom `Kernel` is not saved (#267).
- `svm`: `SVC` and `SVR` return the error of a kernel that fails. Before this change, `fit` and `predict` could panic.
- `svm`: `SVC::predict`, `SVC::decision_function`, `MultiClassSVC::predict` and `SVR::predict` return an error when `x` has rows, but not the number of features used in `fit`. Before this change, they panicked in the built-in kernels. A model without support vectors, for example an `SVR` fitted on a constant target, does not know that number, so it still accepts any number of features. A custom `Kernel` that accepts rows of different lengths gets this error too (#694).

## [0.10.1] - 2026-12-29

### Added
- `linear`: `LinearRegression::summary` returns the standard errors and the t-statistics of the coefficients and of the intercept. It also returns the residual standard error, R², the adjusted R² and the F-statistic. It supports unweighted fits with one target. The change is additive (#106).

### Fixed
- `algorithm`: `CoverTree::find` and `CoverTree::find_radius` return the point of a tree that has one point. Before this change, they returned no points. With the default search algorithm and one training sample, `KNNClassifier::predict` returned an error, `KNNRegressor::predict` returned `NaN`, and `DBSCAN` with `min_samples = 1` labelled the sample as noise. Models saved by earlier versions do not need a refit.
- `preprocessing`: `OneHotEncoder::transform` returns an error for a value that is not a valid category, for example `1.7`, `-1` or `NaN`. Before this change, it converted these values to `u16` first, so `1.7` was encoded as category `1`, and `-1` and `NaN` as category `0`. `fit` already rejects these values.

### Changed
- `svm`: `SVC::fit` no longer keeps a cache of kernel values. The cache computed each value again before it looked it up, so it saved no work, and it grew with the square of the number of support vectors. The RBF kernel no longer allocates two vectors for each value, which also makes `SVR` faster. `f64` models do not change. `f32` models can change, because the cache rounded some kernel values to `f32` (#672).

## [0.10.0] - 2026-12-28

### Added
- `HuberRegressor::fit_with_weights` accepts a weight for each training sample (#585).
- SVM kernel constructors and parameter setters can be used in constant expressions (#587).
- `dataset`: `Display` for `Dataset` prints a bounded `debug_struct` summary (`num_samples`, `num_features`, `feature_names`, `target_names`, and `description`, supporting `{:#}` with no trailing newline) and leaves the `data` and `target` vectors to `Debug` (#77).

### Changed
- `linear`, `naive_bayes`: `Default` for `LogisticRegressionSearchParameters`, `BernoulliNBParameters` and `BernoulliNBSearchParameters` needs only `T: Number`, which is the bound of the struct. The change is additive, because more target types get `Default`. It also keeps `Deserialize` for every `T: Number`: a struct-level `serde(default)` makes `Deserialize` need `Self: Default`, and these three structs had a `Default` with more bounds than the struct.
- Naive Bayes models show a short summary with `Display`, including when the model is unfitted (#562).
- The optional `lazymatrix` dependency now requires version 0.16.2 or a later 0.16 patch (#665).
- Array concatenation and merging use flat iterators to avoid stack overflow with many views (#666).
- `linalg`: `LU::pivot` returns a square row permutation matrix with one row for each row of the decomposed matrix. Before this change, a tall input gave a truncated matrix and a wide input made `lu` panic. LU solve rejects rectangular coefficient matrices, and the LU decomposition of a wide matrix returns `Ok` where it panicked before. `LU::L` returns an `m x k` matrix and `LU::U` a `k x n` matrix, with `k` the smaller of the row and column count, so `L * U` can be formed and equals `P * A` for a rectangular input. Before this change, both returned the shape of the input.
- `linalg`: `LU::inverse`, `LU::solve`, `QR::solve`, `SVD::solve`, `SVDDecomposable::svd_mut`, and `EVDDecomposable::evd_mut` return `Err(Failed)` instead of panicking on non-square matrices, mismatched row dimensions, singular matrices, or non-convergence.
- `cluster`: `AgglomerativeClustering::fit` builds the minimum spanning tree with Prim's algorithm. Before this change, it stored the distance between every pair of samples, so the memory use increased with the square of the number of samples. Now it increases linearly. Labels can change only when some distances are equal. More than one result is valid in that case, and `fit` now gives the same groups as scikit-learn. `fit` returns an error for a `NaN` distance and for `n_clusters = 0`, which could cause a panic before (#660).

### Fixed
- Normalised Lasso and ElasticNet now reject columns whose standard deviation
  is at most machine epsilon times the absolute column mean. This replaces
  the absolute threshold so that small units are accepted and variation due
  only to rounding can still be rejected in eager and lazy mode (#655).
- `linear`: `LinearRegression` with the default SVD solver can now retain independent features measured in very different units (#658). Previously, a small column could fall below the relative rank cutoff and change predictions. Weighted and unweighted fits use the original solve for dependent or nearly dependent scaled columns. If conversion back to the original units produces a non-finite coefficient, the scaled fit returns an error.
- `linalg`: `ArrayView1::mean_by` converts each value to `f64` before it sums. Before this change, it summed in the input type, so integer inputs could overflow: for `u8` targets `[200, 210, 220, 230]`, the mean was 23 instead of 215 in release builds, and debug builds panicked. This affects `RidgeRegression` and `ElasticNet` fits with integer targets. For `f32` inputs, the mean can change by more than the last bits: for `[16777216, 1, -16777216]`, it was 0 and is now 1/3. Integers above 2^53 lose precision in the conversion (#640).
- `linear`: `ElasticNetSearchParameters` reads the `l1_ratio` of each parameter set from `l1_ratio`. Before this change, it read the value from `alpha`, so the default grid gave `l1_ratio = 1.0` (Lasso) instead of `0.5`. A grid with more `l1_ratio` values than `alpha` values panicked (#642).
- `cluster`: `KMeans::fit` no longer panics, or aborts with a stack overflow, when two `f64` values differ only by rounding, for example two timestamps computed in different ways, or when values are close to the `f64` maximum. Rows now count as one row only if they are equal. Before this change, rows closer than 1e-10 did too, so data in very small units got wrong clusters (#663).
- `cluster`: `KMeans::fit` no longer gives `NaN` centroids when `k` is larger than the number of distinct rows. Before this change, a model that was saved as JSON in this state could not be loaded (#628).
- `linalg`: `evd(false)` returns the eigenvalues in descending order of the real part, with each complex conjugate pair in adjacent positions, and the eigenvectors in the same order. Before this change, the order could be wrong, a pair could be split, and the sort panicked when overflow checks were on and an eigenvalue moved to the first position.
- `cluster`: `DBSCAN::predict` returns `0` (noise) for a sample that has no training point within `eps`. Before this change, it returned `1`, the label of the first cluster.
- `serde`: parameter structs now use their own `Default` values for missing fields (#175, #621). Previously, some structs rejected partial input, while others used the field type's default. For example, `{}` gave `k = 0` for `KMeansParameters`, `alpha = 0` instead of `1` for `BernoulliNBParameters`, and empty search grids for Bernoulli NB and logistic regression. KNN, DBSCAN (#174) and SVM parameters are unchanged.
- `linalg`, `algorithm::sort`: `argsort`, `argsort_mut`, `quick_argsort` and `quick_argsort_mut` on an empty array return an empty index list, and on a single-element array return `[0]`. Before this change, the empty case panicked with a subtract overflow on `shape() - 1`.
- `naive_bayes`: `GaussianNB` replaces a zero variance with 1e-9 times the largest variance of a feature in the training data, the epsilon of scikit-learn `var_smoothing`. Before this change, a feature that was constant in a class made the log-likelihood of that class `NaN`. So `predict` never chose that class, and returned an error when each class had such a feature, for example with the `digits` dataset. `var` returns the new value. Unlike scikit-learn, it does not add the epsilon to the other variances, so models without a zero variance do not change. When every feature is constant in the training data, the largest variance is 0, so `fit` uses the absolute fallback value 1e-9 for zero variances instead, and `predict` returns the majority class rather than an error. A model fitted before this change keeps its zero variances until it is fitted again (#622).
- `js`: builds with `js` and without `std_rand` now work on native targets and `wasm32-unknown-unknown`. For an unseeded generator, WebAssembly uses all 64 bits from `getrandom::u64` instead of one byte (#619). Native builds use seed zero, as they do without `js`.
- `neighbors`: `KNNRegressor` computes the weighted mean of the neighbours' targets in `f64` and then converts it to the target type. Before this change, it converted each weight to the target type first, so with integer targets every weight was 0 and every prediction was 0. With integer targets, the mean is truncated toward zero, and `predict` returns an error when it does not fit the target type. Integers above 2^53 lose precision in the conversion. For float targets, predictions can change in the last bits (#598).
- `metrics`: `MeanSquareError`, `MeanAbsoluteError`, `mean_squared_error` and `mean_absolute_error` compute and sum the errors in `f64`, as `R2` does since #569 (#596). Before this change, they summed in the input type, so `f32` sums lost precision: for 20,000,000 errors of 1, both gave 0.8388608 instead of 1. Scores for `f32` inputs are more accurate, and scores for `f64` inputs do not change.
- `metrics`: the `Cosine` distance converts each value to `f64` before it computes the dot product. Before this change, it computed the dot product in the input type, so integer inputs could overflow, for example `u8` pixel values with `Cosine` in `KNNClassifier`. This panics when overflow checks are on. When they are off, the distance is wrong: the distance of `[16, 16]` to itself was 1 instead of 0. For `f32` inputs and large integer inputs, the distance can change (#644).
- `metrics`: the `Euclidian`, `Manhattan`, `Minkowski` and `Mahalanobis` distances convert each value to `f64` before they subtract. Before this change, integer inputs could overflow, for example `u8` pixel values in `KNNClassifier`, which panics when overflow checks are on. For `f32` inputs, the distances can change in the last bits, and integers above 2^53 lose precision in the conversion (#589).
- `tree`, `ensemble`: trees and forests built on `BaseTree` (`DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, and `ExtraTreesClassifier`) sort `NaN` feature values last, treat consecutive `NaN` values as ties in the best splitter, and compute the random splitter range from finite values only (#593). Training and `predict` agree and always route `NaN` values to the false branch without panicking. The random splitter accepts finite endpoints even when their difference overflows.
- `linalg`: `DenseMatrix::new` and `DenseMatrix::from_2d_vec` use checked multiplication for `nrows * ncols` so overflowing dimensions return `Err(Failed)` instead of panicking (#460).
- `ensemble`: `RandomForestRegressor` and `ExtraTreesRegressor` accumulate tree predictions and compute their mean in `f64` before converting once to the target type (#607). Before this change, each tree prediction was truncated to the target type before summing, biasing integer-target predictions downward and risking overflow for narrow integer types or large tree counts.
- `svm`: `SVC::fit`, `MultiClassSVC::fit` and `SVR::fit` return the kernel error when a kernel parameter is not set (for example, `Kernels::rbf()` without `with_gamma()`). `SVC::fit` and `MultiClassSVC::fit` return an error when `C` is not > 0. Before this change, these inputs caused a panic.
- `svm`: `SVR::fit` uses `K(x_i, x_i)` of each training row in the optimizer. Before this change, it used one value for every row, computed from the first values of the whole matrix. This changes the fitted model for kernels where `K(x, x)` is not constant (linear, polynomial, sigmoid): on some inputs the old fit was far from the targets (for example, it predicted 4.0 for each row of `y = [1, 2, 6, 7]`). RBF fits do not change.
- `svm`: `MultiClassSVC::predict` returns the smallest label when classes have the same number of votes, as in scikit-learn. Before this change, the label depended on the iteration order of a `HashMap`, so two calls to `predict` on the same model could return different labels.
- `decomposition`: `PCA` accepts constant columns with `use_correlation_matrix = true`. A constant column is divided by `1`, as in `StandardScaler`, and does not contribute to the components with a variance above `0`. Before this change, `fit` returned the error "Too many iterations in tql2", or gave the constant column a very large coefficient. With and without the correlation matrix, the mean of a constant column is now its exact value. Before this change, the mean could be rounded, and a large constant got a variance: for six values of `1e22`, it was 4.4e12 (#649).
- `linalg`: the SVD and QR decompositions no longer skip columns with small values. Before this change, they compared the column norms with the machine epsilon, so the result depended on the unit of the data. For example, `PCA` gave wrong projections for `f32` data near `1e-8`, and `qr_solve_mut` gave wrong values, or `NaN` for some rank-deficient matrices. The factors change only for matrices in which a column norm is below the machine epsilon (about `1.2e-7` for `f32` and `2.2e-16` for `f64`) during the decomposition. A column norm below the smallest normal value of the type counts as zero, and `qr_solve_mut` then returns an error. The documentation of both modules gives the supported range of values (#647).
- `preprocessing`: `OneHotEncoder::transform` writes each column that comes after the second categorical column to the correct position. Before this change, such a column replaced a part of the encoding of a categorical column, and the last columns of the result were `0`. For example, with categorical columns 1 and 3 of 5 columns, column 4 replaced the last part of the encoding of column 3. Fit the models that used this output again (#651).

## [0.9.1] - 2026-12-16

### Changed
- `linalg`: the error for a `DenseMatrix` view that is outside of the matrix gives the requested ranges and the shape of the matrix (#460).

### Fixed
- `svm`: support vectors retain every feature of the training row (#576).
- `ci`: release benchmarks run with the corrected workflow (#574).
- `metrics`: `R2` accumulates sums and squared differences in `f64` (#569), preventing integer target mean truncation and overflow, improving accuracy slightly for `f32` inputs, and returning `NaN` for infinite (`inf`/`-inf`) `y_true` values.
- `linalg`: `Array::is_empty` for `Vec`, slices, `VecView` and `VecMutView` returns `true` only when the array has no elements. Before this change, it returned the opposite value: `false` for an empty array and `true` for an array with elements.

## [0.9.0] - 2026-12-12

### Added
- `linear`: `HuberRegressor`, a linear regressor that is robust to outliers. It uses the same formulation as scikit-learn `HuberRegressor`, with an L2 penalty on the coefficients and a scale that is estimated together with the coefficients. `n_iter` and `converged` show the result of the optimization.
- `optimization`: `LBFGS::optimize_bounded` minimizes a function with box bounds on the variables (projected L-BFGS). `LBFGS::optimize` does not change.
- `linear`: `LinearRegression` and `RidgeRegression` get a `fit_with_weights` method, and `LinearRegression` gets `fit_matrix_with_weights` (#553). Each row of `X` has a non-negative weight, and the fit minimizes the weighted sum of squared errors, as in scikit-learn. Rows with weight 0 are removed. The weighted means and standard deviations are used to center and normalize the data. `RidgeRegression::fit_with_weights` has the same checks as `fit` and also fits a constant column. Rows with weight 0 are removed before the checks, and the row-count check counts only the rows with a positive weight. `fit` does not change.
- `linear`: `Lasso` and `ElasticNet` get `fit_with_weights` methods. They minimize the weighted loss with the penalty scaled by the sum of the sample weights. Rows with weight 0 are removed before validation (#553).

### Changed
- **Breaking change:** `RidgeRegressionParameters` and `RidgeRegressionSearchParameters` get a `fit_intercept` field, which defaults to `true`. With `normalize = false`, Ridge now fits an unpenalized intercept by default. Set `.with_fit_intercept(false)` to keep fitting through the origin. Normalization and intercept fitting are independent (#552).
- `linear`: `Lasso` and `ElasticNet` center `X` and `y` when fitting an intercept, whether or not feature normalization is enabled. This makes the intercept unpenalized and keeps its fit independent of normalization. Lasso scales features by their standard deviation without centering when `fit_intercept` is false. A fitted Lasso with `fit_intercept` set to false stores a zero intercept, so prediction remains available.
- `readers`: **Breaking change:** the `readers` module now needs both the `serde` and `std` features. Builds with `--no-default-features --features serde` do not include `readers` now. Enable `std` too (`--no-default-features --features std,serde`) to keep it. Default builds do not change, because `default` enables `std` (#415).
- `dataset`: the internal dataset file writes (`serialize_data`) and the ignored `boston` and `digits` refresh tests now need the `std` feature.
- `tree`, `ensemble`: `fit_with_weights` returns the error "Sum of sample weights must be finite" when each weight is finite but their sum is not (for example, weights of 1e308). Before this change, `DecisionTreeRegressor` and `DecisionTreeClassifier` fitted a tree with invalid results (`NaN` predictions for the regressor), and the forests returned an error from `rand` ("Overflow when summing weights").
- `optimization`: **Breaking change:** `OptimizerResult` has a new public field `converged: bool`. `LBFGS` and `GradientDescent` set it. Code that creates `OptimizerResult` with a struct literal must add this field.

### Fixed
- `metrics`: `R2` returns `1` for a perfect prediction and `0` otherwise when `y_true` is constant. Before this change, it returned `NaN`, `-inf` or a very large negative number. With fewer than two samples, it returns `NaN` (#563).

## [0.8.0] - 2026-12-05

### Added
- `tree`, `ensemble`: `DecisionTreeClassifier` and `RandomForestClassifier` get a `fit_with_weights` method. `RandomForestClassifier` gets a `compute_feature_importances` method.
- `tree`: `with_seed` on `DecisionTreeRegressorParameters` and `DecisionTreeClassifierParameters`.
- `ensemble`: `ExtraTreesRegressorParameters` gets a `bootstrap` field and a `with_bootstrap` method. The default is `false`, so each tree still uses the whole dataset.
- `ensemble`: `ExtraTreesClassifier` added with an API very similar to `ExtraTreesRegressor`
- `ensemble`: `MaxFeatures` enum (`Sqrt`, `Fraction`, `Count`, `All`) sets the number of features to test at each split in the forest estimators.
- `ensemble`: `RandomForestClassifier` and `ExtraTreesClassifier` get a `predict_proba` method.

### Fixed
- `ensemble`: The four forest estimators return a parameter error when `n_trees` is zero instead of fitting an empty forest (#541).
- `ensemble`: `ExtraTreesRegressor::predict_oob` returns an error when the forest was fitted without bootstrap. Before this change, it returned `NaN` for a float target and panicked for an integer target (#520).
- `ensemble`: `RandomForestRegressor::predict_oob` and `ExtraTreesRegressor::predict_oob` return an error when a row is in-bag for all trees. Before this change, it returned `NaN` for a float target and panicked for an integer target.
- `linalg`: `variance` and `std_dev` use a numerically stable formula. Before this change, columns far from zero (for example Unix timestamps) had a variance that was wrong, `0` or negative. This affected `StandardScaler`, `GaussianNB`, `RidgeRegression`, `Lasso` and `ElasticNet`.
- `metrics`: binary `F1` returns `0` when precision and recall are both `0`. Before this change, it returned `NaN`.
- `preprocessing`: `StandardScaler` divides a column with zero variance by `1`, as scikit-learn does. Before this change, the result was `NaN` for a constant `f32` column, and very large for new values in a constant `f64` column.
- `linear`: `RidgeRegression::fit` accepts data with fewer rows than columns when `alpha > 0`, and fits a constant column with `normalize = true` (its coefficient is `0`). It returns an error when `alpha` is negative or not finite, when `X` has no rows, and when the solution is not finite. Before this change, the `n <= p` check applied for every `alpha`, and a constant column returned an error (#552).

### Changed
- `tree`, `ensemble`: `DecisionTreeClassifier` and `RandomForestClassifier` now use `BaseTree` and `BaseForest`, the same code as the regressors. The new `GiniCriterion`, `EntropyCriterion` and `ClassificationErrorCriterion` implement the `Criterion` trait. The entropy improvement uses a numerically stable formula that is never negative. Exactly tied splits can be broken in a different way, so fitted trees can differ slightly from earlier versions.
- `tree`: `DecisionTreeClassifier` always shuffles the features, also when `mtry` equals the number of attributes, as the regressors do. Without a fixed `seed`, exactly tied splits can give different trees for each fit. Set `seed` to get reproducible trees.
- `tree`, `ensemble`: `DecisionTreeClassifier` and `RandomForestClassifier` accept training data with one class, as scikit-learn does. The result is a tree with one leaf that always predicts that class, and `predict_proba` returns one column. Before this change, `fit` returned an error.
- `ensemble`: `RandomForestClassifier` uses a plain bootstrap sample, as scikit-learn does. Before this change, the bootstrap sample was stratified by class. A forest fitted with a fixed `seed` now returns different predictions. A bootstrap sample can now miss a class; the trees still use the full set of classes.
- `tree`: `DecisionTreeClassifier::compute_feature_importances` now returns `Result<Vec<f64>, Failed>` instead of `Vec<f64>`. It returns an error when `fit` has not run. Code that uses the result must be updated.
- `tree`: the error text for an unfitted `DecisionTreeClassifier::predict_proba` changed from "'fit' should be called before calling 'predict'" to "'fit' should be called before calling 'predict_proba'". Code that matched the old string must be updated.
- **Breaking change:** `tree`, `ensemble`: the fitted `DecisionTreeClassifier` and `RandomForestClassifier` store different fields. Models serialized with an earlier version cannot be deserialized. Fit these models again.
- **Breaking change:** `tree`, `ensemble`. The `Node` enum is optimised to be smaller. As a result trees and ensembles serialized with older code no longer can be deserialised.
- **Breaking change:** `ensemble`: `seed` on `RandomForestRegressorParameters`, `RandomForestClassifierParameters` and `ExtraTreesRegressorParameters` is now `Option<u64>`. The search parameters are now `Vec<Option<u64>>`. With `None`, a seed is chosen at fit time (from OS entropy with `std_rand`).
- `ensemble`: The default seed is now `None`, so default results change. With `std_rand`, they are no longer reproducible. Use `.with_seed(..)` for reproducible results.
- **Breaking change:** `ensemble`: Postcard/bincode-serialized parameter structs from earlier versions no longer load. JSON still loads.
- `ensemble`: each forest uses one RNG for bootstrap sampling and for the tree seeds (before: `seed + tree_idx`). Results for a given seed differ from earlier versions.
- **Breaking change:** `ensemble`: `ExtraTreesRegressorParameters` gets a public `bootstrap` field. Struct literals without `..Default::default()` must add `bootstrap: false` to keep the earlier behavior. Serialized parameters without this field still deserialize, with `bootstrap = false` (#520).
- `ensemble`: Extra trees do not sort the feature columns. Trees are not bit-identical to the old ones because of different summation order.
- **Breaking change:** `ensemble`: `m` on the four forest parameter structs is now `MaxFeatures` (was `Option<usize>`). `with_m(3)` still works. `fit` returns an error when `m` is not valid for the data. Parameters serialized with an earlier version that contain `m` no longer deserialize.
- **Breaking change:** `ensemble`: `m` on `RandomForestClassifierSearchParameters` and `RandomForestRegressorSearchParameters` is now `Vec<MaxFeatures>` (was `Vec<Option<usize>>`). The default grid is `[MaxFeatures::Sqrt]`. Change `vec![None, Some(3)]` to `vec![MaxFeatures::Sqrt, MaxFeatures::Count(3)]`.
- **Breaking change:** `tree`, `ensemble`: the fitted trees store the number of leaves and, for classification, the class distribution of each leaf. Decision trees, random forests and extra trees serialized with an earlier version cannot be deserialized. Fit these models again.
- `tree`: `DecisionTreeClassifier::predict_proba` returns the weighted class frequencies of the training samples in the leaf. Before this change, it returned 1 for the predicted class and 0 for the other classes.
- **Breaking change:** `ensemble`: `RandomForestClassifier::predict` and `ExtraTreesClassifier::predict` return the class with the highest mean probability over the trees (soft voting), as scikit-learn does. Before this change, they returned the class with the most tree votes. Predictions can be different, also with a fixed seed.
- **Breaking change:** `ensemble`: `keep_samples` and `with_keep_samples` on the forest parameters are replaced by `oob_score` and `with_oob_score`. With `oob_score = true`, `fit` keeps the out-of-bag (OOB) predictions, and `predict_oob()` no longer takes `x`: it returns a `Vec<Option<TY>>` with `None` for a row that is in-bag for all trees. `fit` returns an error when `oob_score` is `true` and `bootstrap` is `false`. Classifiers use soft voting for OOB predictions. Fitted forests serialized with an earlier version still deserialize, and `predict` gives the same results. But the stored `samples` are ignored and `predict_oob()` returns an error. To get OOB results, fit the model again with `oob_score = true`.
- **Breaking change:** `ensemble`: for an integer target, `RandomForestRegressor::predict_oob` and `ExtraTreesRegressor::predict_oob` compute the mean of the OOB tree values in `f64` and convert it to the target type once. Before this change, each tree value was converted (truncated) first and the mean was computed with integer division. For leaf values 0.9 and 1.9 with an `i32` target, the result is now 1 (was 0). A row gets `None` if the mean cannot be converted to the target type. `predict` still converts each tree value before the mean.

## [0.7.0] - 2026-10-26
### Added
- A `Dependency audit` CI workflow runs `cargo deny` and `cargo audit` on each push and pull request, and every week. It fails when a dependency has a known vulnerability, is yanked, uses a license that is not allowed, or comes from an unknown source. The `deny.toml` file holds the rules.
- Optional `lazy-normalization` support for Lasso and Elastic Net. It applies normalization to a borrowed design and keeps Elastic Net's identity-block augmentation implicit, while retaining the dense Gram workspace. Enable the feature and set `with_lazy_normalization(true)` to select this path. The default remains eager. The new parameter field is available only with the feature and defaults to false during deserialization (#479).
- `tree`, `ensemble`: `DecisionTreeRegressor`, `RandomForestRegressor` and `ExtraTreesRegressor` get a `compute_feature_importances` method.

### Changed
- `Cargo.toml`: optional `ndarray` is now `default-features = false`, and the default feature set is `std` (`ndarray?/std`). Ordinary builds still enable ndarray's standard-library support when `ndarray-bindings` is on, while `std` alone does not activate ndarray. The `std` feature only controls ndarray's standard-library support; smartcore itself is not `no_std` (#421).
  - **Migration:** builds that use `--no-default-features --features ndarray-bindings` (or `default-features = false` with `ndarray-bindings`) no longer get ndarray's `std` feature. Add `std` to the feature list to keep the previous behavior.
- **Breaking change:** Enabling `lazy-normalization` adds a public `lazy_normalization` field to `LassoParameters`, `LassoSearchParameters`, `ElasticNetParameters`, and `ElasticNetSearchParameters`. Struct literals without `..Default::default()` must add `lazy_normalization: false` to retain the eager path, or `true` to select the lazy path. This also applies when another dependency enables the feature through Cargo feature unification (#479).
- **Breaking change:** the fitted `DecisionTreeRegressor`, `RandomForestRegressor` and `ExtraTreesRegressor` store new fields that the feature importances use. Models serialized with an earlier version cannot be deserialized. Fit these models again.
- `tree`: `BaseTreeRegressor` (used by `DecisionTreeRegressor`, `RandomForestRegressor` and `ExtraTreesRegressor`) uses a new internal `Criterion` trait with `MSECriterion`. The MSE split improvement uses a numerically stable formula.  The selected splits do not change when a constant is added to y. Exactly tied splits can be broken in a different way, so fitted trees can differ slightly from earlier versions.
- `tree`: in the `...Regressor`s, rows with sample weight 0 are removed before the tree grows. They no longer count toward `min_samples_leaf` and `min_samples_split`, and they no longer move a split threshold. A tree fitted with a zero-weight row is the same as a tree fitted without that row.
- `Cargo.toml`: `ndarray` requires version `0.17.2` or later.

### Added
- `make_blobs_with_seed`, `make_circles_with_seed` and `make_moons_with_seed` take a `seed: Option<u64>` for the generator RNG. With `Some(seed)` the output is reproducible with all features.
- `linalg`: `Display` for `VecView` and `VecMutView` (#495).

### Changed
- In the `...Regressor`s the features are always shuffled even when `mtry` equals the number of attributes. This changes the constructed trees (#494).
- **Breaking**: the `datasets` feature no longer enables `std_rand` (#416). The toy datasets now compile without `rand/std` and the OS RNG. The generators `make_blobs`, `make_circles` and `make_moons` now use the crate RNG. With `std_rand` the RNG takes its seed from OS entropy, as before. Without `std_rand` the RNG uses a fixed seed, thus the output is the same for each call. To keep the previous behaviour, enable `std_rand` together with `datasets`. This change must go in a minor version bump.
- `error`: the error module uses `core::error::Error` and `core::fmt` (#498).

### Fixed
- `linalg`: scan adjacent offsets in the already-sorted vector, adding O(n) work without another allocation or sort (#500).

## [0.6.16]
### Fixed
- `predict`, `predict_proba`, `predict_oob`, `predict_matrix` and `decision_function` now return `Err(Failed)` instead of panicking when `fit` has not run (#469, #470). Models return the same unfitted error even after deserialization, when the state fields are `None`. The guarded methods cover the decision trees, the random forests, the extra-trees regressor, the KNN classifier and regressor, `SVC`, `MultiClassSVC`, `SVR`, the linear models, the naive Bayes classifiers and `XGRegressor`.
- `KNNClassifier::fit` now accepts `k = 1`, as `KNNRegressor` already did (#476). `k = 0` is still rejected.
- The ndarray implementation of `Array2::from_iterator` now preserves column-major input order, including for rectangular matrices that previously caused a panic. Column-major input produces a column-major array (#482).
- `ensemble`: `RandomForestRegressor` and `RandomForestClassifier` now give each tree its own seed (`seed + tree index`). Before this change, all trees of a forest used the same seed, so all trees picked the same feature samples (#475). A forest fitted with a fixed `seed` now returns different predictions, because the trees no longer share one feature sample. Fits with the same seed stay reproducible.
- `ensemble`: sample weights now follow the scikit-learn rules. With `bootstrap = true`, the weights are used in the bootstrap phase only. With `bootstrap = false`, the weights go to each tree (#478). New tests compare `RandomForestRegressor` and `ExtraTreesRegressor` predictions (train, probe and OOB) with reference values from scikit-learn 1.9.1.

### Changed
- The error text for an unfitted `MultiClassSVC::predict` changed from "MultiClassSVC is not fitted" to the common "'fit' should be called before calling 'predict'". Code that matched the old string must be updated.
- The error text for an invalid `k` in `KNNClassifier::fit` changed from "k should be > 1" to "k should be > 0", the same text `KNNRegressor` uses. Code that matched the old string must be updated.
- `tree`: `BaseTreeRegressor` (used by `DecisionTreeRegressor`, `RandomForestRegressor` and `ExtraTreesRegressor`) runs faster: less allocation, less sorting, node rows stored as `(start, end)` spans, and no partition step for child nodes that cannot split (#481). Split values no longer fall between adjacent floating-point numbers, so fitted values can differ slightly from earlier versions. New tests check parity of `RandomForestRegressor` with scikit-learn.
- `linear`: the `test_logit` fixture now uses a 10000 x 94 random matrix instead of 52181 x 94. The class ratio stays the same (418 of 10000 rows are positive). The test checks the same property and runs much faster, so it stays inside the CI coverage time budget.
- CI: the coverage job runs cargo-tarpaulin with the LLVM engine, in release mode and with a 600 s timeout, instead of the default engine (#485, fixes #484).

## [0.6.15]
### Fixed
- `tree`: regression tests for the tree growth fix from #464. New `min_samples_split_boundary` tests pin the split rule for `DecisionTreeClassifier` and `BaseTreeRegressor`: a node that holds exactly `min_samples_split` samples must still split, and a node with fewer samples must stay a leaf. The `full_depth` tests now also assert the tree `depth` (3), which guards the public `DecisionTreeClassifier::depth` accessor against silent regressions. Library code is unchanged.

## [0.6.14]
### Added
- `decomposition/lda.rs`: `LDA`, linear discriminant analysis for supervised dimensionality reduction (#136). It projects the data onto the directions that best separate the classes, keeping `min(n_classes - 1, n_features)` components by default, and implements the `Transformer` interface next to `PCA`. Directions match scikit-learn's `LinearDiscriminantAnalysis(solver="eigen")` up to sign.

## [0.6.13]
### Fixed
- `xgboost/xgb_regressor.rs`: `XGRegressor::fit` no longer panics when `subsample` is less than 1.0 on a small dataset (#444). The sample for each tree now keeps a minimum of one row, as scikit-learn does for its own `subsample` parameter. Sample sizes of one row or more are unchanged.

## [0.6.11]
### Fixed
- `algorithm/neighbour/cosinepair.rs`: `CosinePair::query_row_top_k` now returns exact nearest neighbours whenever `approximate` is `false` (the default). Previously the query always sampled only `top_k` evenly strided candidate rows without documentation, and the bounded candidate heap evicted its closest entry, so the method could return the farthest of the sampled rows (#442). Strided sampling is now gated behind `CosinePairParameters { approximate: true, .. }` and is documented as approximate.
- `algorithm/neighbour/cosinepair.rs`: `CosinePair` construction now evaluates each unordered row pair once (symmetric half-scan), precomputes row norms once in O(n·d), and scores pairs through zero-copy row views instead of materialising two `Vec`s per pair (#442). Distances are unchanged (bit-identical formula and operation order as `Cosine::new().distance(...)`); measured build time drops ~3x on a 1500x64 input. Construction remains Theta(n^2) dot products — `top_k` does not make it sub-quadratic; module and method docs now state both facts.

### Changed
- **Breaking**: `CosinePair` gained a private `row_norms` field holding the precomputed row norms. Construct the structure through `new` / `with_top_k` / `with_parameters` instead of struct literals.

## [0.6.10]
### Fixed
- `model_selection`: pinned the `KFold` seed in the `test_cross_val_predict_knn` and `test_cross_validate_knn` unit tests. Under `--all-features` (`std_rand`) an unseeded `KFold` draws OS entropy, so each CI run shuffled the folds differently; a sweep of 20 000 seeds showed 0.17% of shuffles violate the `MAE < 10.0` assertion (worst 12.81) and 0.01% violate `train_score < test_score`, making CI flaky. Library behaviour is unchanged; the entropy-seeded path stays covered by the `rand_custom` tests.

## [0.6.9]
### Fixed
- `metrics`: `precision`, `recall`, and `f1` (the free functions, the `Precision` / `Recall` / `F1` metric structs, and the matching `ClassificationMetrics` entry points) now accept any label type that implements `Number`, including ordered integers such as `u16` or `i32`; labels no longer need to implement `RealNumber` or `FloatNumber` (#322). The same integer labels can now feed `RandomForestClassifier::fit` and classification metrics inside `model_selection::cross_validate`. Class keys are derived through a shared `f64` conversion instead of raw float bit transmutation; scores for float inputs are unchanged.

## [0.6.8]
### Fixed
- `linear/linear_regression.rs`: `LinearRegression::fit` / `fit_matrix` now return `Err(Failed::fit(...))` instead of panicking when the intercept-augmented system is underdetermined, i.e. `n_features + 1 > n_samples` (#435). Both the default SVD solver and the QR solver are covered.
- `linalg/traits/svd.rs`: `svd_solve` / `svd_solve_mut` reject systems where _A_ has more columns than rows with `FailedError::SolutionFailed` instead of writing the solution out of `b`'s bounds; `SVD::solve` gained a matching defensive guard.
- `linalg/traits/qr.rs`: `qr_solve_mut` returns `Err(Failed)` ("Matrix is rank deficient.") for rank-deficient systems (duplicate/collinear columns, underdetermined shapes) instead of panicking.

## [0.6.7]
### Added
- `linear/linear_regression.rs`: native multi-output matrix support (#432, #433). `LinearRegression::fit_matrix` fits _N x K_ targets directly (both QR and SVD solvers); `predict_matrix` returns the _K_-column prediction matrix; `intercept_matrix` exposes the _1 x K_ intercept row.

### Changed
- **Breaking**: `LinearRegression` field `intercept` changed from `Option<TX>` to `Option<X>` (a _1 x K_ matrix) and the struct gained `PhantomData<TX>`. Previously serialized models will not deserialize; re-fit or migrate saved models. `intercept()` still returns a scalar for single-output callers.

## [0.6.4]
### Added
- Stage 2 test-coverage push (#393): `proptest` dev-dependency + property-based invariant tests and linalg edge cases.
  - `linalg/basic/arrays.rs`: proptest invariants — transpose involution `(A^T)^T == A`, matmul with identity `A*I == A`, matmul associativity `(AB)C ≈ A(BC)` (approximate comparison for FP), `(AB)^T == B^T A^T`, reshape preserves element count. Edge cases — 1x1 matmul, row×col matmul, shape-mismatch panic, reshape-incompatible panic, 1xN transpose.
  - `algorithm/sort/quick_sort.rs`: proptest — `quick_argsort` produces a valid permutation (all indices present exactly once, values non-decreasing in permutation order).
  - `metrics/distance/euclidian.rs`: proptest — `d(a,a) == 0`, symmetry `d(a,b) == d(b,a)`, triangle inequality `d(a,c) ≤ d(a,b) + d(b,c)`.

### Changed
- Added `proptest = "1.5"` to `[dev-dependencies]`.

## [0.6.3]
### Changed
- Replaced the remaining 4 `unsafe {}` raw-pointer blocks in `linalg/basic/matrix.rs::iterator_mut` / `DenseMatrixMutView::iter_mut` with a safe `split_first_mut`-based helper `ordered_iter_mut` (#368). The traversal order and offset formula are identical to the previous raw-pointer implementation; only the borrow-proving mechanism changed — eliminating `unsafe` from library code entirely.
- **Performance note**: the cross-axis path (axis ≠ natural storage order) now extracts the needed refs via `split_first_mut` in sorted-offset order and reorders, introducing a small allocation. The fast path (axis matches storage order) shortcuts to `values.iter_mut().take(n)` with zero overhead. Benchmarks to quantify the cross-axis delta are tracked in #407.

## [0.6.2]
### Changed
- Ported the crate from Rust edition 2021 to edition 2024 (#401, #402). `cargo fix --edition` made no auto-edits; the only behavioral-adjacent change is `linalg/basic/arrays.rs::approximate_eq`, rewritten to the 2024-safe tail-expr drop-order form (bind the owned intermediate before the borrowing iterator) — numerical logic unchanged.
- Declared `rust-version = "1.85"` (MSRV) in `Cargo.toml` and added an `msrv` CI job that builds with `dtolnay/rust-toolchain@1.85.0` to verify the claim (#404).
- Migrated lint suppressions: `#[allow(...)]` → `#[expect(...)]` at sites where the lint still fires under `--all-features`; `#[allow]` retained where the lint genuinely does not fire (avoids `unfulfilled_lint_expectations`) (#403).
- Added `[lints.rust] unexpected_cfgs` `check-cfg` table in `Cargo.toml` for `cfg(coverage, coverage_nightly)` and `cfg(tarpaulin)` (edition-2024 `unexpected_cfgs` lint).
- `AGENTS.md`: documented the edition-2024 invariants (no RPIT, explicit `dyn Trait + 'a`, tail-expr drop-order, lint-suppression policy, `unsafe` stance) and the "preserve bespoke numerical-system logic and performance" constraint for non-behavioral refactors.

### Fixed
- `svm/svc.rs`: removed two redundant `let svc = ...; svc` tail expressions surfaced by the edition-2024 `clippy::let_and_return` lint.
- `preprocessing/categorical.rs`: kept the nested-`if` form (annotated `#[allow(clippy::collapsible_if)]`) because collapsing to a let-chain requires let-chains, unstable until Rust 1.88 — incompatible with the declared MSRV 1.85.

## [0.6.1]
### Added
- Stage 1 test-coverage push (#392): tests for previously-untested modules.
  - `linalg/traits/high_order.rs`: implemented the `/* TODO */` test module — all 4 `ab` transpose-flag branches, non-square inputs, and a matmul/transpose equivalence check.
  - `linear/lasso_optimizer.rs`: direct tests for `InteriorPointOptimizer` (`new` shape of `ata`, known-answer l1-regularized least squares with `lambda → 0`).
  - `error/mod.rs`: tests for all 6 `Failed` constructors, all 8 `FailedError` variants, both `Display` impls, both `PartialEq` impls, and the `Error` trait impl.
  - `rand_custom.rs`: seeded-RNG determinism and `None`-seed usability tests.

### Changed
- Revived 6 previously-commented-out serde round-trip tests (migrated to `postcard`, the post-#390 serialization backend) for `LinearRegression`, `RidgeRegression`, `Lasso`, `ElasticNet`, `PCA`, `SVD`.
- Fixed a latent type mismatch in the revived `SVD` serde test: the original commented-out code deserialized into `SVD<f32, DenseMatrix<f32>>` but `SVD::fit` on the `f64` iris literals produces `SVD<f64, ...>` — corrected to `SVD<f64, DenseMatrix<f64>>`.
- Renamed two copy-paste-misnamed tests: `dataset::diabetes::boston_dataset` → `diabetes_dataset`; `algorithm::sort::quick_sort::with_capacity` → `quick_argsort`.

## [0.6.0]
### Changed
- CI coverage workflow now includes doctests and enforces a strict 44% line-coverage gate via cargo-tarpaulin (#399).

## [0.5.3]
### Changed
- Classification metrics refactored: `Precision`, `Recall`, and `F1` now derive per-class scores from a single shared `ConfusionCounts` helper (`src/metrics/confusion.rs`) instead of each re-implementing the per-class tp/predicted/support bookkeeping. `Precision` and `Recall` expose a crate-private `per_class_scores_from_counts` used by `F1`'s multiclass path.
- `Precision` and `Recall` now early-return `0.0` on empty input and drop the unreachable `classes == 0` / `support.is_empty()` branches.
- Multiclass macro `F1` (landed in #382, cleaned up in #383) is unchanged behaviourally; it now consumes `Precision`/`Recall::per_class_scores_from_counts` instead of its own `HashMap` bookkeeping.

## [0.4.8] - 2025-11-29
- WARNING: Breaking changes!
- `LassoParameters` and `LassoSearchParameters` have a new field `fit_intercept`. When it is set to false, the `beta_0` term in the formula will be forced to zero, and `intercept` field in `Lasso` will be set to `None`.


## [0.4.0] - 2023-04-05

## Added
- WARNING: Breaking changes!
- `DenseMatrix` constructor now returns `Result` to avoid user instantiating inconsistent rows/cols count. Their return values need to be unwrapped with `unwrap()`, see tests

## [0.3.0] - 2022-11-09 

## Added
- WARNING: Breaking changes!
- Complete refactoring with **extensive API changes** that includes:
    * moving to a new traits system, less structs more traits
    * adapting all the modules to the new traits system
    * moving to Rust 2021, use of object-safe traits and `as_ref`
    * reorganization of the code base, eliminate duplicates
- implements `readers` (needs "serde" feature) for read/write CSV file, extendible to other formats
- default feature is now Wasm-/Wasi-first

## Changed
- WARNING: Breaking changes!
- Seeds to multiple algorithims that depend on random number generation
- Added a new parameter to `train_test_split` to define the seed
- changed use of "serde" feature

## Dropped
- WARNING: Breaking changes!
- Drop `nalgebra-bindings` feature, only `ndarray` as supported library

## [0.2.1] - 2021-05-10

## Added
- L2 regularization penalty to the Logistic Regression
- Getters for the naive bayes structs
- One hot encoder
- Make moons data generator
- Support for WASM.

## Changed
- Make serde optional

## [0.2.0] - 2021-01-03

### Added
- DBSCAN
- Epsilon-SVR, SVC
- Ridge, Lasso, ElasticNet
- Bernoulli, Gaussian, Categorical and Multinomial Naive Bayes
- K-fold Cross Validation
- Singular value decomposition
- New api module
- Integration with Clippy
- Cholesky decomposition

### Changed
- ndarray upgraded to 0.14
- smartcore::error:FailedError is now non-exhaustive
- K-Means
- PCA
- Random Forest
- Linear and Logistic Regression
- KNN
- Decision Tree

## [0.1.0] - 2020-09-25

### Added
- First release of smartcore.
- KNN + distance metrics (Euclidian, Minkowski, Manhattan, Hamming, Mahalanobis)
- Linear Regression (OLS)
- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier
- PCA
- K-Means
- Integrated with ndarray
- Abstract linear algebra methods
- RandomForest Regressor
- Decision Tree Regressor
- Serde integration
- Integrated with nalgebra
- LU, QR, SVD, EVD
- Evaluation Metrics
