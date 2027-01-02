<p align="center">
  <a href="https://smartcorelib.github.io/">
    <img src="smartcore.svg" width="450" alt="smartcore">    
  </a>  
</p>
<p align = "center">
    <strong>
        <a href="https://smartcorelib.github.io/">User guide</a> | <a href="https://docs.rs/smartcore/">API</a> | <a href="https://github.com/smartcorelib/smartcore-jupyter">Notebooks</a>
    </strong>
</p>

-----

<p align = "center">
<b>Machine Learning in Rust</b>
</p>

-----
[![CI](https://github.com/smartcorelib/smartcore/actions/workflows/ci.yml/badge.svg)](https://github.com/smartcorelib/smartcore/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17219259.svg)](https://doi.org/10.5281/zenodo.17219259)

To start getting familiar with the smartcore API, there is now available a [**Jupyter Notebook environment repository**](https://github.com/smartcorelib/smartcore-jupyter). Please see instructions there, contributions welcome see [CONTRIBUTING](.github/CONTRIBUTING.md).

smartcore is a fast, ergonomic machine learning library for Rust, covering classical supervised and unsupervised methods with a modular linear algebra abstraction and optional ndarray support. It aims to provide production-friendly APIs, strong typing, and good defaults while remaining flexible for research and experimentation.


## Highlights

- Broad algorithm coverage: linear models, tree-based methods, ensembles, SVMs, neighbors, clustering, decomposition, and preprocessing.
- Strong linear algebra traits with optional ndarray integration for users who prefer array-first workflows.
- WASM-first defaults with attention to portability; features such as serde and datasets are opt-in.
- Practical utilities for model selection, evaluation, readers (CSV), dataset generators, and built-in sample datasets.


## Install

Add to Cargo.toml:

```toml
[dependencies]
smartcore = "0.10.3"
```

For the latest changes from the `main` branch:

```toml
[dependencies]
smartcore = { git = "https://github.com/smartcorelib/smartcore", branch = "main" }
```

Optional features (examples):

- datasets
- serde
- ndarray-bindings (support for `ndarray` arrays)

Check Cargo.toml for available features and compatibility notes.

## Compatibility in 0.10.3

Refit saved DBSCAN models to use core points only for prediction. Retraining
SVC can change fitted values and take longer. Cosine rounding can change
neighbour selection. Precision, recall and F1 now use macro averaging for two
classes when neither label is 1. CategoricalNB retains evidence from other
features when a category exceeds its training maximum.

### Changes in 0.10.2

The optional `lazymatrix` dependency now uses version 0.17.0.

### Changes in 0.10.1

`OneHotEncoder::transform` now rejects invalid categories. Retraining `SVC` with `f32` inputs can give different results because kernel values retain their full precision. Saved single-point `CoverTree` models work without retraining.

### Changes in 0.10.0

Integer distances now convert each input to `f64` before subtraction. Distinct integers above 2^53 can give a distance of zero. Trees trained with missing feature values can give different predictions. See [CHANGELOG.md](CHANGELOG.md) for details.

`DBSCAN::predict` now returns noise (`0`) for samples with no neighbours. `evd(false)` sorts eigenvalues by descending real part and keeps conjugate pairs together. Fit existing `GaussianNB` models again to apply the zero-variance correction.

### Feature change in 0.7.0

> [!WARNING]
> The `datasets` feature no longer enables `std_rand` (#416).
>
> - The generators `make_blobs`, `make_circles` and `make_moons` no longer take their seed from the OS RNG.
> - Without `std_rand` they use a fixed seed and return the same output on every call.
> - With `std_rand` they take their seed from OS entropy, as before.
>
> To keep the 0.6 behaviour, enable both features:
>
> ```toml
> [dependencies]
> smartcore = { version = "0.10.3", features = ["datasets", "std_rand"] }
> ```

## Quick start

Here is a minimal example fitting a KNN classifier from native Rust vectors using DenseMatrix:

```rust
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::neighbors::knn_classifier::KNNClassifier;

fn main() {
    // Turn vector slices into a matrix
    let x = DenseMatrix::from_2d_array(&[
        &[1., 2.],
        &[3., 4.],
        &[5., 6.],
        &[7., 8.],
        &[9., 10.],
    ]).unwrap();

    // Class labels
    let y = vec![2, 2, 2, 3, 3];

    // Train classifier
    let knn = KNNClassifier::fit(&x, &y, Default::default()).unwrap();

    // Predict
    let yhat = knn.predict(&x).unwrap();

    // Output
    println!("Real Data: {:?}", y);
    println!("Predicted Data: {:?}", yhat);
}
```

This example mirrors the “First Example” section of the crate docs and demonstrates smartcore’s ergonomic API surface.

## Algorithms

smartcore organizes algorithms into clear modules with consistent traits:

- Clustering: K-Means, DBSCAN, agglomerative (including single-linkage), with K-Means++ initialization and utilities.
- Matrix decomposition: SVD, EVD, Cholesky, LU, QR, plus related linear algebra helpers.
- Linear models: OLS, Ridge, Lasso, ElasticNet, Huber, Logistic Regression.
- Ensemble and tree-based: Random Forest (classifier and regressor), Extra Trees, shared reusable components across trees and forests.
- SVM: SVC/SVR with kernel enum support and multiclass extensions.
- Neighbors: KNN classification and regression with distance metrics and fast selection helpers.
- Naive Bayes: Gaussian, Bernoulli, Categorical, Multinomial.
- Preprocessing: encoders, split utilities, and common transforms.
- Model selection and metrics: K-fold, search parameters, and evaluation utilities.

Recent refactors emphasize reusable components in trees/forests and expanded multiclass SVM capabilities. XGBoost-style regression and single-linkage clustering have been added. See CHANGELOG for API changes and migration notes.

## Optional lazy normalization

The optional `lazy-normalization` feature lets Lasso and Elastic Net borrow the
design matrix during normalization. Elastic Net also applies its identity-block
augmentation without storing the augmented design. Enable it with `features =
["lazy-normalization"]`, then select it with
`LassoParameters::default().with_lazy_normalization(true)` or
`ElasticNetParameters::default().with_lazy_normalization(true)`. The default
remains eager, even when the feature is enabled. The `normalize` option still
controls whether columns are centered and scaled. Parameter searches use the
fixed `lazy_normalization` setting. It works with `DenseMatrix` and
`ndarray-bindings`.

Lazy normalization reduces memory use by computing normalized values when the
solver needs them. This adds repeated arithmetic and can increase fit time for
both estimators, including Elastic Net on large inputs. The solver still stores
a dense Gram matrix with one row and column per feature.

Enabling the feature adds a public `lazy_normalization` field to both estimators'
parameter and search parameter structs. Code that constructs these structs
without `..Default::default()` must add the field. Missing fields default to
`false` during deserialization.

## Data access and readers

- CSV readers: Read matrices from CSV with configurable delimiter and header rows, with helpful error messages and testing utilities (including non-IO reader abstractions).
- Dataset generators: make_blobs, make_circles, make_moons for quick experiments. Since 0.7.0 they use a fixed seed unless you also enable `std_rand` (see the breaking changes note above).
- Built-in datasets (feature-gated): digits, diabetes, breast cancer, boston, with serialization utilities to persist or refresh .xy bundles.


## WebAssembly and portability

smartcore adopts a WASM/WASI-first posture in defaults to ease browser and embedded deployments. Some file-system operations are restricted in wasm targets; tests and IO utilities are structured to avoid unsupported calls where possible. Enable features like serde selectively to minimize footprint. Consult module-level docs and CHANGELOG for target-specific caveats.

See the [browser WebAssembly guide](WASM.md) for a small `wasm-bindgen` wrapper that trains K-Means and returns cluster labels to JavaScript.

## Notebooks

A curated set of Jupyter notebooks is available via the [companion repository to explore smartcore interactively](https://github.com/smartcorelib/smartcore-jupyter). To run locally, use EVCXR to enable Rust notebooks. This is the recommended path to quickly experiment with the smartcore API.

## Roadmap and recent changes

- Trait-system refactor, fewer structs and more object-safe traits, large codebase reorganization.
- Move to Rust 2024 edition (MSRV 1.85) and cleanup of duplicate code paths.
- Seeds and deterministic controls across algorithms using RNG plumbing.
- Search parameter API for hyperparameter exploration in K-Means and SVM families.
- Tree and forest components refactored for reuse; Extra Trees added.
- SVM multiclass support; SVR kernel enum and related improvements.
- XGBoost-style regression introduced; single-linkage clustering implemented.
- Classification metrics hardened: multiclass macro F1 now averages per-class
  F-measures (matching sklearn), and Precision/Recall/F1 share a single
  per-class confusion-counts helper so the per-class bookkeeping lives in one
  place.

See CHANGELOG.md for precise details, deprecations, and breaking changes. Some features like nalgebra-bindings have been dropped in favor of ndarray-only paths. Default features are tuned for WASM/WASI builds; enable serde/datasets as needed.

## Live trend charts

[benchmark-action/github-action-benchmark](https://github.com/benchmark-action/github-action-benchmark) renders an interactive chart page per tool on the `gh-pages` branch, published via GitHub Pages:

| Tool | Chart URL | What it plots | Direction | Alert |
|---|---|---|---|---|
| criterion (wall-clock) | <https://smartcorelib.github.io/smartcore-benches/dev/> | `cargo bench` wall-clock time per bench (ns/iter) over time | lower = better | 200% — advisory, posts a comment, does not fail CI |
| iai-callgrind (instruction count) | <https://smartcorelib.github.io/smartcore-benches/iai-dev/> | instructions retired (`Ir`) per bench — deterministic, machine-independent | lower = better | 120% — fails the `iai` job + status check |

Open the URLs above in a browser. Each page shows a searchable line chart (`data.js` is the raw history) with one series per benchmark name (e.g. `matmul/1024`, `iai_matmul::matmul::bench_matmul_256`). Hover for the value, range, and commit that produced each point. The iai page is the one to watch for regressions: instruction counts are deterministic on 

## Contributing

Contributions are welcome:

- Open an issue describing the change and link it in the PR.
- Keep PRs in sync with the main branch and ensure tests pass on stable Rust (MSRV 1.85, edition 2024).
- Provide or update tests; run clippy and apply formatting. Coverage and linting are part of the workflow.
- Use the provided PR and issue templates to describe behavior changes, new features, and expectations.

If adding IO, prefer abstractions that make non-IO testing straightforward (see readers/iotesting). For datasets, keep serialization helpers in tests gated appropriately to avoid unintended file writes in wasm targets.

## License

smartcore is open source under a permissive license; see Cargo.toml and LICENSE for details. The crate metadata identifies “smartcore Developers” as authors; community contributions are credited via Git history and releases.

## Acknowledgments

smartcore’s design incorporates well-known ML patterns while staying idiomatic to Rust. Thanks to all contributors who have helped expand algorithms, improve docs, modernize traits, and harden the codebase for production.
