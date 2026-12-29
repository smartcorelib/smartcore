# v0.9 serialized model fixtures

Fixtures in this directory were generated with `smartcore` 0.9.1 (`serde` feature)
and `serde_json::to_string_pretty`.

## Training inputs

- **Regression (`rx`, `ry`)**: 6 rows × 2 features
  `[[1,2],[2,1],[3,4],[4,3],[5,6],[6,5]]`, `y = [8, 7, 18, 17, 28, 27]`
- **Classification / clustering (`cx`, `cy`)**: 6 rows × 2 features
  `[[0.0,0.2],[0.1,0.0],[0.2,0.1],[5.0,5.2],[5.1,5.0],[5.2,5.1]]`,
  `y = [0, 0, 0, 1, 1, 1]` (`u32` for `GaussianNB`, `i32` otherwise)

## Parameters

- `LinearRegression`, `RidgeRegression`, `LogisticRegression`, `GaussianNB`, `StandardScaler`: `::default()`
- `DecisionTreeClassifier`, `DecisionTreeRegressor`: `::default().with_seed(42)`
- `RandomForestClassifier`: `::default().with_n_trees(3).with_seed(42)`
- `KMeans`: `::default().with_k(2)` (default seed)
- `SVR`: `::default().with_kernel(Kernels::rbf().with_gamma(0.1)).with_c(10.0)`
