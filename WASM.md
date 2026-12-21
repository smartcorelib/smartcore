# Using smartcore in the browser

`smartcore` is a Rust library, not a JavaScript package. Compiling it to
`wasm32-unknown-unknown` produces a WebAssembly module, but JavaScript still
needs a small binding layer. This guide uses [`wasm-bindgen`](https://wasm-bindgen.github.io/wasm-bindgen/)
and [`wasm-pack`](https://rustwasm.github.io/wasm-pack/) for that layer.

## 1. Create a wrapper crate

Install Rust and the `wasm32-unknown-unknown` target, then create a library crate:

```sh
cargo new --lib smartcore-wasm
cd smartcore-wasm
rustup target add wasm32-unknown-unknown
```

Set `Cargo.toml` to build a WebAssembly-compatible dynamic library:

```toml
[package]
name = "smartcore-wasm"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
smartcore = { version = "0.10", features = ["js"] }
wasm-bindgen = "0.2"
```

The `js` feature enables the browser backend used by `getrandom`.

## 2. Export a K-Means function

Replace `src/lib.rs` with the following wrapper:

```rust
use smartcore::cluster::kmeans::{KMeans, KMeansParameters};
use smartcore::linalg::basic::matrix::DenseMatrix;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn kmeans_labels(
    data: &[f64],
    rows: usize,
    columns: usize,
    clusters: usize,
) -> Result<Vec<u8>, JsValue> {
    let x = DenseMatrix::new(rows, columns, data.to_vec(), false)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;

    let model = KMeans::<f64, u8, DenseMatrix<f64>, Vec<u8>>::fit(
        &x,
        KMeansParameters::default().with_k(clusters),
    )
    .map_err(|error| JsValue::from_str(&error.to_string()))?;

    model
        .predict(&x)
        .map_err(|error| JsValue::from_str(&error.to_string()))
}
```

`DenseMatrix::new(..., false)` interprets the input as row-major data. The
example fits the model and predicts labels for the same four observations.
Use separate training and prediction matrices in a real application.

## 3. Build and load the module

Install `wasm-pack`, then build for an ES-module browser target:

```sh
wasm-pack build --target web
```

Load the generated `pkg/smartcore_wasm.js` from a page served over HTTP:

```html
<script type="module">
  import init, { kmeans_labels } from "./pkg/smartcore_wasm.js";

  await init();

  // Four observations with two features: [x1, y1, x2, y2, ...].
  const data = new Float64Array([
    1.0, 1.0,
    1.2, 0.8,
    9.0, 10.0,
    10.0, 9.0,
  ]);

  const labels = kmeans_labels(data, 4, 2, 2);
  console.log(labels);
</script>
```

Serve the directory with a local HTTP server rather than opening the HTML as a
`file://` URL. The generated JavaScript and `.wasm` file must be served together.

## Alternatives

A Rust frontend built with Trunk can consume `smartcore` directly without this
JavaScript wrapper. For frameworks with a Rust/WASM plugin, use that plugin's
loader and keep the same `js` feature and target requirements.
