//! # Agglomerative Hierarchical Clustering
//!
//! Agglomerative clustering is a "bottom-up" hierarchical clustering method. It works by placing each data point in its own cluster and then successively merging the two most similar clusters until a stopping criterion is met. This process creates a tree-based hierarchy of clusters known as a dendrogram.
//!
//! The similarity of two clusters is determined by a **linkage criterion**. This implementation uses **single-linkage**, where the distance between two clusters is defined as the minimum distance between any single point in the first cluster and any single point in the second cluster. The distance between points is the standard Euclidean distance.
//!
//! The algorithm first builds the full hierarchy of `N-1` merges. To obtain a specific number of clusters, `n_clusters`, the algorithm then effectively "cuts" the dendrogram at the point where `n_clusters` remain.
//!
//! ## Example:
//!
//! ```
//! use smartcore::linalg::basic::matrix::DenseMatrix;
//! use smartcore::cluster::agglomerative::{AgglomerativeClustering, AgglomerativeClusteringParameters};
//!
//! // A dataset with 2 distinct groups of points.
//! let x = DenseMatrix::from_2d_array(&[
//!         &[0.0, 0.0], &[1.0, 1.0], &[0.5, 0.5], // Cluster A
//!         &[10.0, 10.0], &[11.0, 11.0], &[10.5, 10.5], // Cluster B
//!     ]).unwrap();
//!
//! // Set parameters to find 2 clusters.
//! let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(2);
//!
//! // Fit the model to the data.
//! let clustering = AgglomerativeClustering::<f64, usize, DenseMatrix<f64>, Vec<usize>>::fit(&x, parameters).unwrap();
//!
//! // Get the cluster assignments.
//! let labels = clustering.labels; // e.g., [0, 0, 0, 1, 1, 1]
//! ```
//!
//! ## References:
//!
//! * ["An Introduction to Statistical Learning", James G., Witten D., Hastie T., Tibshirani R., 10.3.2 Hierarchical Clustering](http://faculty.marshall.usc.edu/gareth-james/ISL/)
//! * ["The Elements of Statistical Learning", Hastie T., Tibshirani R., Friedman J., 14.3.12 Hierarchical Clustering](https://hastie.su.domains/ElemStatLearn/)
//! * ["Minimum Spanning Trees and Single Linkage Cluster Analysis", Gower J.C., Ross G.J.S., 1969](https://doi.org/10.2307/2346439)

use core::marker::PhantomData;

use crate::api::UnsupervisedEstimator;
use crate::error::{Failed, FailedError};
use crate::linalg::basic::arrays::{Array1, Array2};
use crate::numbers::basenum::Number;

/// Parameters for the Agglomerative Clustering algorithm.
#[derive(Debug, Clone, Copy)]
#[must_use]
pub struct AgglomerativeClusteringParameters {
    /// The number of clusters to find.
    pub n_clusters: usize,
}

impl AgglomerativeClusteringParameters {
    /// Sets the number of clusters.
    ///
    /// # Arguments
    /// * `n_clusters` - The desired number of clusters.
    pub fn with_n_clusters(mut self, n_clusters: usize) -> Self {
        self.n_clusters = n_clusters;
        self
    }
}

impl Default for AgglomerativeClusteringParameters {
    fn default() -> Self {
        AgglomerativeClusteringParameters { n_clusters: 2 }
    }
}

/// Agglomerative Clustering model.
///
/// This implementation uses single-linkage clustering, which is mathematically
/// equivalent to finding the Minimum Spanning Tree (MST) of the data points.
/// The MST is built with Prim's algorithm, so the memory use is linear in the
/// number of samples.
#[derive(Debug)]
pub struct AgglomerativeClustering<TX: Number, TY: Number, X: Array2<TX>, Y: Array1<TY>> {
    /// The cluster label assigned to each sample.
    pub labels: Vec<usize>,
    _phantom_tx: PhantomData<TX>,
    _phantom_ty: PhantomData<TY>,
    _phantom_x: PhantomData<X>,
    _phantom_y: PhantomData<Y>,
}

impl<TX: Number, TY: Number, X: Array2<TX>, Y: Array1<TY>> AgglomerativeClustering<TX, TY, X, Y> {
    /// Fits the agglomerative clustering model to the data.
    ///
    /// # Arguments
    /// * `data` - A reference to the input data matrix.
    /// * `parameters` - The parameters for the clustering algorithm, including `n_clusters`.
    ///
    /// # Returns
    /// A `Result` containing the fitted model with cluster labels, or an error if
    /// `n_clusters` is 0 or greater than the number of samples, or if a distance is `NaN`.
    pub fn fit(data: &X, parameters: AgglomerativeClusteringParameters) -> Result<Self, Failed> {
        let (num_samples, num_features) = data.shape();
        let n_clusters = parameters.n_clusters;
        if n_clusters == 0 {
            return Err(Failed::because(
                FailedError::ParametersError,
                "n_clusters must be at least 1",
            ));
        }
        if n_clusters > num_samples {
            return Err(Failed::because(
                FailedError::ParametersError,
                &format!(
                    "n_clusters: {n_clusters} cannot be greater than n_samples: {num_samples}"
                ),
            ));
        }

        // Prim's algorithm: `nearest[j]` is the shortest edge from sample `j` to the tree.
        let mut nearest = vec![(f64::INFINITY, 0); num_samples];
        let mut outside: Vec<usize> = (1..num_samples).collect();
        let mut edges = Vec::with_capacity(outside.len());
        let mut last = 0;
        while !outside.is_empty() {
            let row: Vec<f64> = (0..num_features)
                .map(|k| data.get((last, k)).to_f64().unwrap())
                .collect();
            for &j in &outside {
                // Not squared, so that rounding gives the same ties as in scikit-learn.
                let distance = row
                    .iter()
                    .enumerate()
                    .map(|(k, a)| (a - data.get((j, k)).to_f64().unwrap()).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if distance.is_nan() {
                    return Err(Failed::fit("The distance between two samples is NaN."));
                }
                if distance < nearest[j].0 {
                    nearest[j] = (distance, last);
                }
            }
            last = *outside
                .iter()
                .min_by(|&&a, &&b| nearest[a].0.total_cmp(&nearest[b].0))
                .unwrap();
            outside.retain(|&j| j != last);
            let (distance, i) = nearest[last];
            edges.push((distance, i.min(last), i.max(last)));
        }
        // The sort is stable: equal distances merge in the order of the tree.
        edges.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut labels: Vec<usize> = (0..num_samples).collect();
        for &(_, i, j) in &edges[..num_samples - n_clusters] {
            let (kept, merged) = (labels[i], labels[j]);
            for label in labels.iter_mut().filter(|label| **label == merged) {
                *label = kept;
            }
        }
        // Number the clusters from 0.
        let mut clusters = labels.clone();
        clusters.sort_unstable();
        clusters.dedup();
        for label in &mut labels {
            *label = clusters.binary_search(label).unwrap();
        }
        Ok(AgglomerativeClustering {
            labels,
            _phantom_tx: PhantomData,
            _phantom_ty: PhantomData,
            _phantom_x: PhantomData,
            _phantom_y: PhantomData,
        })
    }
}

impl<TX: Number, TY: Number, X: Array2<TX>, Y: Array1<TY>>
    UnsupervisedEstimator<X, AgglomerativeClusteringParameters>
    for AgglomerativeClustering<TX, TY, X, Y>
{
    fn fit(x: &X, parameters: AgglomerativeClusteringParameters) -> Result<Self, Failed> {
        AgglomerativeClustering::fit(x, parameters)
    }
}

#[cfg(test)]
mod tests {
    use crate::linalg::basic::matrix::DenseMatrix;
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn test_simple_clustering() {
        // Two distinct clusters, far apart.
        let data = vec![
            0.0, 0.0, 1.0, 1.0, 0.5, 0.5, // Cluster A
            10.0, 10.0, 11.0, 11.0, 10.5, 10.5, // Cluster B
        ];
        let matrix = DenseMatrix::new(6, 2, data, false).unwrap();
        let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(2);
        // Using f64 for TY as usize doesn't satisfy the Number trait bound.
        let clustering = AgglomerativeClustering::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &matrix, parameters,
        )
        .unwrap();

        let labels = clustering.labels;

        // Check that all points in the first group have the same label.
        let first_group_label = labels[0];
        assert!(labels[0..3].iter().all(|&l| l == first_group_label));

        // Check that all points in the second group have the same label.
        let second_group_label = labels[3];
        assert!(labels[3..6].iter().all(|&l| l == second_group_label));

        // Check that the two groups have different labels.
        assert_ne!(first_group_label, second_group_label);
    }

    #[test]
    fn test_four_clusters() {
        // Four distinct clusters in the corners of a square.
        let data = vec![
            0.0, 0.0, 1.0, 1.0, // Cluster A
            100.0, 100.0, 101.0, 101.0, // Cluster B
            0.0, 100.0, 1.0, 101.0, // Cluster C
            100.0, 0.0, 101.0, 1.0, // Cluster D
        ];
        let matrix = DenseMatrix::new(8, 2, data, false).unwrap();
        let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(4);
        let clustering = AgglomerativeClustering::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &matrix, parameters,
        )
        .unwrap();

        let labels = clustering.labels;

        // Verify that there are exactly 4 unique labels produced.
        let unique_labels: HashSet<usize> = labels.iter().cloned().collect();
        assert_eq!(unique_labels.len(), 4);

        // Verify that points within each original group were assigned the same cluster label.
        let label_a = labels[0];
        assert_eq!(label_a, labels[1]);

        let label_b = labels[2];
        assert_eq!(label_b, labels[3]);

        let label_c = labels[4];
        assert_eq!(label_c, labels[5]);

        let label_d = labels[6];
        assert_eq!(label_d, labels[7]);

        // Verify that all four groups received different labels.
        assert_ne!(label_a, label_b);
        assert_ne!(label_a, label_c);
        assert_ne!(label_a, label_d);
        assert_ne!(label_b, label_c);
        assert_ne!(label_b, label_d);
        assert_ne!(label_c, label_d);
    }

    fn fit_labels(x: &[&[f64]], n_clusters: usize) -> Result<Vec<usize>, Failed> {
        let x = DenseMatrix::from_2d_array(x).unwrap();
        let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(n_clusters);
        AgglomerativeClustering::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(&x, parameters)
            .map(|model| model.labels)
    }

    #[test]
    fn test_chain() {
        // Samples 1, 2 and 4 are a chain. The groups are those of scikit-learn 1.9.1.
        let labels = fit_labels(&[&[10.0], &[3.0], &[1.0], &[18.0], &[6.0]], 3).unwrap();
        assert_eq!(labels, [0, 1, 1, 2, 1]);
    }

    #[test]
    fn test_euclidean_distance() {
        // Sample 1 is the nearest to sample 0. With the Manhattan distance it would be sample 2.
        let labels = fit_labels(&[&[0.0, 0.0], &[3.0, 3.0], &[-5.0, 0.0]], 2).unwrap();
        assert_eq!(labels, [0, 0, 1]);
    }

    #[test]
    fn test_equal_distances() {
        // The groups are those of scikit-learn 1.9.1.
        // Samples 1 and 2 are equally far from sample 0, but their squared distances round
        // differently.
        let labels = fit_labels(&[&[0.3, 0.3], &[0.1, 0.5], &[0.1, 0.1]], 2).unwrap();
        assert_eq!(labels, [0, 0, 1]);

        // Five equal edges: the neighbours on the line are all at distance 1.
        let line: &[&[f64]] = &[&[0.0], &[2.0], &[1.0], &[3.0], &[5.0], &[4.0]];
        assert_eq!(fit_labels(line, 2).unwrap(), [0, 0, 0, 0, 1, 0]);
        assert_eq!(fit_labels(line, 3).unwrap(), [0, 0, 0, 0, 1, 2]);
        assert_eq!(fit_labels(line, 4).unwrap(), [0, 0, 0, 1, 2, 3]);
    }

    #[test]
    fn test_duplicate_samples() {
        let labels = fit_labels(&[&[1.0], &[5.0], &[1.0], &[5.0], &[9.0]], 3).unwrap();
        assert_eq!(labels, [0, 1, 0, 1, 2]);
    }

    #[test]
    fn test_single_sample() {
        assert_eq!(fit_labels(&[&[1.0, 2.0]], 1).unwrap(), [0]);
    }

    #[test]
    fn test_nan_and_infinity() {
        assert!(fit_labels(&[&[1.0], &[f64::NAN], &[2.0]], 2).is_err());
        // `inf - inf` is NaN.
        assert!(fit_labels(&[&[f64::INFINITY], &[1.0], &[f64::INFINITY]], 2).is_err());
        // One infinite sample is farther than all others.
        let labels = fit_labels(&[&[1.0], &[f64::INFINITY], &[2.0]], 2).unwrap();
        assert_eq!(labels, [0, 1, 0]);
    }

    #[test]
    fn test_error_on_zero_clusters() {
        assert!(fit_labels(&[&[1.0], &[2.0]], 0).is_err());
    }

    #[test]
    fn test_n_clusters_equal_to_samples() {
        let data = vec![0.0, 0.0, 5.0, 5.0, 10.0, 10.0];
        let matrix = DenseMatrix::new(3, 2, data, false).unwrap();
        let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(3);
        let clustering = AgglomerativeClustering::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &matrix, parameters,
        )
        .unwrap();

        // Each point should be its own cluster. Sorting makes the test deterministic.
        let mut labels = clustering.labels;
        labels.sort();
        assert_eq!(labels, vec![0, 1, 2]);
    }

    #[test]
    fn test_one_cluster() {
        let data = vec![0.0, 0.0, 5.0, 5.0, 10.0, 10.0];
        let matrix = DenseMatrix::new(3, 2, data, false).unwrap();
        let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(1);
        let clustering = AgglomerativeClustering::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &matrix, parameters,
        )
        .unwrap();

        // All points should be in the same cluster.
        assert_eq!(clustering.labels, vec![0, 0, 0]);
    }

    #[test]
    fn test_error_on_too_many_clusters() {
        let data = vec![0.0, 0.0, 5.0, 5.0];
        let matrix = DenseMatrix::new(2, 2, data, false).unwrap();
        let parameters = AgglomerativeClusteringParameters::default().with_n_clusters(3);
        let result = AgglomerativeClustering::<f64, f64, DenseMatrix<f64>, Vec<f64>>::fit(
            &matrix, parameters,
        );

        assert!(result.is_err());
    }
}
