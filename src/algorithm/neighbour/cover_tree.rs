//! # Cover Tree
//!
//! The Cover Tree data structure is specifically designed to facilitate the speed-up of a nearest neighbor search, see [KNN algorithms](../index.html).
//!
//! ```
//! use smartcore::algorithm::neighbour::cover_tree::*;
//! use smartcore::metrics::distance::Distance;
//!
//! #[derive(Clone)]
//! struct SimpleDistance {} // Our distance function
//!
//! impl Distance<i32> for SimpleDistance {
//!   fn distance(&self, a: &i32, b: &i32) -> f64 { // simple simmetrical scalar distance
//!     (a - b).abs() as f64
//!   }
//! }
//!
//! let data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9]; // data points
//!
//! let mut tree = CoverTree::new(data, SimpleDistance {}).unwrap();
//!
//! tree.find(&5, 3); // find 3 knn points from 5
//!
//! ```
use core::fmt::Debug;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::algorithm::sort::heap_select::HeapSelection;
use crate::error::{Failed, FailedError};
use crate::metrics::distance::Distance;

/// Implements Cover Tree algorithm
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
pub struct CoverTree<T, D: Distance<T>> {
    base: f64,
    inv_log_base: f64,
    distance: D,
    root: Node,
    data: Vec<T>,
    identical_excluded: bool,
}

impl<T, D: Distance<T>> PartialEq for CoverTree<T, D> {
    fn eq(&self, other: &Self) -> bool {
        if self.data.len() != other.data.len() {
            return false;
        }
        for i in 0..self.data.len() {
            if self.distance.distance(&self.data[i], &other.data[i]) != 0f64 {
                return false;
            }
        }
        true
    }
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug)]
struct Node {
    idx: usize,
    max_dist: f64,
    parent_dist: f64,
    children: Vec<Node>,
    _scale: i64,
}

#[derive(Debug)]
struct DistanceSet {
    idx: usize,
    dist: Vec<f64>,
}

impl<T: Debug + PartialEq, D: Distance<T>> CoverTree<T, D> {
    /// Construct a cover tree.
    /// * `data` - vector of data points to search for.
    /// * `distance` - distance metric to use for searching. This function should extend [`Distance`](../../../math/distance/index.html) interface.
    ///
    /// Returns an error if there is no point, or if a distance is not finite, for example
    /// because a value is NaN.
    pub fn new(data: Vec<T>, distance: D) -> Result<CoverTree<T, D>, Failed> {
        let base = 1.3f64;
        let root = Node {
            idx: 0,
            max_dist: 0f64,
            parent_dist: 0f64,
            children: Vec::new(),
            _scale: 0,
        };
        let mut tree = CoverTree {
            base,
            inv_log_base: 1f64 / base.ln(),
            distance,
            root,
            data,
            identical_excluded: false,
        };

        tree.build_cover_tree()?;

        Ok(tree)
    }

    /// Find k nearest neighbors of `p`
    /// * `p` - look for k nearest points to `p`
    /// * `k` - the number of nearest neighbors to return
    pub fn find(&self, p: &T, k: usize) -> Result<Vec<(usize, f64, &T)>, Failed> {
        if k == 0 {
            return Err(Failed::because(FailedError::FindFailed, "k should be > 0"));
        }

        if k > self.data.len() {
            return Err(Failed::because(
                FailedError::FindFailed,
                "k is > than the dataset size",
            ));
        }

        let e = self.get_data_value(self.root.idx);
        let mut d = self.finite_distance(e, p, FailedError::FindFailed)?;

        let mut current_cover_set: Vec<(f64, &Node)> = Vec::new();
        let mut zero_set: Vec<(f64, &Node)> = Vec::new();

        current_cover_set.push((d, &self.root));

        let mut heap = HeapSelection::with_capacity(k);
        heap.add(f64::MAX);

        let mut empty_heap = true;
        if !self.identical_excluded || self.get_data_value(self.root.idx) != p {
            heap.add(d);
            empty_heap = false;
        }

        // The loop below reports points only from child nodes, and the root of a
        // tree with one point has none.
        if self.root.children.is_empty() {
            zero_set.push((d, &self.root));
        }

        while !current_cover_set.is_empty() {
            let mut next_cover_set: Vec<(f64, &Node)> = Vec::new();
            for par in current_cover_set {
                let parent = par.1;
                for c in 0..parent.children.len() {
                    let child = &parent.children[c];
                    if c == 0 {
                        d = par.0;
                    } else {
                        let e = self.get_data_value(child.idx);
                        d = self.finite_distance(e, p, FailedError::FindFailed)?;
                    }

                    let upper_bound = if empty_heap {
                        f64::INFINITY
                    } else {
                        *heap.peek()
                    };
                    if self.can_contain(d, upper_bound, child) {
                        if c > 0
                            && d < upper_bound
                            && (!self.identical_excluded || self.get_data_value(child.idx) != p)
                        {
                            heap.add(d);
                        }

                        if !child.children.is_empty() {
                            next_cover_set.push((d, child));
                        } else if d <= upper_bound {
                            zero_set.push((d, child));
                        }
                    }
                }
            }
            current_cover_set = next_cover_set;
        }

        let mut neighbors: Vec<(usize, f64, &T)> = Vec::new();
        let upper_bound = *heap.peek();
        for ds in zero_set {
            if ds.0 <= upper_bound {
                let v = self.get_data_value(ds.1.idx);
                if !self.identical_excluded || v != p {
                    neighbors.push((ds.1.idx, ds.0, v));
                }
            }
        }

        if neighbors.len() > k {
            neighbors.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        Ok(neighbors.into_iter().take(k).collect())
    }

    /// Find all nearest neighbors within radius `radius` from `p`
    /// * `p` - look for k nearest points to `p`
    /// * `radius` - radius of the search
    pub fn find_radius(&self, p: &T, radius: f64) -> Result<Vec<(usize, f64, &T)>, Failed> {
        if radius <= 0f64 {
            return Err(Failed::because(
                FailedError::FindFailed,
                "radius should be > 0",
            ));
        }

        let mut neighbors: Vec<(usize, f64, &T)> = Vec::new();

        let mut current_cover_set: Vec<(f64, &Node)> = Vec::new();
        let mut zero_set: Vec<(f64, &Node)> = Vec::new();

        let e = self.get_data_value(self.root.idx);
        let mut d = self.finite_distance(e, p, FailedError::FindFailed)?;
        current_cover_set.push((d, &self.root));

        // See `find`: the root of a tree with one point has no children.
        if self.root.children.is_empty() && d <= radius {
            zero_set.push((d, &self.root));
        }

        while !current_cover_set.is_empty() {
            let mut next_cover_set: Vec<(f64, &Node)> = Vec::new();
            for par in current_cover_set {
                let parent = par.1;
                for c in 0..parent.children.len() {
                    let child = &parent.children[c];
                    if c == 0 {
                        d = par.0;
                    } else {
                        let e = self.get_data_value(child.idx);
                        d = self.finite_distance(e, p, FailedError::FindFailed)?;
                    }

                    if self.can_contain(d, radius, child) {
                        if !child.children.is_empty() {
                            next_cover_set.push((d, child));
                        } else if d <= radius {
                            zero_set.push((d, child));
                        }
                    }
                }
            }
            current_cover_set = next_cover_set;
        }

        for ds in zero_set {
            let v = self.get_data_value(ds.1.idx);
            if !self.identical_excluded || v != p {
                neighbors.push((ds.1.idx, ds.0, v));
            }
        }

        Ok(neighbors)
    }

    /// Returns `false` if the triangle inequality shows that all points below `node` are farther than `bound` from
    /// a point `p`, where `d` is the distance between `p` and the point of `node`.
    fn can_contain(&self, d: f64, bound: f64, node: &Node) -> bool {
        self.distance.to_metric(d)
            <= self.distance.to_metric(bound) + self.distance.to_metric(node.max_dist)
    }

    fn new_leaf(&self, idx: usize) -> Node {
        Node {
            idx,
            max_dist: 0f64,
            parent_dist: 0f64,
            children: Vec::new(),
            _scale: 100,
        }
    }

    fn build_cover_tree(&mut self) -> Result<(), Failed> {
        let mut point_set: Vec<DistanceSet> = Vec::new();
        let mut consumed_set: Vec<DistanceSet> = Vec::new();

        let Some(point) = self.data.first() else {
            return Err(Failed::fit("the data has no points"));
        };
        let idx = 0;
        let mut max_dist = -1f64;

        for i in 1..self.data.len() {
            let dist = self.finite_distance(point, &self.data[i], FailedError::FitFailed)?;
            let set = DistanceSet {
                idx: i,
                dist: vec![dist],
            };
            point_set.push(set);
            if dist > max_dist {
                max_dist = dist;
            }
        }

        self.root = self.batch_insert(
            idx,
            self.get_scale(max_dist),
            self.get_scale(max_dist),
            &mut point_set,
            &mut consumed_set,
        )?;
        Ok(())
    }

    fn batch_insert(
        &self,
        p: usize,
        max_scale: i64,
        top_scale: i64,
        point_set: &mut Vec<DistanceSet>,
        consumed_set: &mut Vec<DistanceSet>,
    ) -> Result<Node, Failed> {
        if point_set.is_empty() {
            Ok(self.new_leaf(p))
        } else {
            let max_dist = self.max(point_set);
            let next_scale = max_scale // bugfix i64::MIN - 1 causes overflow
                .checked_sub(1) // returns None if overflow
                .map(|s| s.min(self.get_scale(max_dist)))
                .unwrap_or(i64::MIN); // safely getting required value
            if next_scale == i64::MIN {
                let mut children: Vec<Node> = Vec::new();
                let mut leaf = self.new_leaf(p);
                children.push(leaf);
                while !point_set.is_empty() {
                    let set = point_set.remove(point_set.len() - 1);
                    leaf = self.new_leaf(set.idx);
                    children.push(leaf);
                    consumed_set.push(set);
                }
                Ok(Node {
                    idx: p,
                    max_dist: 0f64,
                    parent_dist: 0f64,
                    children,
                    _scale: 100,
                })
            } else {
                let mut far: Vec<DistanceSet> = Vec::new();
                self.split(point_set, &mut far, max_scale);

                let child = self.batch_insert(p, next_scale, top_scale, point_set, consumed_set)?;

                if point_set.is_empty() {
                    point_set.append(&mut far);
                    Ok(child)
                } else {
                    let mut children: Vec<Node> = vec![child];
                    let mut new_point_set: Vec<DistanceSet> = Vec::new();
                    let mut new_consumed_set: Vec<DistanceSet> = Vec::new();

                    while !point_set.is_empty() {
                        let set: DistanceSet = point_set.remove(point_set.len() - 1);

                        let new_dist = set.dist[set.dist.len() - 1];

                        self.dist_split(
                            point_set,
                            &mut new_point_set,
                            self.get_data_value(set.idx),
                            max_scale,
                        )?;
                        self.dist_split(
                            &mut far,
                            &mut new_point_set,
                            self.get_data_value(set.idx),
                            max_scale,
                        )?;

                        let mut new_child = self.batch_insert(
                            set.idx,
                            next_scale,
                            top_scale,
                            &mut new_point_set,
                            &mut new_consumed_set,
                        )?;
                        new_child.parent_dist = new_dist;

                        consumed_set.push(set);
                        children.push(new_child);

                        let fmax = self.get_cover_radius(max_scale);
                        for mut set in new_point_set.drain(0..) {
                            set.dist.remove(set.dist.len() - 1);
                            if set.dist[set.dist.len() - 1] <= fmax {
                                point_set.push(set);
                            } else {
                                far.push(set);
                            }
                        }

                        for mut set in new_consumed_set.drain(0..) {
                            set.dist.remove(set.dist.len() - 1);
                            consumed_set.push(set);
                        }
                    }

                    point_set.append(&mut far);

                    Ok(Node {
                        idx: p,
                        max_dist: self.max(consumed_set),
                        parent_dist: 0f64,
                        children,
                        _scale: (top_scale - max_scale),
                    })
                }
            }
        }
    }

    fn split(
        &self,
        point_set: &mut Vec<DistanceSet>,
        far_set: &mut Vec<DistanceSet>,
        max_scale: i64,
    ) {
        let fmax = self.get_cover_radius(max_scale);
        let mut new_set: Vec<DistanceSet> = Vec::new();
        for n in point_set.drain(0..) {
            if n.dist[n.dist.len() - 1] <= fmax {
                new_set.push(n);
            } else {
                far_set.push(n);
            }
        }

        point_set.append(&mut new_set);
    }

    fn dist_split(
        &self,
        point_set: &mut Vec<DistanceSet>,
        new_point_set: &mut Vec<DistanceSet>,
        new_point: &T,
        max_scale: i64,
    ) -> Result<(), Failed> {
        let fmax = self.get_cover_radius(max_scale);
        let mut new_set: Vec<DistanceSet> = Vec::new();
        for mut n in point_set.drain(0..) {
            let point = self.get_data_value(n.idx);
            let new_dist = self.finite_distance(new_point, point, FailedError::FitFailed)?;
            if new_dist <= fmax {
                n.dist.push(new_dist);
                new_point_set.push(n);
            } else {
                new_set.push(n);
            }
        }

        point_set.append(&mut new_set);
        Ok(())
    }

    /// Every distance of the tree. A distance that is not finite is an error.
    fn finite_distance(&self, a: &T, b: &T, error: FailedError) -> Result<f64, Failed> {
        let distance = self.distance.distance(a, b);
        if distance.is_finite() {
            Ok(distance)
        } else {
            Err(Failed::because(
                error,
                "the distance between two points is not finite",
            ))
        }
    }

    fn get_cover_radius(&self, s: i64) -> f64 {
        self.base.powf(s as f64)
    }

    fn get_data_value(&self, idx: usize) -> &T {
        &self.data[idx]
    }

    fn get_scale(&self, d: f64) -> i64 {
        if d == 0f64 {
            i64::MIN
        } else {
            (self.inv_log_base * d.ln()).ceil() as i64
        }
    }

    fn max(&self, distance_set: &[DistanceSet]) -> f64 {
        let mut max = 0f64;
        for n in distance_set {
            if max < n.dist[n.dist.len() - 1] {
                max = n.dist[n.dist.len() - 1];
            }
        }
        max
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::algorithm::neighbour::linear_search::LinearKNNSearch;
    use crate::metrics::distance::Distances;
    use crate::metrics::distance::cosine::{Cosine, MAX_PLAIN_SUM};

    #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
    #[derive(Debug, Clone)]
    struct SimpleDistance {}

    impl Distance<i32> for SimpleDistance {
        fn distance(&self, a: &i32, b: &i32) -> f64 {
            (a - b).abs() as f64
        }
    }

    #[derive(Debug, Clone)]
    struct SquaredDistance {}

    impl Distance<i32> for SquaredDistance {
        fn distance(&self, a: &i32, b: &i32) -> f64 {
            ((a - b) * (a - b)) as f64
        }

        fn to_metric(&self, distance: f64) -> f64 {
            distance.sqrt()
        }
    }

    fn sorted_distances<T>(neighbors: &[(usize, f64, &T)]) -> Vec<f64> {
        let mut distances: Vec<f64> = neighbors.iter().map(|n| n.1).collect();
        distances.sort_by(|a, b| a.partial_cmp(b).unwrap());
        distances
    }

    fn assert_equals_linear_search<T: Debug + PartialEq + Clone, D: Distance<T>>(
        data: &[T],
        distance: D,
        radius: f64,
    ) {
        let tree = CoverTree::new(data.to_vec(), distance.clone()).unwrap();
        let linear = LinearKNNSearch::new(data.to_vec(), distance).unwrap();

        for p in data {
            for k in [1, 3, 10] {
                assert_eq!(
                    sorted_distances(&linear.find(p, k).unwrap()),
                    sorted_distances(&tree.find(p, k).unwrap()),
                    "{k} neighbours of {p:?}"
                );
            }
            assert_eq!(
                sorted_distances(&linear.find_radius(p, radius).unwrap()),
                sorted_distances(&tree.find_radius(p, radius).unwrap()),
                "neighbours of {p:?} within {radius}"
            );
        }
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cover_tree_test() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];

        let tree = CoverTree::new(data, SimpleDistance {}).unwrap();

        let mut knn = tree.find(&5, 3).unwrap();
        knn.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let knn: Vec<usize> = knn.iter().map(|v| v.0).collect();
        assert_eq!(vec!(3, 4, 5), knn);

        // 4 and 6 are equally far: one of them is left out, not 5
        let knn = tree.find(&5, 2).unwrap();
        assert_eq!((5, 1.0), (*knn[0].2, knn[1].1));

        let mut knn = tree.find_radius(&5, 2.0).unwrap();
        knn.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let knn: Vec<i32> = knn.iter().map(|v| *v.2).collect();
        assert_eq!(vec!(3, 4, 5, 6, 7), knn);
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cover_tree_single_point() {
        let tree = CoverTree::new(vec![4], SimpleDistance {}).unwrap();

        assert_eq!(vec![(0, 1.0, &4)], tree.find(&5, 1).unwrap());
        assert_eq!(vec![(0, 1.0, &4)], tree.find_radius(&5, 1.0).unwrap());
        assert!(tree.find_radius(&5, 0.5).unwrap().is_empty());
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn cover_tree_single_point_saved_by_0_10_0() {
        let json = r#"{"base":1.3,"inv_log_base":3.8114946867084014,"distance":{},"root":{"idx":0,"max_dist":0.0,"parent_dist":0.0,"children":[],"_scale":100},"data":[4],"identical_excluded":false}"#;
        let tree: CoverTree<i32, SimpleDistance> = serde_json::from_str(json).unwrap();

        assert_eq!(vec![(0, 1.0, &4)], tree.find(&5, 1).unwrap());
        assert_eq!(vec![(0, 1.0, &4)], tree.find_radius(&5, 1.0).unwrap());
        assert!(tree.find_radius(&5, 0.5).unwrap().is_empty());
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cover_tree_cosine_equals_linear_search() {
        // The grid contains the zero vector and vectors with the same direction.
        let data: Vec<Vec<i32>> = (0..125).map(|i| vec![i / 25, (i / 5) % 5, i % 5]).collect();

        for radius in [0.01, 0.1, 0.5] {
            assert_equals_linear_search(&data, Cosine::new(), radius);
        }
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cover_tree_squared_distance_equals_linear_search() {
        let data: Vec<i32> = (0..60).map(|i| (i * i * 7) % 101).collect();

        for radius in [1.0, 25.0, 400.0] {
            assert_equals_linear_search(&data, SquaredDistance {}, radius);
        }
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn cover_tree_cosine_saved_by_0_10_0() {
        let json = r#"{"base":1.3,"inv_log_base":3.8114946867084014,"distance":{"_t":null},"root":{"idx":0,"max_dist":0.757464374963667,"parent_dist":0.0,"children":[{"idx":0,"max_dist":0.0,"parent_dist":0.0,"children":[],"_scale":100},{"idx":2,"max_dist":0.010050506338833531,"parent_dist":0.757464374963667,"children":[{"idx":2,"max_dist":0.0,"parent_dist":0.0,"children":[],"_scale":100},{"idx":1,"max_dist":0.0,"parent_dist":0.010050506338833531,"children":[],"_scale":100}],"_scale":16}],"_scale":0},"data":[[1.0,4.0],[7.0,1.0],[3.0,0.0]],"identical_excluded":false}"#;
        let tree: CoverTree<Vec<f64>, Cosine<f64>> = serde_json::from_str(json).unwrap();

        let nearest = tree.find(&vec![5., 4.], 1).unwrap();
        assert_eq!(1, nearest.len());
        assert_eq!(1, nearest[0].0);

        let within = tree.find_radius(&vec![5., 4.], 0.15).unwrap();
        assert_eq!(1, within.len());
        assert_eq!(1, within[0].0);
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    // x, y, z and the query are the vectors of the review on #693: for 100001 values, plain sums lose about 1e-11.
    // The other lengths are the longest row with plain sums and the shortest one with compensated sums.
    fn cover_tree_cosine_long_vectors_radius_equals_linear_search() {
        for n in [MAX_PLAIN_SUM, MAX_PLAIN_SUM + 1, 100_001] {
            let long = |tail: f64| {
                let mut v = vec![tail; n];
                v[0] = 1.0;
                v
            };
            let data = vec![long(1e-8), long(-1e-8), long(0.0)];
            let tree = CoverTree::new(data.clone(), Cosine::new()).unwrap();
            let linear = LinearKNNSearch::new(data.clone(), Cosine::new()).unwrap();
            let by_index = |found: Vec<(usize, f64, &Vec<f64>)>| {
                let mut indexes: Vec<usize> = found.iter().map(|n| n.0).collect();
                indexes.sort_unstable();
                indexes
            };

            // the last query is not in the tree
            let queries = [
                data[0].clone(),
                data[1].clone(),
                data[2].clone(),
                long(3e-9),
            ];
            for q in &queries {
                for radius in [1e-13, 1e-12, 5e-12, 1e-11, 2e-11, 4e-11, 1e-10] {
                    assert_eq!(
                        by_index(linear.find_radius(q, radius).unwrap()),
                        by_index(tree.find_radius(q, radius).unwrap()),
                        "{n} columns, radius {radius} around the vector ending in {}",
                        q[1]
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
    fn cover_tree_rejects_no_points_and_distances_that_are_not_finite() {
        let new = |data: &[f64]| {
            let data = data.iter().map(|v| vec![*v]).collect();
            CoverTree::new(data, Distances::euclidian())
        };
        assert!(new(&[]).is_err());

        let data = [0.0, 1.0, 2.0, 3.0];
        let trees = [new(&data[..1]).unwrap(), new(&data).unwrap()];
        // the distance to 1e300 overflows
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300] {
            for row in 0..data.len() {
                let mut data = data;
                data[row] = value;
                assert!(new(&data).is_err());
            }
            for tree in &trees {
                assert!(tree.find(&vec![value], 1).is_err());
                assert!(tree.find_radius(&vec![value], 1.0).is_err());
            }
        }

        // only the distance between 1e154 and -1e154 overflows, not the one to the root
        assert!(new(&[0.0, 1e154, -1e154]).is_err());
        let tree = new(&[0.0, 1e154]).unwrap();
        assert!(tree.find(&vec![-1e154], 2).is_err());
        assert!(tree.find_radius(&vec![-1e154], 1.0).is_err());
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn cover_tree_test1() {
        let data = vec![
            vec![1., 2.],
            vec![3., 4.],
            vec![5., 6.],
            vec![7., 8.],
            vec![9., 10.],
        ];

        let tree = CoverTree::new(data, Distances::euclidian()).unwrap();

        let mut knn = tree.find(&vec![1., 2.], 3).unwrap();
        knn.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let knn: Vec<usize> = knn.iter().map(|v| v.0).collect();

        assert_eq!(vec!(0, 1, 2), knn);
    }
    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(feature = "serde")]
    fn serde() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];

        let tree = CoverTree::new(data, SimpleDistance {}).unwrap();

        let deserialized_tree: CoverTree<i32, SimpleDistance> =
            serde_json::from_str(&serde_json::to_string(&tree).unwrap()).unwrap();

        assert_eq!(tree, deserialized_tree);
    }
}
