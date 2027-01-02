use num_traits::Num;

pub trait QuickArgSort {
    #[allow(dead_code)]
    fn quick_argsort_mut(&mut self) -> Vec<usize>;

    #[allow(dead_code)]
    fn quick_argsort(&self) -> Vec<usize>;
}

impl<T: Num + PartialOrd + Copy> QuickArgSort for Vec<T> {
    fn quick_argsort(&self) -> Vec<usize> {
        let mut v = self.clone();
        v.quick_argsort_mut()
    }

    fn quick_argsort_mut(&mut self) -> Vec<usize> {
        // A vector with at most one element is already sorted.
        if self.len() <= 1 {
            return (0..self.len()).collect();
        }
        let stack_size = 64;
        let mut jstack = -1;
        let mut l = 0;
        let mut istack = vec![0; stack_size];
        let mut ir = self.len() - 1;
        let mut index: Vec<usize> = (0..self.len()).collect();

        loop {
            if ir - l < 7 {
                for j in l + 1..=ir {
                    let a = self[j];
                    let b = index[j];
                    let mut i: i32 = (j - 1) as i32;
                    while i >= l as i32 {
                        if self[i as usize] <= a {
                            break;
                        }
                        self[(i + 1) as usize] = self[i as usize];
                        index[(i + 1) as usize] = index[i as usize];
                        i -= 1;
                    }
                    self[(i + 1) as usize] = a;
                    index[(i + 1) as usize] = b;
                }
                if jstack < 0 {
                    break;
                }
                ir = istack[jstack as usize];
                jstack -= 1;
                l = istack[jstack as usize];
                jstack -= 1;
            } else {
                let k = (l + ir) >> 1;
                self.swap(k, l + 1);
                index.swap(k, l + 1);
                if self[l] > self[ir] {
                    self.swap(l, ir);
                    index.swap(l, ir);
                }
                if self[l + 1] > self[ir] {
                    self.swap(l + 1, ir);
                    index.swap(l + 1, ir);
                }
                if self[l] > self[l + 1] {
                    self.swap(l, l + 1);
                    index.swap(l, l + 1);
                }
                let mut i = l + 1;
                let mut j = ir;
                let a = self[l + 1];
                let b = index[l + 1];
                loop {
                    loop {
                        i += 1;
                        if self[i] >= a {
                            break;
                        }
                    }
                    loop {
                        j -= 1;
                        if self[j] <= a {
                            break;
                        }
                    }
                    if j < i {
                        break;
                    }
                    self.swap(i, j);
                    index.swap(i, j);
                }
                self[l + 1] = self[j];
                self[j] = a;
                index[l + 1] = index[j];
                index[j] = b;
                jstack += 2;

                if jstack >= 64 {
                    panic!("stack size is too small.");
                }

                if ir - i + 1 >= j - l {
                    istack[jstack as usize] = ir;
                    istack[jstack as usize - 1] = i;
                    ir = j - 1;
                } else {
                    istack[jstack as usize] = j - 1;
                    istack[jstack as usize - 1] = l;
                    l = i;
                }
            }
        }

        index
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
    fn quick_argsort() {
        let arr1 = vec![0.3, 0.1, 0.2, 0.4, 0.9, 0.5, 0.7, 0.6, 0.8];
        assert_eq!(vec![1, 2, 0, 3, 5, 7, 6, 8, 4], arr1.quick_argsort());

        let arr2 = vec![
            0.2, 0.2, 0.2, 0.2, 0.2, 0.4, 0.3, 0.2, 0.2, 0.1, 1.4, 1.5, 1.5, 1.3, 1.5, 1.3, 1.6,
            1.0, 1.3, 1.4,
        ];
        assert_eq!(
            vec![
                9, 7, 1, 8, 0, 2, 4, 3, 6, 5, 17, 18, 15, 13, 19, 10, 14, 11, 12, 16
            ],
            arr2.quick_argsort()
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn quick_argsort_empty_and_single() {
        let empty: Vec<f64> = vec![];
        assert_eq!(empty.quick_argsort(), Vec::<usize>::new());

        let mut empty_mut: Vec<f64> = vec![];
        assert_eq!(empty_mut.quick_argsort_mut(), Vec::<usize>::new());

        assert_eq!(vec![42.0].quick_argsort(), vec![0]);
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn quick_argsort_is_valid_permutation() {
        use proptest::prelude::*;

        proptest!(
            |(arr in proptest::collection::vec(-100.0f64..100.0, 1..=20))|
            {
                let n = arr.len();
                let perm = arr.quick_argsort();
                prop_assert_eq!(perm.len(), n, "permutation length mismatch");

                // perm must be a permutation of 0..n
                let mut seen = vec![false; n];
                for &idx in &perm {
                    prop_assert!(idx < n, "index {idx} out of range");
                    prop_assert!(!std::mem::replace(&mut seen[idx], true),
                        "index {idx} appears twice");
                }

                // the values visited in permutation order must be non-decreasing
                for i in 1..n {
                    prop_assert!(arr[perm[i - 1]] <= arr[perm[i]],
                        "not sorted at position {i}");
                }
            }
        );
    }
}
