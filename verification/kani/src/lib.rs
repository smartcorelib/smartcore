//! Check the public Rust implementation against a rectangular test fixture.

/// Compare a valid coordinate with the independent fixture.
pub fn check_get(column_major: bool, row: usize, col: usize) {
    use smartcore::linalg::basic::{arrays::Array, matrix::DenseMatrix};

    // Keep the expected values independent of the production offset formula.
    let expected = [[1_u8, 2, 3], [4, 5, 6]];
    let storage = if column_major {
        vec![1_u8, 4, 2, 5, 3, 6]
    } else {
        vec![1_u8, 2, 3, 4, 5, 6]
    };
    let matrix = DenseMatrix::new(2, 3, storage, column_major).unwrap();
    assert_eq!(*matrix.get((row, col)), expected[row][col]);
}

#[cfg(kani)]
#[kani::proof]
fn rectangular_get() {
    let row: usize = kani::any();
    let col: usize = kani::any();
    kani::assume(row < 2 && col < 3);
    check_get(kani::any(), row, col);
}

#[test]
fn both_layouts() {
    for layout in [false, true] {
        for row in 0..2 {
            for col in 0..3 {
                check_get(layout, row, col);
            }
        }
    }
}
