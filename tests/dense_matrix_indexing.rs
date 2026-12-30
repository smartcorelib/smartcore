use smartcore::linalg::basic::{arrays::Array, matrix::DenseMatrix};

#[test]
fn rectangular_get_both_layouts() {
    let expected = [[1_u8, 2, 3], [4, 5, 6]];
    for (column_major, storage) in [
        (false, vec![1, 2, 3, 4, 5, 6]),
        (true, vec![1, 4, 2, 5, 3, 6]),
    ] {
        let matrix = DenseMatrix::new(2, 3, storage, column_major).unwrap();
        for (row, values) in expected.iter().enumerate() {
            for (col, value) in values.iter().enumerate() {
                assert_eq!(matrix.get((row, col)), value);
            }
        }
    }
}
