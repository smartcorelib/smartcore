use core::fmt;
use core::fmt::{Debug, Display};
use core::ops::Range;
use core::slice::Iter;

use approx::{AbsDiffEq, RelativeEq};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::linalg::basic::arrays::{
    Array, Array2, ArrayView1, ArrayView2, MutArray, MutArrayView2,
};
use crate::linalg::traits::cholesky::CholeskyDecomposable;
use crate::linalg::traits::evd::EVDDecomposable;
use crate::linalg::traits::lu::LUDecomposable;
use crate::linalg::traits::qr::QRDecomposable;
use crate::linalg::traits::stats::{MatrixPreprocessing, MatrixStats};
use crate::linalg::traits::svd::SVDDecomposable;
use crate::numbers::basenum::Number;
use crate::numbers::realnum::RealNumber;

use crate::error::Failed;

/// Build a streaming mutable iterator over the elements of `values` in the
/// order defined by `(axis, column_major, stride, nrows, ncols)`, **safely**
/// (no `unsafe`).
///
/// The desired offsets are computed from `(axis, column_major, stride)` exactly
/// as the old raw-pointer implementation did. Then, instead of `ptr.add(off)`,
/// the disjoint `&mut T` references are extracted at those offsets by walking
/// the slice with `split_first_mut` in sorted-offset order and reassembling into
/// the yield order. This handles both the owned-matrix case (`values.len() ==
/// nrows*ncols`) and strided-view case (`values.len() > nrows*ncols` because
/// the sub-slice spans gaps). The traversal order is identical to the previous
/// raw-pointer implementation; only the borrow-proving mechanism changes.
///
/// Debug-only checks verify the computed offsets are in-bounds and distinct
/// (mirroring the old `#[cfg(debug_assertions)]` aliasing checks).
fn ordered_iter_mut<'b, T>(
    values: &'b mut [T],
    stride: usize,
    nrows: usize,
    ncols: usize,
    column_major: bool,
    axis: u8,
) -> Box<dyn Iterator<Item = &'b mut T> + 'b>
where
    T: Debug + Display + Copy + Sized,
{
    assert!(
        axis == 0 || axis == 1,
        "For two dimensional array `axis` should be either 0 or 1"
    );

    let off = |r: usize, c: usize| {
        if column_major {
            r + c * stride
        } else {
            r * stride + c
        }
    };

    let desired: Vec<usize> = match axis {
        0 => (0..nrows)
            .flat_map(|r| (0..ncols).map(move |c| off(r, c)))
            .collect(),
        _ => (0..ncols)
            .flat_map(|c| (0..nrows).map(move |r| off(r, c)))
            .collect(),
    };

    let n = desired.len();
    debug_assert_eq!(n, nrows * ncols);
    #[cfg(debug_assertions)]
    {
        let len = values.len();
        for &o in &desired {
            assert!(
                o < len,
                "iterator_mut: offset {o} out of bounds (len={len})"
            );
        }
    }

    // Fast path: the desired order is the natural storage order, so the slice
    // iterator already yields refs in the right order with no allocation.
    let is_identity = desired.iter().enumerate().all(|(i, &o)| o == i);
    if is_identity {
        return Box::new(values.iter_mut().take(n));
    }

    // General path: extract `n` disjoint refs at the desired offsets by walking
    // the slice with `split_first_mut` in sorted-offset order, then reorder
    // into the yield order. Safe because each `split_first_mut` borrows a
    // disjoint portion; the borrow checker proves non-aliasing.
    let mut sorted: Vec<(usize, usize)> =
        desired.iter().enumerate().map(|(i, &o)| (o, i)).collect();
    sorted.sort_unstable_by_key(|&(o, _)| o);
    // Duplicate check on the sorted offsets instead of a `HashSet`, so that
    // this check works with `alloc` only (no `std` hash collections).
    #[cfg(debug_assertions)]
    assert_distinct_offsets(&sorted);

    let mut result: Vec<Option<&'b mut T>> = (0..n).map(|_| None).collect();
    let mut rest = values;
    let mut prev = 0usize;
    for &(offset, idx) in &sorted {
        rest = rest.split_at_mut(offset - prev).1;
        let (target, remainder) = rest.split_first_mut().expect("non-empty");
        result[idx] = Some(target);
        rest = remainder;
        prev = offset + 1;
    }

    Box::new(result.into_iter().map(|r| r.expect("filled")))
}

/// Panics if an offset occurs more than once in `sorted`, which must be
/// sorted by offset.
#[cfg(any(debug_assertions, test))]
fn assert_distinct_offsets(sorted: &[(usize, usize)]) {
    if let Some(w) = sorted.windows(2).find(|w| w[0].0 == w[1].0) {
        panic!("iterator_mut: aliasing detected at offset {}", w[0].0);
    }
}

/// Dense matrix
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
pub struct DenseMatrix<T> {
    ncols: usize,
    nrows: usize,
    values: Vec<T>,
    column_major: bool,
}

/// View on dense matrix
#[derive(Debug, Clone)]
pub struct DenseMatrixView<'a, T: Debug + Display + Copy + Sized> {
    values: &'a [T],
    stride: usize,
    nrows: usize,
    ncols: usize,
    column_major: bool,
}

/// Mutable view on dense matrix
#[derive(Debug)]
pub struct DenseMatrixMutView<'a, T: Debug + Display + Copy + Sized> {
    values: &'a mut [T],
    stride: usize,
    nrows: usize,
    ncols: usize,
    column_major: bool,
}

impl<'a, T: Debug + Display + Copy + Sized> DenseMatrixView<'a, T> {
    fn new(
        m: &'a DenseMatrix<T>,
        vrows: Range<usize>,
        vcols: Range<usize>,
    ) -> Result<Self, Failed> {
        if !m.is_valid_view(m.shape().0, m.shape().1, &vrows, &vcols) {
            Err(m.view_error(&vrows, &vcols))
        } else {
            let (start, end, stride) =
                m.stride_range(m.shape().0, m.shape().1, &vrows, &vcols, m.column_major);

            Ok(DenseMatrixView {
                values: &m.values[start..end],
                stride,
                nrows: vrows.end - vrows.start,
                ncols: vcols.end - vcols.start,
                column_major: m.column_major,
            })
        }
    }

    fn iter<'b>(&'b self, axis: u8) -> Box<dyn Iterator<Item = &'b T> + 'b> {
        assert!(
            axis == 1 || axis == 0,
            "For two dimensional array `axis` should be either 0 or 1"
        );
        match axis {
            0 => Box::new(
                (0..self.nrows).flat_map(move |r| (0..self.ncols).map(move |c| self.get((r, c)))),
            ),
            _ => Box::new(
                (0..self.ncols).flat_map(move |c| (0..self.nrows).map(move |r| self.get((r, c)))),
            ),
        }
    }
}

impl<T: Debug + Display + Copy + Sized> fmt::Display for DenseMatrixView<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "DenseMatrix: nrows: {:?}, ncols: {:?}",
            self.nrows, self.ncols
        )?;
        writeln!(f, "column_major: {:?}", self.column_major)?;
        self.display(f)
    }
}

impl<'a, T: Debug + Display + Copy + Sized> DenseMatrixMutView<'a, T> {
    fn new(
        m: &'a mut DenseMatrix<T>,
        vrows: Range<usize>,
        vcols: Range<usize>,
    ) -> Result<Self, Failed> {
        if !m.is_valid_view(m.shape().0, m.shape().1, &vrows, &vcols) {
            Err(m.view_error(&vrows, &vcols))
        } else {
            let (start, end, stride) =
                m.stride_range(m.shape().0, m.shape().1, &vrows, &vcols, m.column_major);

            Ok(DenseMatrixMutView {
                values: &mut m.values[start..end],
                stride,
                nrows: vrows.end - vrows.start,
                ncols: vcols.end - vcols.start,
                column_major: m.column_major,
            })
        }
    }

    fn iter<'b>(&'b self, axis: u8) -> Box<dyn Iterator<Item = &'b T> + 'b> {
        assert!(
            axis == 1 || axis == 0,
            "For two dimensional array `axis` should be either 0 or 1"
        );
        match axis {
            0 => Box::new(
                (0..self.nrows).flat_map(move |r| (0..self.ncols).map(move |c| self.get((r, c)))),
            ),
            _ => Box::new(
                (0..self.ncols).flat_map(move |c| (0..self.nrows).map(move |r| self.get((r, c)))),
            ),
        }
    }

    fn iter_mut<'b>(&'b mut self, axis: u8) -> Box<dyn Iterator<Item = &'b mut T> + 'b> {
        ordered_iter_mut(
            self.values,
            self.stride,
            self.nrows,
            self.ncols,
            self.column_major,
            axis,
        )
    }
}

impl<T: Debug + Display + Copy + Sized> fmt::Display for DenseMatrixMutView<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "DenseMatrix: nrows: {:?}, ncols: {:?}",
            self.nrows, self.ncols
        )?;
        writeln!(f, "column_major: {:?}", self.column_major)?;
        self.display(f)
    }
}

impl<T: Debug + Display + Copy + Sized> DenseMatrix<T> {
    /// Create new instance of `DenseMatrix` without copying data.
    /// `values` should be in column-major order.
    pub fn new(
        nrows: usize,
        ncols: usize,
        values: Vec<T>,
        column_major: bool,
    ) -> Result<Self, Failed> {
        let data_len = values.len();
        let expected_len = nrows.checked_mul(ncols).ok_or_else(|| {
            Failed::input(&format!(
                "The specified shape: (cols: {ncols}, rows: {nrows}) overflows element count"
            ))
        })?;
        if expected_len != data_len {
            Err(Failed::input(&format!(
                "The specified shape: (cols: {ncols}, rows: {nrows}) does not align with data len: {data_len}"
            )))
        } else {
            Ok(DenseMatrix {
                ncols,
                nrows,
                values,
                column_major,
            })
        }
    }

    /// New instance of `DenseMatrix` from 2d array.
    pub fn from_2d_array(values: &[&[T]]) -> Result<Self, Failed> {
        DenseMatrix::from_2d_vec(&values.iter().map(|row| Vec::from(*row)).collect())
    }

    /// New instance of `DenseMatrix` from 2d vector.
    ///
    /// Returns `Err` if the input is empty **or** if any row has a different
    /// length than the first row (jagged / ragged arrays are not supported).
    #[expect(clippy::ptr_arg)]
    pub fn from_2d_vec(values: &Vec<Vec<T>>) -> Result<Self, Failed> {
        if values.is_empty() || values[0].is_empty() {
            return Err(Failed::input(
                "The 2d vec provided is empty; cannot instantiate the matrix",
            ));
        }

        let nrows = values.len();
        let ncols = values[0].len();

        // Reject jagged arrays: every row must have exactly `ncols` elements.
        for (i, row) in values.iter().enumerate() {
            if row.len() != ncols {
                return Err(Failed::input(&format!(
                    "Row {i} has length {} but row 0 has length {ncols}; \
                     jagged arrays are not supported",
                    row.len()
                )));
            }
        }

        // Defensive guard: for sized T the rows are already in memory, so nrows * ncols cannot overflow in practice.
        let total_len = nrows.checked_mul(ncols).ok_or_else(|| {
            Failed::input(&format!(
                "The specified shape: (cols: {ncols}, rows: {nrows}) overflows element count"
            ))
        })?;
        let mut m_values = Vec::with_capacity(total_len);

        for c in 0..ncols {
            for r in values.iter().take(nrows) {
                m_values.push(r[c])
            }
        }

        DenseMatrix::new(nrows, ncols, m_values, true)
    }

    /// Iterate over values of matrix
    pub fn iter(&self) -> Iter<'_, T> {
        self.values.iter()
    }

    /// Check if the size of the requested view is bounded to matrix rows/cols count.
    fn is_valid_view(
        &self,
        n_rows: usize,
        n_cols: usize,
        vrows: &Range<usize>,
        vcols: &Range<usize>,
    ) -> bool {
        vrows.start <= vrows.end
            && vcols.start <= vcols.end
            && vrows.end <= n_rows
            && vcols.end <= n_cols
    }

    /// The error for a view that is not valid. It gives the requested ranges and the shape of the matrix.
    ///
    /// The text gives the columns first, as the error of [`DenseMatrix::new`] does. The arguments
    /// are in the usual order, rows first.
    fn view_error(&self, vrows: &Range<usize>, vcols: &Range<usize>) -> Failed {
        Failed::input(&format!(
            "The specified view: (cols: {vcols:?}, rows: {vrows:?}) is outside of the matrix range: (cols: {}, rows: {})",
            self.ncols, self.nrows
        ))
    }

    /// Compute the range of the requested view: start, end, size of the slice.
    fn stride_range(
        &self,
        n_rows: usize,
        n_cols: usize,
        vrows: &Range<usize>,
        vcols: &Range<usize>,
        column_major: bool,
    ) -> (usize, usize, usize) {
        let (start, end, stride) = if column_major {
            let start = vrows
                .start
                .checked_add(
                    vcols
                        .start
                        .checked_mul(n_rows)
                        .expect("stride_range: integer overflow in start (column_major)"),
                )
                .expect("stride_range: integer overflow in start (column_major)");
            let end = vrows
                .end
                .checked_add(
                    vcols
                        .end
                        .checked_sub(1)
                        .expect("stride_range: vcols.end underflow (column_major)")
                        .checked_mul(n_rows)
                        .expect("stride_range: integer overflow in end (column_major)"),
                )
                .expect("stride_range: integer overflow in end (column_major)");
            (start, end, n_rows)
        } else {
            let start = vrows
                .start
                .checked_mul(n_cols)
                .expect("stride_range: integer overflow in start (row_major)")
                .checked_add(vcols.start)
                .expect("stride_range: integer overflow in start (row_major)");
            let end = vrows
                .end
                .checked_sub(1)
                .expect("stride_range: vrows.end underflow (row_major)")
                .checked_mul(n_cols)
                .expect("stride_range: integer overflow in end (row_major)")
                .checked_add(vcols.end)
                .expect("stride_range: integer overflow in end (row_major)");
            (start, end, n_cols)
        };
        (start, end, stride)
    }
}

impl<T: Debug + Display + Copy + Sized> fmt::Display for DenseMatrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "DenseMatrix: nrows: {:?}, ncols: {:?}",
            self.nrows, self.ncols
        )?;
        writeln!(f, "column_major: {:?}", self.column_major)?;
        self.display(f)
    }
}

impl<T: Debug + Display + Copy + Sized + PartialEq> PartialEq for DenseMatrix<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.ncols != other.ncols || self.nrows != other.nrows {
            return false;
        }

        let len = self.values.len();
        let other_len = other.values.len();

        if len != other_len {
            return false;
        }

        match self.column_major == other.column_major {
            true => self
                .values
                .iter()
                .zip(other.values.iter())
                .all(|(&v1, v2)| v1.eq(v2)),
            false => self
                .iterator(0)
                .zip(other.iterator(0))
                .all(|(&v1, v2)| v1.eq(v2)),
        }
    }
}

impl<T: Number + RealNumber + AbsDiffEq> AbsDiffEq for DenseMatrix<T>
where
    T::Epsilon: Copy,
{
    type Epsilon = T::Epsilon;

    fn default_epsilon() -> T::Epsilon {
        T::default_epsilon()
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: T::Epsilon) -> bool {
        if self.ncols != other.ncols || self.nrows != other.nrows {
            false
        } else {
            self.values
                .iter()
                .zip(other.values.iter())
                .all(|(v1, v2)| T::abs_diff_eq(v1, v2, epsilon))
        }
    }
}

impl<T: Number + RealNumber + RelativeEq> RelativeEq for DenseMatrix<T>
where
    T::Epsilon: Copy,
{
    fn default_relative_epsilon() -> T::Epsilon {
        T::default_relative_epsilon()
    }

    fn default_max_relative() -> T::Epsilon {
        T::default_max_relative()
    }

    fn relative_eq(&self, other: &Self, epsilon: T::Epsilon, max_relative: T::Epsilon) -> bool {
        if self.ncols != other.ncols || self.nrows != other.nrows {
            false
        } else {
            self.iterator(0)
                .zip(other.iterator(0))
                .all(|(v1, v2)| T::relative_eq(v1, v2, epsilon, max_relative))
        }
    }
}

impl<T: Debug + Display + Copy + Sized> Array<T, (usize, usize)> for DenseMatrix<T> {
    fn get(&self, pos: (usize, usize)) -> &T {
        let (row, col) = pos;

        if row >= self.nrows || col >= self.ncols {
            panic!(
                "Invalid index ({},{}) for {}x{} matrix",
                row, col, self.nrows, self.ncols
            );
        }
        if self.column_major {
            &self.values[col * self.nrows + row]
        } else {
            &self.values[col + self.ncols * row]
        }
    }

    fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    fn is_empty(&self) -> bool {
        self.ncols < 1 || self.nrows < 1
    }

    fn iterator<'b>(&'b self, axis: u8) -> Box<dyn Iterator<Item = &'b T> + 'b> {
        assert!(
            axis == 1 || axis == 0,
            "For two dimensional array `axis` should be either 0 or 1"
        );
        match axis {
            0 => Box::new(
                (0..self.nrows).flat_map(move |r| (0..self.ncols).map(move |c| self.get((r, c)))),
            ),
            _ => Box::new(
                (0..self.ncols).flat_map(move |c| (0..self.nrows).map(move |r| self.get((r, c)))),
            ),
        }
    }
}

impl<T: Debug + Display + Copy + Sized> MutArray<T, (usize, usize)> for DenseMatrix<T> {
    fn set(&mut self, pos: (usize, usize), x: T) {
        if self.column_major {
            self.values[pos.1 * self.nrows + pos.0] = x;
        } else {
            self.values[pos.1 + pos.0 * self.ncols] = x;
        }
    }

    fn iterator_mut<'b>(&'b mut self, axis: u8) -> Box<dyn Iterator<Item = &'b mut T> + 'b> {
        let (nrows, ncols) = self.shape();
        // For an owned matrix the storage stride is nrows (column-major) or
        // ncols (row-major); pass that to the shared safe helper. The traversal
        // order and offset formula are identical to the previous raw-pointer
        // implementation — only the borrow-proving mechanism changes.
        let stride = if self.column_major { nrows } else { ncols };
        ordered_iter_mut(
            &mut self.values,
            stride,
            nrows,
            ncols,
            self.column_major,
            axis,
        )
    }
}

impl<T: Debug + Display + Copy + Sized> ArrayView2<T> for DenseMatrix<T> {}

impl<T: Debug + Display + Copy + Sized> MutArrayView2<T> for DenseMatrix<T> {}

impl<T: Debug + Display + Copy + Sized> Array2<T> for DenseMatrix<T> {
    fn get_row<'a>(&'a self, row: usize) -> Box<dyn ArrayView1<T> + 'a> {
        Box::new(DenseMatrixView::new(self, row..row + 1, 0..self.ncols).unwrap())
    }

    fn get_col<'a>(&'a self, col: usize) -> Box<dyn ArrayView1<T> + 'a> {
        Box::new(DenseMatrixView::new(self, 0..self.nrows, col..col + 1).unwrap())
    }

    fn slice<'a>(&'a self, rows: Range<usize>, cols: Range<usize>) -> Box<dyn ArrayView2<T> + 'a> {
        Box::new(DenseMatrixView::new(self, rows, cols).unwrap())
    }

    fn slice_mut<'a>(
        &'a mut self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Box<dyn MutArrayView2<T> + 'a>
    where
        Self: Sized,
    {
        Box::new(DenseMatrixMutView::new(self, rows, cols).unwrap())
    }

    fn fill(nrows: usize, ncols: usize, value: T) -> Self {
        DenseMatrix::new(nrows, ncols, vec![value; nrows * ncols], true).unwrap()
    }

    fn from_iterator<I: Iterator<Item = T>>(iter: I, nrows: usize, ncols: usize, axis: u8) -> Self {
        DenseMatrix::new(nrows, ncols, iter.collect(), axis != 0).unwrap()
    }

    fn transpose(&self) -> Self {
        let mut m = self.clone();
        m.ncols = self.nrows;
        m.nrows = self.ncols;
        m.column_major = !self.column_major;
        m
    }
}

impl<T: Number + RealNumber> QRDecomposable<T> for DenseMatrix<T> {}
impl<T: Number + RealNumber> CholeskyDecomposable<T> for DenseMatrix<T> {}
impl<T: Number + RealNumber> EVDDecomposable<T> for DenseMatrix<T> {}
impl<T: Number + RealNumber> LUDecomposable<T> for DenseMatrix<T> {}
impl<T: Number + RealNumber> SVDDecomposable<T> for DenseMatrix<T> {}

impl<T: Debug + Display + Copy + Sized> Array<T, (usize, usize)> for DenseMatrixView<'_, T> {
    fn get(&self, pos: (usize, usize)) -> &T {
        if self.column_major {
            &self.values[pos.0 + pos.1 * self.stride]
        } else {
            &self.values[pos.0 * self.stride + pos.1]
        }
    }

    fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    fn iterator<'b>(&'b self, axis: u8) -> Box<dyn Iterator<Item = &'b T> + 'b> {
        self.iter(axis)
    }
}

impl<T: Debug + Display + Copy + Sized> Array<T, usize> for DenseMatrixView<'_, T> {
    fn get(&self, i: usize) -> &T {
        if self.nrows == 1 {
            if self.column_major {
                &self.values[i * self.stride]
            } else {
                &self.values[i]
            }
        } else if self.ncols == 1 || (!self.column_major && self.nrows == 1) {
            if self.column_major {
                &self.values[i]
            } else {
                &self.values[i * self.stride]
            }
        } else {
            panic!("This is neither a column nor a row");
        }
    }

    fn shape(&self) -> usize {
        if self.nrows == 1 {
            self.ncols
        } else if self.ncols == 1 {
            self.nrows
        } else {
            panic!("This is neither a column nor a row");
        }
    }

    fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    fn iterator<'b>(&'b self, axis: u8) -> Box<dyn Iterator<Item = &'b T> + 'b> {
        self.iter(axis)
    }
}

impl<T: Debug + Display + Copy + Sized> ArrayView2<T> for DenseMatrixView<'_, T> {}

impl<T: Debug + Display + Copy + Sized> ArrayView1<T> for DenseMatrixView<'_, T> {}

impl<T: Debug + Display + Copy + Sized> Array<T, (usize, usize)> for DenseMatrixMutView<'_, T> {
    fn get(&self, pos: (usize, usize)) -> &T {
        if self.column_major {
            &self.values[pos.0 + pos.1 * self.stride]
        } else {
            &self.values[pos.0 * self.stride + pos.1]
        }
    }

    fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    fn iterator<'b>(&'b self, axis: u8) -> Box<dyn Iterator<Item = &'b T> + 'b> {
        self.iter(axis)
    }
}

impl<T: Debug + Display + Copy + Sized> MutArray<T, (usize, usize)> for DenseMatrixMutView<'_, T> {
    fn set(&mut self, pos: (usize, usize), x: T) {
        if self.column_major {
            self.values[pos.0 + pos.1 * self.stride] = x;
        } else {
            self.values[pos.0 * self.stride + pos.1] = x;
        }
    }

    fn iterator_mut<'b>(&'b mut self, axis: u8) -> Box<dyn Iterator<Item = &'b mut T> + 'b> {
        self.iter_mut(axis)
    }
}

impl<T: Debug + Display + Copy + Sized> MutArrayView2<T> for DenseMatrixMutView<'_, T> {}

impl<T: Debug + Display + Copy + Sized> ArrayView2<T> for DenseMatrixMutView<'_, T> {}

impl<T: RealNumber> MatrixStats<T> for DenseMatrix<T> {}

impl<T: RealNumber> MatrixPreprocessing<T> for DenseMatrix<T> {}

#[cfg(test)]
#[warn(clippy::reversed_empty_ranges)]
mod tests {
    use super::*;
    use approx::relative_eq;

    #[test]
    fn test_instantiate_from_2d() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]);
        assert!(x.is_ok());
    }
    #[test]
    fn test_instantiate_from_2d_empty() {
        let input: &[&[f64]] = &[&[]];
        let x = DenseMatrix::from_2d_array(input);
        assert!(x.is_err());
    }
    #[test]
    fn test_instantiate_from_2d_empty2() {
        let input: &[&[f64]] = &[&[], &[]];
        let x = DenseMatrix::from_2d_array(input);
        assert!(x.is_err());
    }

    #[test]
    fn test_from_2d_vec_jagged_returns_err() {
        let jagged = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0], vec![6.0, 7.0, 8.0]];
        let result = DenseMatrix::from_2d_vec(&jagged);
        assert!(
            result.is_err(),
            "from_2d_vec should return Err for jagged arrays"
        );
        let msg = format!("{:?}", result.unwrap_err());
        assert!(
            msg.contains("jagged"),
            "error message should mention 'jagged': {msg}"
        );
    }

    #[test]
    fn test_from_2d_vec_uniform_ok() {
        let uniform = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let result = DenseMatrix::from_2d_vec(&uniform);
        assert!(result.is_ok(), "uniform 2d vec should succeed");
    }

    #[test]
    fn test_instantiate_ok_view1() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let v = DenseMatrixView::new(&x, 0..2, 0..2);
        assert!(v.is_ok());
    }
    #[test]
    fn test_instantiate_ok_view2() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let v = DenseMatrixView::new(&x, 0..3, 0..3);
        assert!(v.is_ok());
    }
    #[test]
    fn test_instantiate_ok_view3() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let v = DenseMatrixView::new(&x, 2..3, 0..3);
        assert!(v.is_ok());
    }
    #[test]
    fn test_instantiate_ok_view4() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let v = DenseMatrixView::new(&x, 3..3, 0..3);
        assert!(v.is_ok());
    }
    #[test]
    fn test_instantiate_err_view1() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let v = DenseMatrixView::new(&x, 3..4, 0..3);
        assert!(v.is_err());
    }
    #[test]
    fn test_instantiate_err_view2() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let v = DenseMatrixView::new(&x, 0..3, 3..4);
        assert!(v.is_err());
    }
    #[test]
    fn test_instantiate_err_view3() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        #[expect(clippy::reversed_empty_ranges)]
        let v = DenseMatrixView::new(&x, 0..3, 4..3);
        assert!(v.is_err());
    }

    #[test]
    fn test_shape_errors_give_the_sizes() {
        let err = DenseMatrix::new(2, 3, vec![1.; 5], false).unwrap_err();
        let expected = "(cols: 3, rows: 2) does not align with data len: 5";
        assert!(err.to_string().ends_with(expected), "{err}");

        let mut x = DenseMatrix::new(2, 3, vec![1.; 6], false).unwrap();
        let expected =
            "(cols: 1..4, rows: 0..2) is outside of the matrix range: (cols: 3, rows: 2)";
        let err = DenseMatrixView::new(&x, 0..2, 1..4).err().unwrap();
        assert!(err.to_string().ends_with(expected), "{err}");
        let err = DenseMatrixMutView::new(&mut x, 0..2, 1..4).err().unwrap();
        assert!(err.to_string().ends_with(expected), "{err}");
    }

    #[test]
    #[should_panic(
        expected = "(cols: 1..4, rows: 0..2) is outside of the matrix range: (cols: 3, rows: 2)"
    )]
    fn test_slice_outside_of_the_matrix_gives_the_sizes() {
        let x = DenseMatrix::new(2, 3, vec![1.; 6], false).unwrap();
        x.slice(0..2, 1..4);
    }

    #[test]
    #[should_panic(
        expected = "(cols: 0..3, rows: 2..3) is outside of the matrix range: (cols: 3, rows: 2)"
    )]
    fn test_get_row_outside_of_the_matrix_gives_the_sizes() {
        let x = DenseMatrix::new(2, 3, vec![1.; 6], false).unwrap();
        x.get_row(2);
    }

    #[test]
    fn test_is_empty_view_not_empty() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2.], &[3., 4.]]).unwrap();
        let v = DenseMatrixView::new(&x, 0..2, 0..2).unwrap();
        // DenseMatrixView implements Array<T,(usize,usize)> AND Array<T,usize>.
        // Both impls expose is_empty, so we must use fully-qualified syntax to
        // select the 2-D shape variant and avoid E0283.
        assert!(
            !<DenseMatrixView<'_, f64> as Array<f64, (usize, usize)>>::is_empty(&v),
            "2x2 view should not be empty"
        );
    }

    #[test]
    fn test_is_empty_mut_view_not_empty() {
        let mut x = DenseMatrix::from_2d_array(&[&[1., 2.], &[3., 4.]]).unwrap();
        let v = DenseMatrixMutView::new(&mut x, 0..2, 0..2).unwrap();
        assert!(
            !<DenseMatrixMutView<'_, f64> as Array<f64, (usize, usize)>>::is_empty(&v),
            "2x2 mut view should not be empty"
        );
    }

    #[test]
    fn test_display() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();

        println!("{}", x);
    }

    #[test]
    fn test_get_row_col() {
        let x = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();

        assert_eq!(15.0, x.get_col(1).sum());
        assert_eq!(15.0, x.get_row(1).sum());
        assert_eq!(81.0, x.get_col(1).dot(&(*x.get_row(1))));
    }

    #[test]
    fn test_row_major() {
        let mut x = DenseMatrix::new(2, 3, vec![1, 2, 3, 4, 5, 6], false).unwrap();

        assert_eq!(5, *x.get_col(1).get(1));
        assert_eq!(7, x.get_col(1).sum());
        assert_eq!(5, *x.get_row(1).get(1));
        assert_eq!(15, x.get_row(1).sum());
        x.slice_mut(0..2, 1..2)
            .iterator_mut(0)
            .for_each(|v| *v += 2);
        assert_eq!(vec![1, 4, 3, 4, 7, 6], *x.values);
    }

    #[test]
    fn test_assert_distinct_offsets() {
        assert_distinct_offsets(&[]);
        assert_distinct_offsets(&[(0, 0), (1, 1), (2, 2)]);
    }

    #[test]
    #[should_panic(expected = "iterator_mut: aliasing detected at offset 1")]
    fn test_assert_distinct_offsets_detects_duplicate() {
        assert_distinct_offsets(&[(0, 0), (1, 2), (1, 1), (3, 3)]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "iterator_mut: aliasing detected at offset 1")]
    fn test_ordered_iter_mut_detects_aliasing() {
        // stride 1 < ncols 2: offsets of row 0 and row 1 overlap.
        let mut values = vec![0, 1, 2];
        let _ = ordered_iter_mut(&mut values, 1, 2, 2, false, 0);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "iterator_mut: offset 3 out of bounds (len=3)")]
    fn test_ordered_iter_mut_detects_out_of_bounds() {
        let mut values = vec![0, 1, 2];
        let _ = ordered_iter_mut(&mut values, 2, 2, 2, false, 0);
    }

    #[test]
    fn test_get_slice() {
        let x = DenseMatrix::from_2d_array(&[&[1, 2, 3], &[4, 5, 6], &[7, 8, 9], &[10, 11, 12]])
            .unwrap();

        assert_eq!(
            vec![4, 5, 6],
            DenseMatrix::from_slice(&(*x.slice(1..2, 0..3))).values
        );
        let second_row: Vec<i32> = x.slice(1..2, 0..3).iterator(0).copied().collect();
        assert_eq!(vec![4, 5, 6], second_row);
        let second_col: Vec<i32> = x.slice(0..3, 1..2).iterator(0).copied().collect();
        assert_eq!(vec![2, 5, 8], second_col);
    }

    #[test]
    fn test_iter_mut() {
        let mut x = DenseMatrix::from_2d_array(&[&[1, 2, 3], &[4, 5, 6], &[7, 8, 9]]).unwrap();

        assert_eq!(vec![1, 4, 7, 2, 5, 8, 3, 6, 9], x.values);
        // add +2 to some elements
        x.slice_mut(1..2, 0..3)
            .iterator_mut(0)
            .for_each(|v| *v += 2);
        assert_eq!(vec![1, 6, 7, 2, 7, 8, 3, 8, 9], x.values);
        // add +1 to some others
        x.slice_mut(0..3, 1..2)
            .iterator_mut(0)
            .for_each(|v| *v += 1);
        assert_eq!(vec![1, 6, 7, 3, 8, 9, 3, 8, 9], x.values);

        // rewrite matrix as indices of values per axis 1 (row-wise)
        x.iterator_mut(1).enumerate().for_each(|(a, b)| *b = a);
        assert_eq!(vec![0, 1, 2, 3, 4, 5, 6, 7, 8], x.values);
        // rewrite matrix as indices of values per axis 0 (column-wise)
        x.iterator_mut(0).enumerate().for_each(|(a, b)| *b = a);
        assert_eq!(vec![0, 3, 6, 1, 4, 7, 2, 5, 8], x.values);
        // rewrite some by slice
        x.slice_mut(0..3, 0..2)
            .iterator_mut(0)
            .enumerate()
            .for_each(|(a, b)| *b = a);
        assert_eq!(vec![0, 2, 4, 1, 3, 5, 2, 5, 8], x.values);
        x.slice_mut(0..2, 0..3)
            .iterator_mut(1)
            .enumerate()
            .for_each(|(a, b)| *b = a);
        assert_eq!(vec![0, 1, 4, 2, 3, 5, 4, 5, 8], x.values);
    }

    #[test]
    fn test_str_array() {
        let mut x =
            DenseMatrix::from_2d_array(&[&["1", "2", "3"], &["4", "5", "6"], &["7", "8", "9"]])
                .unwrap();

        assert_eq!(vec!["1", "4", "7", "2", "5", "8", "3", "6", "9"], x.values);
        x.iterator_mut(0).for_each(|v| *v = "str");
        assert_eq!(
            vec![
                "str", "str", "str", "str", "str", "str", "str", "str", "str"
            ],
            x.values
        );
    }

    #[test]
    fn test_transpose() {
        let x = DenseMatrix::<&str>::from_2d_array(&[&["1", "2", "3"], &["4", "5", "6"]]).unwrap();

        assert_eq!(vec!["1", "4", "2", "5", "3", "6"], x.values);
        assert!(x.column_major);

        let x = x.transpose();
        assert_eq!(vec!["1", "4", "2", "5", "3", "6"], x.values);
        assert!(!x.column_major);
    }

    #[test]
    fn test_from_iterator() {
        let data = [1, 2, 3, 4, 5, 6];

        let m = DenseMatrix::from_iterator(data.iter(), 2, 3, 0);

        assert_eq!(
            vec![1, 2, 3, 4, 5, 6],
            m.values.iter().map(|e| **e).collect::<Vec<i32>>()
        );
        assert!(!m.column_major);
    }

    #[test]
    fn test_take() {
        let a = DenseMatrix::from_2d_array(&[&[1, 2, 3], &[4, 5, 6]]).unwrap();
        let b = DenseMatrix::from_2d_array(&[&[1, 2], &[3, 4], &[5, 6]]).unwrap();

        println!("{a}");
        assert_eq!(vec![1, 3, 4, 6], a.take(&[0, 2], 1).values);
        println!("{b}");
        assert_eq!(vec![1, 2, 5, 6], b.take(&[0, 2], 0).values);
    }

    #[test]
    fn test_mut() {
        let a = DenseMatrix::from_2d_array(&[&[1.3, -2.1, 3.4], &[-4., -5.3, 6.1]]).unwrap();

        let a = a.abs();
        assert_eq!(vec![1.3, 4.0, 2.1, 5.3, 3.4, 6.1], a.values);

        let a = a.neg();
        assert_eq!(vec![-1.3, -4.0, -2.1, -5.3, -3.4, -6.1], a.values);
    }

    #[test]
    fn test_reshape() {
        let a = DenseMatrix::from_2d_array(&[&[1, 2, 3], &[4, 5, 6], &[7, 8, 9], &[10, 11, 12]])
            .unwrap();

        let a = a.reshape(2, 6, 0);
        assert_eq!(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], a.values);
        assert!(a.ncols == 6 && a.nrows == 2 && !a.column_major);

        let a = a.reshape(3, 4, 1);
        assert_eq!(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], a.values);
        assert!(a.ncols == 4 && a.nrows == 3 && a.column_major);
    }

    #[test]
    fn test_eq() {
        let a = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.]]).unwrap();
        let b = DenseMatrix::from_2d_array(&[&[1., 2., 3.], &[4., 5., 6.], &[7., 8., 9.]]).unwrap();
        let c = DenseMatrix::from_2d_array(&[
            &[1. + f32::EPSILON, 2., 3.],
            &[4., 5., 6. + f32::EPSILON],
        ])
        .unwrap();
        let d = DenseMatrix::from_2d_array(&[&[1. + 0.5, 2., 3.], &[4., 5., 6. + f32::EPSILON]])
            .unwrap();

        assert!(!relative_eq!(a, b));
        assert!(!relative_eq!(a, d));
        assert!(relative_eq!(a, c));
    }

    #[test]
    fn test_default_relative_epsilon() {
        assert_eq!(
            <DenseMatrix<f64> as RelativeEq>::default_relative_epsilon(),
            f64::default_relative_epsilon()
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn test_dense_matrix_new_guards_dimension_overflow() {
        let overflow = DenseMatrix::<f64>::new(usize::MAX, 2, Vec::new(), false).unwrap_err();
        let overflow_msg = overflow.to_string();
        assert!(
            overflow_msg.contains("overflows"),
            "unexpected overflow message: {overflow_msg}"
        );
    }

    #[cfg_attr(
        all(target_arch = "wasm32", not(target_os = "wasi")),
        wasm_bindgen_test::wasm_bindgen_test
    )]
    #[test]
    fn test_from_2d_array_empty_and_jagged_return_diagnostic_err() {
        let empty: &[&[f64]] = &[];
        assert!(DenseMatrix::from_2d_array(empty).is_err());

        let jagged: &[&[f64]] = &[&[1.0, 2.0], &[3.0]];
        let err = DenseMatrix::from_2d_array(jagged).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Row 1"), "unexpected message: {msg}");
        assert!(msg.contains("jagged"), "unexpected message: {msg}");
    }
}
