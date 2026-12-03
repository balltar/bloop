//! Check echelon, sign and residue conditions for candidate Hermite forms.

// src/hnf_verify.rs

use rug::Integer;

use crate::matrix::Matrix;

/// Check the syntactic row-HNF conditions.
///
/// This verifies only that `h` has row-HNF shape. It does **not** verify that
/// `h` is row-equivalent to some input matrix.
///
/// Row convention used here:
///
/// - zero rows, if any, are at the bottom;
/// - nonzero rows have strictly increasing pivot columns;
/// - each pivot is positive;
/// - entries above a pivot are reduced modulo that pivot:
///
/// ```text
/// 0 <= h[i, pivot_col] < pivot
/// ```
///
/// for all rows `i` above the pivot row.
pub fn is_row_hnf(h: &Matrix<Integer>) -> bool {
    let mut previous_pivot_col: Option<usize> = None;
    let mut seen_zero_row = false;

    for i in 0..h.rows() {
        let pivot_col = h.first_nonzero_in_row(i, 0, h.cols());

        match pivot_col {
            None => {
                seen_zero_row = true;
            }
            Some(j) => {
                if seen_zero_row {
                    return false;
                }

                if h[(i, j)] <= 0 {
                    return false;
                }

                if let Some(prev) = previous_pivot_col {
                    if j <= prev {
                        return false;
                    }
                }

                let pivot = h[(i, j)].clone();

                for r in 0..i {
                    if h[(r, j)] < 0 || h[(r, j)] >= pivot {
                        return false;
                    }
                }

                previous_pivot_col = Some(j);
            }
        }
    }

    true
}

/// Check the syntactic column-HNF conditions.
///
/// This verifies only that `h` has column-HNF shape. It does **not** verify that
/// `h` is column-equivalent to some input matrix.
///
/// Column convention used here:
///
/// - zero columns, if any, are at the right;
/// - nonzero columns have strictly increasing pivot rows;
/// - each pivot is positive;
/// - entries left of a pivot are reduced modulo that pivot:
///
/// ```text
/// 0 <= h[pivot_row, j] < pivot
/// ```
///
/// for all columns `j` left of the pivot column.
pub fn is_col_hnf(h: &Matrix<Integer>) -> bool {
    let mut previous_pivot_row: Option<usize> = None;
    let mut seen_zero_col = false;

    for j in 0..h.cols() {
        let pivot_row = h.first_nonzero_in_col(j, 0, h.rows());

        match pivot_row {
            None => {
                seen_zero_col = true;
            }
            Some(i) => {
                if seen_zero_col {
                    return false;
                }

                if h[(i, j)] <= 0 {
                    return false;
                }

                if let Some(prev) = previous_pivot_row {
                    if i <= prev {
                        return false;
                    }
                }

                let pivot = h[(i, j)].clone();

                for c in 0..j {
                    if h[(i, c)] < 0 || h[(i, c)] >= pivot {
                        return false;
                    }
                }

                previous_pivot_row = Some(i);
            }
        }
    }

    true
}

/// Unit tests for hnf verify.
#[cfg(test)]
mod tests {
    use super::*;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Accept a canonical wide row basis of full row rank.
    #[test]
    fn is_row_hnf_accepts_full_rank_rectangular_example() {
        let h = Matrix::from_vec(3, 4, vec![
            z(1), z(0), z(50), z(-11),
            z(0), z(3), z(28), z(-2),
            z(0), z(0), z(61), z(-13),
        ]);

        assert!(is_row_hnf(&h));
    }

    /// Permit trailing zero rows in a shape-only row-form check.
    #[test]
    fn is_row_hnf_accepts_zero_rows_at_bottom() {
        let h = Matrix::from_vec(4, 4, vec![
            z(2), z(1), z(0), z(3),
            z(0), z(3), z(2), z(1),
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
        ]);

        assert!(is_row_hnf(&h));
    }

    /// Reject a nonzero row following a zero row.
    #[test]
    fn is_row_hnf_rejects_zero_row_before_nonzero_row() {
        let h = Matrix::from_vec(3, 3, vec![
            z(1), z(0), z(0),
            z(0), z(0), z(0),
            z(0), z(2), z(0),
        ]);

        assert!(!is_row_hnf(&h));
    }

    /// Require row pivots to move strictly to the right.
    #[test]
    fn is_row_hnf_rejects_non_increasing_pivots() {
        let h = Matrix::from_vec(2, 3, vec![
            z(0), z(2), z(1),
            z(0), z(1), z(0),
        ]);

        assert!(!is_row_hnf(&h));
    }

    /// Require the leading coefficient of each nonzero row to be positive.
    #[test]
    fn is_row_hnf_rejects_negative_pivot() {
        let h = Matrix::from_vec(1, 3, vec![
            z(0), z(-2), z(1),
        ]);

        assert!(!is_row_hnf(&h));
    }

    /// Reject an entry above a pivot outside its Euclidean residue interval.
    #[test]
    fn is_row_hnf_rejects_unreduced_entry_above_pivot() {
        let h = Matrix::from_vec(2, 3, vec![
            z(2), z(5), z(0),
            z(0), z(3), z(1),
        ]);

        assert!(!is_row_hnf(&h));
    }

    /// Accept the column-form transpose of a known row form.
    #[test]
    fn is_col_hnf_accepts_transpose_of_row_example() {
        let h = Matrix::from_vec(4, 3, vec![
            z(1),   z(0),  z(0),
            z(0),   z(3),  z(0),
            z(50),  z(28), z(61),
            z(-11), z(-2), z(-13),
        ]);

        assert!(is_col_hnf(&h));
    }

    /// Permit trailing zero columns in a shape-only column-form check.
    #[test]
    fn is_col_hnf_accepts_zero_cols_at_right() {
        let h = Matrix::from_vec(4, 4, vec![
            z(2), z(0), z(0), z(0),
            z(1), z(3), z(0), z(0),
            z(0), z(2), z(0), z(0),
            z(3), z(1), z(0), z(0),
        ]);

        assert!(is_col_hnf(&h));
    }

    /// Reject a nonzero column following a zero column.
    #[test]
    fn is_col_hnf_rejects_zero_col_before_nonzero_col() {
        let h = Matrix::from_vec(3, 3, vec![
            z(1), z(0), z(0),
            z(0), z(0), z(2),
            z(0), z(0), z(0),
        ]);

        assert!(!is_col_hnf(&h));
    }

    /// Require column pivots to move strictly downward.
    #[test]
    fn is_col_hnf_rejects_non_increasing_pivots() {
        let h = Matrix::from_vec(3, 2, vec![
            z(0), z(0),
            z(2), z(1),
            z(1), z(0),
        ]);

        assert!(!is_col_hnf(&h));
    }

    /// Require the leading coefficient of each nonzero column to be positive.
    #[test]
    fn is_col_hnf_rejects_negative_pivot() {
        let h = Matrix::from_vec(3, 1, vec![
            z(0),
            z(-2),
            z(1),
        ]);

        assert!(!is_col_hnf(&h));
    }

    /// Reject an entry left of a pivot outside its Euclidean residue interval.
    #[test]
    fn is_col_hnf_rejects_unreduced_entry_left_of_pivot() {
        let h = Matrix::from_vec(3, 2, vec![
            z(2), z(0),
            z(5), z(3),
            z(0), z(1),
        ]);

        assert!(!is_col_hnf(&h));
    }
}
