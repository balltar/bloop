//! Canonical residue reduction around positive Hermite pivots.

use rug::Integer;

use crate::integer_ops::floor_div_pos;
use crate::matrix::Matrix;

/// Reduce entries above a row-HNF pivot into canonical representatives.
///
/// Assumes:
///
/// - `pivot = work[pivot_row, pivot_col] > 0`;
/// - row `pivot_row` has pivot at `pivot_col`;
/// - row operations preserve the row lattice.
///
/// After this function, for every `i < pivot_row`,
///
/// ```text
/// 0 <= work[i, pivot_col] < pivot.
/// ```
pub fn reduce_above_pivot(
    work: &mut Matrix<Integer>,
    pivot_row: usize,
    pivot_col: usize,
) {
    assert!(pivot_row < work.rows());
    assert!(pivot_col < work.cols());

    let pivot = work[(pivot_row, pivot_col)].clone();
    assert!(pivot > 0);

    for i in 0..pivot_row {
        let entry = work[(i, pivot_col)].clone();

        if entry == 0 {
            continue;
        }

        let q = floor_div_pos(&entry, &pivot);

        if q != 0 {
            let neg_q = -q;
            work.add_row_multiple_range(i, pivot_row, &neg_q, pivot_col, work.cols());
        }
    }
}

/// Reduce entries left of a column-HNF pivot into canonical representatives.
///
/// Assumes:
///
/// - `pivot = work[pivot_row, pivot_col] > 0`;
/// - column `pivot_col` has pivot at `pivot_row`;
/// - column operations preserve the column lattice.
///
/// After this function, for every `j < pivot_col`,
///
/// ```text
/// 0 <= work[pivot_row, j] < pivot.
/// ```
pub fn reduce_left_of_pivot(
    work: &mut Matrix<Integer>,
    pivot_row: usize,
    pivot_col: usize,
) {
    assert!(pivot_row < work.rows());
    assert!(pivot_col < work.cols());

    let pivot = work[(pivot_row, pivot_col)].clone();
    assert!(pivot > 0);

    for j in 0..pivot_col {
        let entry = work[(pivot_row, j)].clone();

        if entry == 0 {
            continue;
        }

        let q = floor_div_pos(&entry, &pivot);

        if q != 0 {
            let neg_q = -q;
            work.add_col_multiple_range(j, pivot_col, &neg_q, pivot_row, work.rows());
        }
    }
}

