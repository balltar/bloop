//! Insert additional lattice generators into compact row or column Hermite bases.

use rug::{Assign, Integer, Complete};

use crate::hnf_ops::reduce_left_of_pivot;
use crate::integer_ops::bezout_2x2;
use crate::matrix::Matrix;

/// Insert generators in their original column coordinates. A divisible pivot
/// changes only the incoming row, so the existing HNF stays canonical until
/// the first genuine pivot change or the insertion of a new pivot.
///
/// [FLINT 3.6.0, divisible-pivot shear in the minors kernel](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_minors.c).
pub fn add_rows_to_row_hnf(a: &Matrix<Integer>, hnf_rows: usize) -> Matrix<Integer> {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Insertion);
    assert!(hnf_rows <= a.rows());
    let n = a.cols();
    if n == 0 {
        return Matrix::zero(0, 0);
    }
    let mut basis: Vec<Vec<Integer>> = Vec::new();
    let mut pivots = Vec::new();
    let mut updated = Integer::new();
    for (i, source) in a.data().chunks_exact(n).enumerate() {
        if i < hnf_rows {
            if let Some(p) = source.iter().position(|x| x != &0) {
                basis.push(source.to_vec());
                pivots.push(p);
            }
            continue;
        }
        let mut row = source.to_vec();
        let mut start = 0;
        let mut dirty = basis.len();
        let mut slot = 0;
        while slot < basis.len() {
            let p = pivots[slot];
            if row[start..p].iter().any(|x| x != &0) {
                break;
            }
            let existing = &mut basis[slot];
            if row[p] != 0 {
                if existing[p] == 1 || row[p].is_divisible(&existing[p]) {
                    let mut q = std::mem::take(&mut row[p]);
                    if existing[p] != 1 {
                        q.div_exact_mut(&existing[p]);
                    }
                    for (x, y) in row[p + 1..].iter_mut().zip(&existing[p + 1..]) {
                        if y != &0 {
                            *x -= &q * y;
                        }
                    }
                } else {
                    dirty = dirty.min(slot);
                    let (g, s, t, u, v) = bezout_2x2(&existing[p], &row[p]);
                    existing[p] = g;
                    row[p] = Integer::from(0);
                    for (x, y) in existing[p + 1..].iter_mut().zip(&mut row[p + 1..]) {
                        updated.assign(&s * &*x);
                        updated += &t * &*y;
                        *y *= &v;
                        *y += &u * &*x;
                        std::mem::swap(x, &mut updated);
                    }
                }
            }
            start = p + 1;
            slot += 1;
        }
        if let Some(offset) = row[start..].iter().position(|x| x != &0) {
            let p = start + offset;
            if row[p] < 0 {
                for x in &mut row[p..] {
                    *x *= -1;
                }
            }
            basis.insert(slot, row);
            pivots.insert(slot, p);
            dirty = dirty.min(slot);
        }
        for j in dirty..basis.len() {
            let p = pivots[j];
            let (above, below) = basis.split_at_mut(j);
            let pivot_row = &below[0];
            for other in above {
                if other[p] >= 0 && other[p] < pivot_row[p] {
                    continue;
                }
                let q = if pivot_row[p] == 1 {
                    std::mem::take(&mut other[p])
                } else {
                    let (q, r) = other[p].div_rem_floor_ref(&pivot_row[p]).complete();
                    other[p] = r;
                    q
                };
                for (x, y) in other[p + 1..].iter_mut().zip(&pivot_row[p + 1..]) {
                    if y != &0 {
                        *x -= &q * y;
                    }
                }
            }
        }
        if basis.len() == n && (0..n).all(|j| basis[j][j] == 1) {
            break;
        }
    }
    Matrix::from_vec(basis.len(), n, basis.into_iter().flatten().collect())
}

/// Incorporate one generator into a compact column basis and restore its canonical residues.
fn insert_one_col_into_col_hnf(
    basis: &Matrix<Integer>,
    col: &Matrix<Integer>,
) -> Matrix<Integer> {
    assert_eq!(col.cols(), 1);
    assert_eq!(basis.rows(), col.rows());

    let active = basis.cols();
    let mut work = Matrix::hcat(basis, col);
    let cur = active;

    let mut insert_at = active;
    let mut start = 0;
    for j in 0..active {
        let pivot = work.first_nonzero_in_col(j, start, work.rows()).unwrap();
        // A nonzero prefix belongs before this pivot. A suffix-only Bézout
        // operation here would change the lattice.
        if work.first_nonzero_in_col(cur, start, pivot).is_some() {
            insert_at = j;
            break;
        }
        if work[(pivot, cur)] != 0 {
            let (_, s, t, u, v) = bezout_2x2(&work[(pivot, j)], &work[(pivot, cur)]);
            work.apply_col_2x2_range(j, cur, &s, &u, &t, &v, pivot, work.rows());
        }
        start = pivot + 1;
    }

    let count = if let Some(pivot) = work.first_nonzero_in_col(cur, start, work.rows()) {
        if work[(pivot, cur)] < 0 {
            work.scale_col_range(cur, &Integer::from(-1), pivot, work.rows());
        }
        for i in (insert_at..cur).rev() {
            work.swap_cols(i, i + 1);
        }
        active + 1
    } else {
        active
    };

    // Earlier pivot operations can disturb residues at later pivots, even
    // when the incoming generator ultimately vanishes.
    for i in 0..count {
        let pivot = work.first_nonzero_in_col(i, 0, work.rows()).unwrap();
        reduce_left_of_pivot(&mut work, pivot, i);
    }
    work.select_cols(&(0..count).collect::<Vec<_>>())
}

/// Insert extra column generators into an existing column-HNF basis.
///
/// Columns `0..hnf_cols` are assumed to be column-HNF. Columns
/// `hnf_cols..a.cols()` are extra generators.
///
/// The output is the column-HNF of the enlarged column lattice.
pub fn add_cols_to_col_hnf(a: &Matrix<Integer>, hnf_cols: usize) -> Matrix<Integer> {
    assert!(hnf_cols <= a.cols());

    let basis_cols: Vec<usize> = (0..hnf_cols).filter(|&i| !a.col_is_zero(i)).collect();
    let mut basis = a.select_cols(&basis_cols);

    for j in hnf_cols..a.cols() {
        let col = a.select_cols(&[j]);
        basis = insert_one_col_into_col_hnf(&basis, &col);
    }

    basis
}

/// Unit tests for rank deficient.
#[cfg(test)]
mod tests {
    use super::*;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Insert dependent rows while preserving the original canonical basis.
    #[test]
    fn add_rows_absorbs_redundant_extra_rows() {
        let h = Matrix::from_vec(2, 3, vec![
            z(2), z(1), z(3),
            z(0), z(4), z(2),
        ]);

        let extra = Matrix::from_vec(2, 3, vec![
            z(6), z(-1), z(7),
            z(2), z(9), z(7),
        ]);

        let a = Matrix::vcat(&h, &extra);
        let out = add_rows_to_row_hnf(&a, 2);

        assert_eq!(out, h);
    }

    /// Enlarge the integral lattice by adjoining a row at fixed rational rank.
    #[test]
    fn add_rows_can_enlarge_lattice() {
        let h = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(2),
        ]);

        let extra = Matrix::from_vec(1, 2, vec![z(1), z(1)]);

        let a = Matrix::vcat(&h, &extra);
        let out = add_rows_to_row_hnf(&a, 2);

        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(1),
            z(0), z(2),
        ]);

        assert_eq!(out, expected);
    }

    /// Insert a new pivot row between two existing pivots.
    #[test]
    fn add_rows_can_insert_new_pivot_in_middle() {
        let h = Matrix::from_vec(2, 4, vec![
            z(0), z(2), z(1), z(0),
            z(0), z(0), z(0), z(3),
        ]);

        let extra = Matrix::from_vec(1, 4, vec![z(0), z(0), z(5), z(1)]);

        let a = Matrix::vcat(&h, &extra);
        let out = add_rows_to_row_hnf(&a, 2);

        let expected = Matrix::from_vec(3, 4, vec![
            z(0), z(2), z(1), z(0),
            z(0), z(0), z(5), z(1),
            z(0), z(0), z(0), z(3),
        ]);

        assert_eq!(out, expected);
    }

    /// Insert dependent columns while preserving the original canonical basis.
    #[test]
    fn add_cols_absorbs_redundant_extra_cols() {
        let h = Matrix::from_vec(3, 2, vec![
            z(2), z(0),
            z(1), z(4),
            z(3), z(2),
        ]);

        let extra = Matrix::from_vec(3, 2, vec![
            z(6), z(2),
            z(-1), z(9),
            z(7), z(7),
        ]);

        let a = Matrix::hcat(&h, &extra);
        let out = add_cols_to_col_hnf(&a, 2);

        assert_eq!(out, h);
    }

    /// Enlarge the integral lattice by adjoining a column at fixed rational rank.
    #[test]
    fn add_cols_can_enlarge_lattice() {
        let h = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(2),
        ]);

        let extra = Matrix::from_vec(2, 1, vec![z(1), z(1)]);

        let a = Matrix::hcat(&h, &extra);
        let out = add_cols_to_col_hnf(&a, 2);

        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(0),
            z(1), z(2),
        ]);

        assert_eq!(out, expected);
    }

    /// Create both an earlier and a later pivot by successive row insertions.
    #[test]
    fn add_rows_multiple_insertions_create_beginning_and_end_pivots() {
        let h = Matrix::from_vec(1, 4, vec![
            z(0), z(3), z(1), z(0),
        ]);

        let extra = Matrix::from_vec(2, 4, vec![
            z(2), z(0), z(1), z(0),
            z(0), z(0), z(0), z(5),
        ]);

        let a = Matrix::vcat(&h, &extra);
        let out = add_rows_to_row_hnf(&a, 1);

        let expected = Matrix::from_vec(3, 4, vec![
            z(2), z(0), z(1), z(0),
            z(0), z(3), z(1), z(0),
            z(0), z(0), z(0), z(5),
        ]);

        assert_eq!(out, expected);
        assert!(crate::hnf_verify::is_row_hnf(&out));
    }

    /// Discard an incoming row that vanishes after several clearing steps.
    #[test]
    fn add_rows_row_becomes_zero_after_several_gcd_steps() {
        let h = Matrix::from_vec(3, 4, vec![
            z(2), z(1), z(0), z(3),
            z(0), z(3), z(2), z(1),
            z(0), z(0), z(5), z(4),
        ]);

        let extra = Matrix::from_vec(1, 4, vec![
            // 2 row0 - 3 row1 + row2
            z(4), z(-7), z(-1), z(7),
        ]);

        let a = Matrix::vcat(&h, &extra);
        let out = add_rows_to_row_hnf(&a, 3);

        assert_eq!(out, h);
        assert!(crate::hnf_verify::is_row_hnf(&out));
    }

    /// Create both an earlier and a later pivot by successive column insertions.
    #[test]
    fn add_cols_multiple_insertions_create_beginning_and_end_pivots() {
        let h = Matrix::from_vec(4, 1, vec![
            z(0),
            z(3),
            z(1),
            z(0),
        ]);

        let extra = Matrix::from_vec(4, 2, vec![
            z(2), z(0),
            z(0), z(0),
            z(1), z(0),
            z(0), z(5),
        ]);

        let a = Matrix::hcat(&h, &extra);
        let out = add_cols_to_col_hnf(&a, 1);

        let expected = Matrix::from_vec(4, 3, vec![
            z(2), z(0), z(0),
            z(0), z(3), z(0),
            z(1), z(1), z(0),
            z(0), z(0), z(5),
        ]);

        assert_eq!(out, expected);
        assert!(crate::hnf_verify::is_col_hnf(&out));
    }

    /// Discard an incoming column that vanishes after several clearing steps.
    #[test]
    fn add_cols_col_becomes_zero_after_several_gcd_steps() {
        let h = Matrix::from_vec(4, 3, vec![
            z(2), z(0), z(0),
            z(1), z(3), z(0),
            z(0), z(2), z(5),
            z(3), z(1), z(4),
        ]);

        let extra = Matrix::from_vec(4, 1, vec![
            // 2 col0 - 3 col1 + col2
            z(4),
            z(-7),
            z(-1),
            z(7),
        ]);

        let a = Matrix::hcat(&h, &extra);
        let out = add_cols_to_col_hnf(&a, 3);

        assert_eq!(out, h);
        assert!(crate::hnf_verify::is_col_hnf(&out));
    }
}
