//! Recover unimodular HNF multipliers for full-row-rank and full-column-rank inputs.

use rug::Integer;

use crate::full_rank_rectangular_hnf::{
    col_hnf_modular_full_col_rank,
    row_hnf_modular_full_row_rank,
};
use crate::hnf_verify::{is_col_hnf, is_row_hnf};
use crate::matrix::Matrix;
use crate::rank::{
    find_full_col_rank_pivot_rows,
    find_full_row_rank_pivot_cols,
};
use crate::solve::det_bareiss;

/// Row-HNF with witness for full-row-rank matrices.
///
/// Input:
///
/// ```text
/// A : m × n, rank(A)=m
/// ```
///
/// Output:
///
/// ```text
/// (H, U)
/// ```
///
/// satisfying:
///
/// ```text
/// U A = H.
/// ```
///
/// Method:
///
/// We augment on the right:
///
/// ```text
/// [ A | I_m ]
/// ```
///
/// and run the same row-HNF transformation, forcing pivot selection from the
/// original `A` block. The right block records the accumulated unimodular row
/// transformation.
///
/// Important: the augmentation is `[A | I]`, not `[I | A]`, because the identity
/// block is already full-rank and would attract pivots if placed first.
pub fn row_hnf_full_row_rank_with_witness(
    a: &Matrix<Integer>,
) -> Option<(Matrix<Integer>, Matrix<Integer>)> {
    assert!(a.rows() <= a.cols());

    let pivot_cols = find_full_row_rank_pivot_cols(a)?;

    let (b, _c) = a.split_on_cols(&pivot_cols);
    let det = det_bareiss(&b).abs();

    if det == 0 {
        return None;
    }

    let id = Matrix::identity(a.rows());
    let aug = Matrix::hcat(a, &id);

    let h_aug = row_hnf_modular_full_row_rank(&aug, &pivot_cols, &det);

    let h_cols: Vec<usize> = (0..a.cols()).collect();
    let u_cols: Vec<usize> = (a.cols()..(a.cols() + a.rows())).collect();

    let h = h_aug.select_cols(&h_cols);
    let u = h_aug.select_cols(&u_cols);

    if !is_row_hnf(&h) {
        return None;
    }

    Some((h, u))
}

/// Column-HNF with witness for full-column-rank matrices.
///
/// Input:
///
/// ```text
/// A : m × n, rank(A)=n
/// ```
///
/// Output:
///
/// ```text
/// (H, V)
/// ```
///
/// satisfying:
///
/// ```text
/// A V = H.
/// ```
///
/// Method:
///
/// We augment below:
///
/// ```text
/// [ A   ]
/// [ I_n ]
/// ```
///
/// and run the same column-HNF transformation, forcing pivot selection from the
/// original `A` block. The lower block records the accumulated unimodular
/// column transformation.
pub fn col_hnf_full_col_rank_with_witness(
    a: &Matrix<Integer>,
) -> Option<(Matrix<Integer>, Matrix<Integer>)> {
    assert!(a.cols() <= a.rows());

    let pivot_rows = find_full_col_rank_pivot_rows(a)?;

    let (b, _c) = a.split_on_rows(&pivot_rows);
    let det = det_bareiss(&b).abs();

    if det == 0 {
        return None;
    }

    let id = Matrix::identity(a.cols());
    let aug = Matrix::vcat(a, &id);

    let h_aug = col_hnf_modular_full_col_rank(&aug, &pivot_rows, &det);

    let h_rows: Vec<usize> = (0..a.rows()).collect();
    let v_rows: Vec<usize> = (a.rows()..(a.rows() + a.cols())).collect();

    let h = h_aug.select_rows(&h_rows);
    let v = h_aug.select_rows(&v_rows);

    if !is_col_hnf(&h) {
        return None;
    }

    Some((h, v))
}

/// Unit tests for hnf witness.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::unimodular::pseudo_random_unimodular;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Verify a left witness after seeded changes of generators.
    #[test]
    fn row_witness_full_row_rank_generated() {
        let h_expected = Matrix::from_vec(3, 5, vec![
            z(2), z(1), z(0), z(4), z(-3),
            z(0), z(3), z(2), z(5), z(1),
            z(0), z(0), z(5), z(7), z(-2),
        ]);

        let u0 = pseudo_random_unimodular(3, 40, 202020);
        let a = u0.mul(&h_expected);

        let (h, u) = row_hnf_full_row_rank_with_witness(&a).unwrap();

        assert_eq!(h, h_expected);
        assert_eq!(u.mul(&a), h);
        assert!(is_row_hnf(&h));
    }

    /// Verify a right witness after seeded changes of generators.
    #[test]
    fn col_witness_full_col_rank_generated() {
        let h_expected = Matrix::from_vec(5, 3, vec![
            z(2),  z(0), z(0),
            z(1),  z(3), z(0),
            z(0),  z(2), z(5),
            z(4),  z(5), z(7),
            z(-3), z(1), z(-2),
        ]);

        let v0 = pseudo_random_unimodular(3, 40, 303030);
        let a = h_expected.mul(&v0);

        let (h, v) = col_hnf_full_col_rank_with_witness(&a).unwrap();

        assert_eq!(h, h_expected);
        assert_eq!(a.mul(&v), h);
        assert!(is_col_hnf(&h));
    }

    /// Require the full-row-rank witness routine to decline deficient input.
    #[test]
    fn row_witness_returns_none_for_rank_deficient() {
        let a = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(2), z(4), z(6),
        ]);

        assert!(row_hnf_full_row_rank_with_witness(&a).is_none());
    }

    /// Require the full-column-rank witness routine to decline deficient input.
    #[test]
    fn col_witness_returns_none_for_rank_deficient() {
        let a = Matrix::from_vec(3, 2, vec![
            z(1), z(2),
            z(2), z(4),
            z(3), z(6),
        ]);

        assert!(col_hnf_full_col_rank_with_witness(&a).is_none());
    }
}
