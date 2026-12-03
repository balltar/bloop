//! Recover rectangular Hermite forms from a nonsingular minor and exact solves for the remaining coordinates.
//!
//! [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017).

// src/full_rank_rectangular_hnf.rs

use rug::Integer;

use crate::full_rank_square_hnf::{
    col_hnf_modular_square_full_rank,
    row_hnf_modular_square_full_rank,
};
use crate::matrix::Matrix;
use crate::hnf_verify::{is_col_hnf, is_row_hnf};
use crate::rank_deficient::{add_cols_to_col_hnf, add_rows_to_row_hnf};

use crate::rank::{
    find_full_col_rank_pivot_rows,
    find_full_row_rank_pivot_cols,
};

use crate::solve::{
    det_bareiss,
    mul_common_den_left_assert_integer,
    mul_common_den_right_assert_integer,
    solve_left_common_den,
    RationalMatrixCommonDen,
};

/// Modular row-HNF for a full-row-rank rectangular matrix with supplied pivot columns.
///
/// # Input
///
/// `a` is an `m × n` integer matrix with full row rank `m`.
/// `pivot_cols` has length `m` and selects an invertible `m × m` column block.
/// `det_multiple` is a positive multiple of the absolute determinant of that
/// selected square block.
///
/// # Algorithm
///
/// Split
///
/// ```text
/// A = [B | C]
/// ```
///
/// where `B` is the selected square block. Compute
///
/// ```text
/// H = row_hnf(B)
/// ```
///
/// using the square modular determinant-multiple routine.
///
/// The square routine does not return a witness `U` with `U B = H`.
/// To transform the remaining columns, avoid constructing `U`.
/// Instead compute
///
/// ```text
/// X = B^{-1} C
/// C' = H X = H B^{-1} C.
/// ```
///
/// Since `H = U B`, we have
///
/// ```text
/// C' = U C,
/// ```
///
/// so `[H | C']` is the same result one would get by applying the hidden row
/// transformation `U` to all of `[B | C]`.
///
/// # Why this avoids witnesses
///
/// Constructing `U = H B^{-1}` requires solving for `m` right-hand sides.
/// If there are only `n-m` non-pivot columns, solving `B X = C` requires only
/// `n-m` right-hand sides. When `n-m << m`, this can be substantially cheaper.
/// This is also the strategy used by FLINT/Pernet--Stein-style rectangular HNF:
/// transform the extra columns by rational solving rather than explicitly
/// recovering the unimodular witness.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn row_hnf_modular_full_row_rank(
    a: &Matrix<Integer>,
    pivot_cols: &[usize],
    det_multiple: &Integer,
) -> Matrix<Integer> {
    assert!(a.rows() <= a.cols());
    assert_eq!(pivot_cols.len(), a.rows());
    assert!(*det_multiple > 0);

    let (b, c) = a.split_on_cols(pivot_cols);

    let h = row_hnf_modular_square_full_rank(&b, det_multiple);

    if c.cols() == 0 {
        return Matrix::merge_cols(pivot_cols, &h, &c);
    }
    let x = solve_left_common_den(&b, &c);

    let c_prime = mul_common_den_right_assert_integer(&h, &x);

    Matrix::merge_cols(pivot_cols, &h, &c_prime)
}

/// Return the merged row basis if canonical, otherwise reinsert its generators in ambient coordinates.
fn normalize_row_basis(merged: Matrix<Integer>) -> Matrix<Integer> {
    // Modular pivot selection can miss an earlier ambient pivot.
    if is_row_hnf(&merged) {
        merged
    } else {
        add_rows_to_row_hnf(&merged, 0)
    }
}

/// Modular column-HNF for a full-column-rank rectangular matrix with supplied pivot rows.
///
/// # Input
///
/// `a` is an `m × n` integer matrix with full column rank `n`.
/// `pivot_rows` has length `n` and selects an invertible `n × n` row block.
/// `det_multiple` is a positive multiple of the absolute determinant of that
/// selected square block.
///
/// # Algorithm
///
/// Split
///
/// ```text
/// A = [B]
///     [C]
/// ```
///
/// where `B` is the selected square block. Compute
///
/// ```text
/// K = col_hnf(B)
/// ```
///
/// using the square modular determinant-multiple routine.
///
/// The square routine does not return a witness `V` with `B V = K`.
/// To transform the remaining rows, avoid constructing `V`.
/// Instead compute
///
/// ```text
/// X = C B^{-1}
/// C' = X K = C B^{-1} K.
/// ```
///
/// Since `K = B V`, we have
///
/// ```text
/// C' = C V,
/// ```
///
/// so stacking `[K; C']` is the same result one would get by applying the
/// hidden column transformation `V` to all rows of `A`.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn col_hnf_modular_full_col_rank(
    a: &Matrix<Integer>,
    pivot_rows: &[usize],
    det_multiple: &Integer,
) -> Matrix<Integer> {
    assert!(a.cols() <= a.rows());
    assert_eq!(pivot_rows.len(), a.cols());
    assert!(*det_multiple > 0);

    let (b, c) = a.split_on_rows(pivot_rows);

    let k = col_hnf_modular_square_full_rank(&b, det_multiple);

    // We need X = C B^{-1}.
    //
    // Transpose:
    //
    // X B = C
    // B^T X^T = C^T.
    let x_t = solve_left_common_den(&b.transpose(), &c.transpose());

    let x = RationalMatrixCommonDen {
        num: x_t.num.transpose(),
        den: x_t.den,
    };

    let c_prime = mul_common_den_left_assert_integer(&x, &k);

    Matrix::merge_rows(pivot_rows, &k, &c_prime)
}

/// Return the merged column basis if canonical, otherwise reinsert its generators in ambient coordinates.
fn normalize_col_basis(merged: Matrix<Integer>) -> Matrix<Integer> {
    // Modular pivot selection can miss an earlier ambient pivot.
    if is_col_hnf(&merged) {
        merged
    } else {
        add_cols_to_col_hnf(&merged, 0)
    }
}

/// Modular row-HNF for a full-row-rank rectangular matrix, with automatic pivot-column discovery.
///
/// This is a convenience wrapper around [`row_hnf_modular_full_row_rank`].
///
/// It first searches for pivot columns by reducing the matrix modulo several
/// word-size primes and doing Gaussian elimination over `F_p`. If one of those
/// primes preserves full row rank, the resulting pivot columns select a
/// nonsingular integer square block.
///
/// Returns `None` if the modular search fails. This does **not** prove that the
/// matrix is rank-deficient over `Z`; it only means the fixed prime list did not
/// find a full-rank minor.
///
/// The determinant multiple must be a positive multiple of the determinant of
/// the selected square block eventually found by the modular search.
///
/// [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c).
pub fn row_hnf_modular_full_row_rank_auto(
    a: &Matrix<Integer>,
    det_multiple: &Integer,
) -> Option<Matrix<Integer>> {
    let pivot_cols = find_full_row_rank_pivot_cols(a)?;

    Some(normalize_row_basis(row_hnf_modular_full_row_rank(
        a,
        &pivot_cols,
        det_multiple,
    )))
}

/// Modular column-HNF for a full-column-rank rectangular matrix, with automatic pivot-row discovery.
///
/// This is the column-symmetric convenience wrapper around
/// [`col_hnf_modular_full_col_rank`].
///
/// Returns `None` if the modular search fails to certify full column rank using
/// the fixed prime list.
///
/// [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c).
pub fn col_hnf_modular_full_col_rank_auto(
    a: &Matrix<Integer>,
    det_multiple: &Integer,
) -> Option<Matrix<Integer>> {
    let pivot_rows = find_full_col_rank_pivot_rows(a)?;

    Some(normalize_col_basis(col_hnf_modular_full_col_rank(
        a,
        &pivot_rows,
        det_multiple,
    )))
}

/// Fully automatic modular row-HNF for a full-row-rank rectangular matrix.
///
/// This wrapper chooses pivot columns using modular rank search and computes
/// the determinant multiple from the chosen square block using Bareiss.
///
/// This is the first user-facing full-row-rank HNF entry point:
///
/// ```text
/// input:  A ∈ Z^(m×n), rank(A)=m
/// output: row-HNF(A)
/// ```
///
/// It returns `None` if modular pivot discovery fails.
///
/// Internally:
///
/// ```text
/// 1. find pivot columns J
/// 2. split A = [B | C]
/// 3. D := |det(B)|
/// 4. compute row_hnf_modular_full_row_rank(A, J, D)
/// ```
///
/// [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c); [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
pub fn row_hnf_modular_full_row_rank_auto_det(
    a: &Matrix<Integer>,
) -> Option<Matrix<Integer>> {
    let pivot_cols = find_full_row_rank_pivot_cols(a)?;
    let (b, _c) = a.split_on_cols(&pivot_cols);

    let d = {
        #[cfg(feature = "bench-profile")]
        let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Determinants);
        det_bareiss(&b).abs()
    };

    if d == 0 {
        return None;
    }

    Some(normalize_row_basis(row_hnf_modular_full_row_rank(a, &pivot_cols, &d)))
}

/// Fully automatic modular column-HNF for a full-column-rank rectangular matrix.
///
/// This is the column-symmetric version of
/// [`row_hnf_modular_full_row_rank_auto_det`].
///
/// [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c); [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
pub fn col_hnf_modular_full_col_rank_auto_det(
    a: &Matrix<Integer>,
) -> Option<Matrix<Integer>> {
    let pivot_rows = find_full_col_rank_pivot_rows(a)?;
    let (b, _c) = a.split_on_rows(&pivot_rows);

    let d = det_bareiss(&b).abs();

    if d == 0 {
        return None;
    }

    Some(normalize_col_basis(col_hnf_modular_full_col_rank(a, &pivot_rows, &d)))
}

/// Unit tests for full rank rectangular hnf.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::unimodular::pseudo_random_unimodular;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Recover the third column from a full-rank two-column core.
    #[test]
    fn row_hnf_modular_full_row_rank_wide_2_by_3() {
        let a = Matrix::from_vec(2, 3, vec![
            z(2), z(4), z(6),
            z(3), z(5), z(7),
        ]);

        // Pivot block uses columns 0,1:
        //
        // B = [[2,4],[3,5]], det = -2.
        let h = row_hnf_modular_full_row_rank(&a, &[0, 1], &z(2));

        let expected = Matrix::from_vec(2, 3, vec![
            z(1), z(1), z(1),
            z(0), z(2), z(4),
        ]);

        assert_eq!(h, expected);
    }

    /// Restore ambient column order when the supplied pivot columns are permuted.
    #[test]
    fn row_hnf_modular_full_row_rank_unsorted_pivot_cols() {
        let a = Matrix::from_vec(2, 4, vec![
            z(10), z(2), z(4), z(6),
            z(11), z(3), z(5), z(7),
        ]);

        let h = row_hnf_modular_full_row_rank(&a, &[2, 1], &z(2));

        let expected = Matrix::from_vec(2, 4, vec![
            z(1),  z(1), z(1), z(1),
            z(-6), z(2), z(0), z(-2),
        ]);

        assert_eq!(h, expected);
    }

    /// Recover the extra row of a tall matrix from a full-column-rank core.
    #[test]
    fn col_hnf_modular_full_col_rank_tall_3_by_2() {
        let a = Matrix::from_vec(3, 2, vec![
            z(2), z(3),
            z(4), z(5),
            z(6), z(7),
        ]);

        // Pivot block uses rows 0,1:
        //
        // B = [[2,3],[4,5]], det = -2.
        let h = col_hnf_modular_full_col_rank(&a, &[0, 1], &z(2));

        let expected = Matrix::from_vec(3, 2, vec![
            z(1), z(0),
            z(1), z(2),
            z(1), z(4),
        ]);

        assert_eq!(h, expected);
    }

    /// Restore ambient row order when the supplied pivot rows are permuted.
    #[test]
    fn col_hnf_modular_full_col_rank_unsorted_pivot_rows() {
        let a = Matrix::from_vec(4, 2, vec![
            z(10), z(11),
            z(2),  z(3),
            z(4),  z(5),
            z(6),  z(7),
        ]);

        let h = col_hnf_modular_full_col_rank(&a, &[2, 1], &z(2));

        let expected = Matrix::from_vec(4, 2, vec![
            z(1), z(-6),
            z(1), z(2),
            z(1), z(0),
            z(1), z(-2),
        ]);

        assert_eq!(h, expected);
    }

    /// Use the leading minor of determinant −183 to recover the known three-row basis.
    ///
    /// Fixture: [the 3-by-4 worked example under *Hermite normal form*, Examples](https://en.wikipedia.org/wiki/Hermite_normal_form#Examples).
    #[test]
    fn row_hnf_modular_full_row_rank_literature_3_by_4() {
        let a = Matrix::from_vec(3, 4, vec![
            z(2), z(3), z(6), z(2),
            z(5), z(6), z(1), z(6),
            z(8), z(3), z(1), z(1),
        ]);

        // Pivot block is columns 0,1,2:
        //
        // B = [[2,3,6],
        //      [5,6,1],
        //      [8,3,1]]
        //
        // det(B) = -183.
        let h = row_hnf_modular_full_row_rank(&a, &[0, 1, 2], &z(183));

        let expected = Matrix::from_vec(3, 4, vec![
            z(1), z(0), z(50), z(-11),
            z(0), z(3), z(28), z(-2),
            z(0), z(0), z(61), z(-13),
        ]);

        assert_eq!(h, expected);
    }

    /// Recover the transposed basis from the corresponding tall input.
    ///
    /// Fixture: [the 3-by-4 worked example under *Hermite normal form*, Examples](https://en.wikipedia.org/wiki/Hermite_normal_form#Examples).
    #[test]
    fn col_hnf_modular_full_col_rank_transpose_of_literature_example() {
        let a_t = Matrix::from_vec(4, 3, vec![
            z(2), z(5), z(8),
            z(3), z(6), z(3),
            z(6), z(1), z(1),
            z(2), z(6), z(1),
        ]);

        let h = col_hnf_modular_full_col_rank(&a_t, &[0, 1, 2], &z(183));

        let expected = Matrix::from_vec(4, 3, vec![
            z(1),   z(0),  z(0),
            z(0),   z(3),  z(0),
            z(50),  z(28), z(61),
            z(-11), z(-2), z(-13),
        ]);

        assert_eq!(h, expected);
    }

    /// Recover a known rectangular row form after a unimodular change of generators.
    #[test]
    fn row_hnf_modular_rectangular_roundtrip_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(3, 5, vec![
            z(2), z(1), z(0), z(4), z(-3),
            z(0), z(3), z(2), z(5), z(1),
            z(0), z(0), z(5), z(7), z(-2),
        ]);

        let u = pseudo_random_unimodular(3, 30, 24680);
        let a = u.mul(&h_expected);

        let h = row_hnf_modular_full_row_rank(&a, &[0, 1, 2], &z(30));

        assert_eq!(h, h_expected);
    }

    /// Recover a known rectangular column form after a unimodular change of generators.
    #[test]
    fn col_hnf_modular_rectangular_roundtrip_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(5, 3, vec![
            z(2),  z(0), z(0),
            z(1),  z(3), z(0),
            z(0),  z(2), z(5),
            z(4),  z(5), z(7),
            z(-3), z(1), z(-2),
        ]);

        let v = pseudo_random_unimodular(3, 30, 13579);
        let a = h_expected.mul(&v);

        let h = col_hnf_modular_full_col_rank(&a, &[0, 1, 2], &z(30));

        assert_eq!(h, h_expected);
    }

    /// Compare automatic pivot-column selection with the known row form.
    #[test]
    fn row_hnf_modular_full_row_rank_auto_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(3, 5, vec![
            z(2), z(1), z(0), z(4), z(-3),
            z(0), z(3), z(2), z(5), z(1),
            z(0), z(0), z(5), z(7), z(-2),
        ]);

        let u = pseudo_random_unimodular(3, 35, 111222);
        let a = u.mul(&h_expected);

        let h = row_hnf_modular_full_row_rank_auto(&a, &z(30)).unwrap();

        assert_eq!(h, h_expected);
    }

    /// Compare automatic pivot-row selection with the known column form.
    #[test]
    fn col_hnf_modular_full_col_rank_auto_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(5, 3, vec![
            z(2),  z(0), z(0),
            z(1),  z(3), z(0),
            z(0),  z(2), z(5),
            z(4),  z(5), z(7),
            z(-3), z(1), z(-2),
        ]);

        let v = pseudo_random_unimodular(3, 35, 333444);
        let a = h_expected.mul(&v);

        let h = col_hnf_modular_full_col_rank_auto(&a, &z(30)).unwrap();

        assert_eq!(h, h_expected);
    }

    /// Require full-row-rank discovery to decline a deficient input.
    #[test]
    fn row_hnf_modular_full_row_rank_auto_returns_none_on_rank_deficient() {
        let a = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(2), z(4), z(6),
        ]);

        assert_eq!(row_hnf_modular_full_row_rank_auto(&a, &z(1)), None);
    }

    /// Require full-column-rank discovery to decline a deficient input.
    #[test]
    fn col_hnf_modular_full_col_rank_auto_returns_none_on_rank_deficient() {
        let a = Matrix::from_vec(3, 2, vec![
            z(1), z(2),
            z(2), z(4),
            z(3), z(6),
        ]);

        assert_eq!(col_hnf_modular_full_col_rank_auto(&a, &z(1)), None);
    }

    /// Recover a generated row basis with both the pivot set and the modulus chosen automatically.
    #[test]
    fn row_hnf_modular_full_row_rank_auto_det_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(3, 5, vec![
            z(2), z(1), z(0), z(4), z(-3),
            z(0), z(3), z(2), z(5), z(1),
            z(0), z(0), z(5), z(7), z(-2),
        ]);

        let u = pseudo_random_unimodular(3, 45, 909090);
        let a = u.mul(&h_expected);

        let h = row_hnf_modular_full_row_rank_auto_det(&a).unwrap();

        assert_eq!(h, h_expected);
    }

    /// Recover a generated column basis with both the pivot set and the modulus chosen automatically.
    #[test]
    fn col_hnf_modular_full_col_rank_auto_det_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(5, 3, vec![
            z(2),  z(0), z(0),
            z(1),  z(3), z(0),
            z(0),  z(2), z(5),
            z(4),  z(5), z(7),
            z(-3), z(1), z(-2),
        ]);

        let v = pseudo_random_unimodular(3, 45, 808080);
        let a = h_expected.mul(&v);

        let h = col_hnf_modular_full_col_rank_auto_det(&a).unwrap();

        assert_eq!(h, h_expected);
    }

    /// Recover the three-by-four reference basis without supplying its determinant.
    ///
    /// Fixture: [the 3-by-4 worked example under *Hermite normal form*, Examples](https://en.wikipedia.org/wiki/Hermite_normal_form#Examples).
    #[test]
    fn row_hnf_modular_full_row_rank_auto_det_literature_example() {
        let a = Matrix::from_vec(3, 4, vec![
            z(2), z(3), z(6), z(2),
            z(5), z(6), z(1), z(6),
            z(8), z(3), z(1), z(1),
        ]);

        let h = row_hnf_modular_full_row_rank_auto_det(&a).unwrap();

        let expected = Matrix::from_vec(3, 4, vec![
            z(1), z(0), z(50), z(-11),
            z(0), z(3), z(28), z(-2),
            z(0), z(0), z(61), z(-13),
        ]);

        assert_eq!(h, expected);
    }

    /// Check the optional result when no full-row-rank minor exists.
    #[test]
    fn row_hnf_modular_full_row_rank_auto_det_rank_deficient_returns_none() {
        let a = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(2), z(4), z(6),
        ]);

        assert_eq!(row_hnf_modular_full_row_rank_auto_det(&a), None);
    }

    /// Multiply the recovered left witness into the original full-row-rank matrix.
    #[test]
    fn row_hnf_full_row_rank_witness_by_augmentation() {
        let a = Matrix::from_vec(3, 5, vec![
            z(2), z(1), z(0), z(4), z(-3),
            z(0), z(3), z(2), z(5), z(1),
            z(0), z(0), z(5), z(7), z(-2),
        ]);

        let u = pseudo_random_unimodular(3, 30, 424242);
        let input = u.mul(&a);

        // Augment as [input | I_3].
        let aug = Matrix::hcat(&input, &Matrix::identity(3));

        // Pivot columns must refer to the original input block, not the identity block.
        let h_aug = row_hnf_modular_full_row_rank(&aug, &[0, 1, 2], &z(30));

        let h = h_aug.select_cols(&[0, 1, 2, 3, 4]);
        let witness = h_aug.select_cols(&[5, 6, 7]);

        assert_eq!(h, a);
        assert_eq!(witness.mul(&input), h);
    }

    /// Multiply the original full-column-rank matrix by the recovered right witness.
    #[test]
    fn col_hnf_full_col_rank_witness_by_augmentation() {
        let a = Matrix::from_vec(5, 3, vec![
            z(2),  z(0), z(0),
            z(1),  z(3), z(0),
            z(0),  z(2), z(5),
            z(4),  z(5), z(7),
            z(-3), z(1), z(-2),
        ]);

        let v = pseudo_random_unimodular(3, 30, 515151);
        let input = a.mul(&v);

        // Augment as [ input ]
        //            [ I_3  ].
        let aug = Matrix::vcat(&input, &Matrix::identity(3));

        // Pivot rows must refer to the original input block, not the identity block.
        let h_aug = col_hnf_modular_full_col_rank(&aug, &[0, 1, 2], &z(30));

        let h = h_aug.select_rows(&[0, 1, 2, 3, 4]);
        let witness = h_aug.select_rows(&[5, 6, 7]);

        assert_eq!(h, a);
        assert_eq!(input.mul(&witness), h);
    }
}
