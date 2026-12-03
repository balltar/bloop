//! Modular rank-profile searches and selection of independent rows and columns.

// src/rank.rs

use rug::Integer;

use crate::matrix::Matrix;
use crate::modular_matrix::{
    full_col_rank_pivot_rows_mod_p,
    full_row_rank_pivot_cols_mod_p,
    ModMatrix,
};

/// Small deterministic list of odd primes for modular rank-profile search.
///
/// A full-rank integer matrix can drop rank modulo primes dividing all usable
/// full-rank minors. Trying several primes makes this robust in practice while
/// keeping failures reproducible.
const DEFAULT_RANK_PRIMES: &[u64] = &[
    101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179,
    181, 191, 193, 197, 199, 211, 223, 227,
];

/// Find pivot columns proving full row rank over `Z`.
///
/// This tries several word-size primes. For each prime `p`, it computes a row
/// echelon form of `a mod p`. If the modular rank equals `a.rows()`, the pivot
/// columns found modulo `p` select an integer minor whose determinant is not
/// divisible by `p`; hence that minor is nonzero over `Z`.
///
/// Returns `None` if no listed prime proves full row rank. This does not prove
/// rank deficiency over `Z`; it only means the current prime list failed.
pub fn find_full_row_rank_pivot_cols(a: &Matrix<Integer>) -> Option<Vec<usize>> {
    find_full_row_rank_pivot_cols_with_primes(a, DEFAULT_RANK_PRIMES)
}

/// Same as [`find_full_row_rank_pivot_cols`], but with caller-supplied primes.
pub fn find_full_row_rank_pivot_cols_with_primes(
    a: &Matrix<Integer>,
    primes: &[u64],
) -> Option<Vec<usize>> {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Profile);
    assert!(a.rows() <= a.cols());

    for &p in primes {
        if p < 2 {
            continue;
        }

        if let Some(cols) = full_row_rank_pivot_cols_mod_p(a, p) {
            return Some(cols);
        }
    }

    None
}

/// Find pivot rows proving full column rank over `Z`.
///
/// This is the column-rank symmetric analogue of
/// [`find_full_row_rank_pivot_cols`]. If it returns `Some(rows)`, those rows
/// select a nonsingular integer square block.
pub fn find_full_col_rank_pivot_rows(a: &Matrix<Integer>) -> Option<Vec<usize>> {
    find_full_col_rank_pivot_rows_with_primes(a, DEFAULT_RANK_PRIMES)
}

/// Same as [`find_full_col_rank_pivot_rows`], but with caller-supplied primes.
pub fn find_full_col_rank_pivot_rows_with_primes(
    a: &Matrix<Integer>,
    primes: &[u64],
) -> Option<Vec<usize>> {
    assert!(a.cols() <= a.rows());

    for &p in primes {
        if p < 2 {
            continue;
        }

        if let Some(rows) = full_col_rank_pivot_rows_mod_p(a, p) {
            return Some(rows);
        }
    }

    None
}

/// Find independent row indices using modular echelon on `A^T`.
///
/// This returns a row subset that is independent modulo some prime. It is a
/// practical certificate of integer row independence. It does not prove that
/// the returned rows generate the full integer row lattice; the remaining rows
/// must still be inserted exactly.
pub fn find_independent_row_indices(a: &Matrix<Integer>) -> Vec<usize> {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Profile);
    find_independent_col_indices(&a.transpose())
}

/// Find independent column indices using modular echelon on `A`.
pub fn find_independent_col_indices(a: &Matrix<Integer>) -> Vec<usize> {
    let mut best = Vec::new();

    for &p in DEFAULT_RANK_PRIMES {
        let mut m = ModMatrix::from_integer_matrix_mod_p(a, p);
        let pivots = m.row_echelon();

        // A nonzero maximal minor modulo p is also nonzero over Z.
        // No later prime can improve this rank, and ties keep the first basis.
        if pivots.len() == a.rows().min(a.cols()) {
            return pivots;
        }
        if pivots.len() > best.len() {
            best = pivots;
        }
    }

    best
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Ordered indices selecting an integer minor certified nonsingular modulo a probe prime.
pub struct FullRankSquareSubmatrix {
    /// Original rows of the nonsingular minor in pivot order.
    pub selected_rows: Vec<usize>,
    /// Original columns of the minor in pivot order.
    pub selected_cols: Vec<usize>,
}

/// Find a nonsingular square submatrix using modular echelon data.
///
/// Returns row and column indices of the same length `r` such that
///
/// ```text
/// A[selected_rows, selected_cols]
/// ```
///
/// is nonsingular over `Z`.
///
/// Certification: for some tested prime `p`, the selected submatrix is
/// nonsingular modulo `p`; therefore its determinant is nonzero over `Z`.
///
/// This is not a full rank-profile-matrix computation. It is only a practical
/// full-rank minor certificate.
pub fn find_full_rank_square_submatrix(
    a: &Matrix<Integer>,
) -> Option<FullRankSquareSubmatrix> {
    find_full_rank_square_submatrix_with_primes(a, DEFAULT_RANK_PRIMES)
}

/// Same as [`find_full_rank_square_submatrix`], but with caller-supplied primes.
pub fn find_full_rank_square_submatrix_with_primes(
    a: &Matrix<Integer>,
    primes: &[u64],
) -> Option<FullRankSquareSubmatrix> {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Profile);
    let mut best: Option<FullRankSquareSubmatrix> = None;

    for &p in primes {
        if p < 2 {
            continue;
        }

        let mut m = ModMatrix::from_integer_matrix_mod_p(a, p);
        let info = m.row_echelon_info();

        if info.rank == 0 {
            continue;
        }

        let candidate = FullRankSquareSubmatrix {
            selected_rows: info.pivot_rows,
            selected_cols: info.pivot_cols,
        };

        if best
            .as_ref()
            .map(|b| candidate.selected_rows.len() > b.selected_rows.len())
            .unwrap_or(true)
        {
            best = Some(candidate);
        }
    }

    best
}

/// Unit tests for rank.
#[cfg(test)]
mod tests {
    use super::*;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Find columns supporting an invertible minor for a full-row-rank input.
    #[test]
    fn finds_full_row_rank_pivot_cols() {
        let a = Matrix::from_vec(2, 3, vec![
            z(2), z(4), z(6),
            z(3), z(5), z(7),
        ]);

        let pivots = find_full_row_rank_pivot_cols(&a).unwrap();
        assert_eq!(pivots, vec![0, 1]);
    }

    /// Find rows supporting an invertible minor for a full-column-rank input.
    #[test]
    fn finds_full_col_rank_pivot_rows() {
        let a = Matrix::from_vec(3, 2, vec![
            z(2), z(3),
            z(4), z(5),
            z(6), z(7),
        ]);

        let pivots = find_full_col_rank_pivot_rows(&a).unwrap();
        assert_eq!(pivots, vec![0, 1]);
    }

    /// Recover a column minor after a first prime hides the row rank.
    #[test]
    fn retries_after_bad_prime_for_row_rank() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(1),
        ]);

        let primes = [2, 3];
        let pivots = find_full_row_rank_pivot_cols_with_primes(&a, &primes).unwrap();

        assert_eq!(pivots, vec![0, 1]);
    }

    /// Recover a row minor after a first prime hides the column rank.
    #[test]
    fn retries_after_bad_prime_for_col_rank() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(1),
        ]);

        let primes = [2, 3];
        let pivots = find_full_col_rank_pivot_rows_with_primes(&a, &primes).unwrap();

        assert_eq!(pivots, vec![0, 1]);
    }

    /// Decline a full-row-rank certificate when rows are dependent.
    #[test]
    fn returns_none_for_rank_deficient_row_matrix() {
        let a = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(2), z(4), z(6),
        ]);

        assert_eq!(find_full_row_rank_pivot_cols(&a), None);
    }

    /// Decline a full-column-rank certificate when columns are dependent.
    #[test]
    fn returns_none_for_rank_deficient_col_matrix() {
        let a = Matrix::from_vec(3, 2, vec![
            z(1), z(2),
            z(2), z(4),
            z(3), z(6),
        ]);

        assert_eq!(find_full_col_rank_pivot_rows(&a), None);
    }

    /// Select a nonsingular submatrix inside a deficient rectangular matrix.
    #[test]
    fn finds_full_rank_square_submatrix_for_rank_deficient_rectangular_matrix() {
        let a = Matrix::from_vec(3, 4, vec![
            z(1), z(2), z(3), z(4),
            z(2), z(4), z(6), z(8),
            z(0), z(1), z(0), z(1),
        ]);

        let minor = find_full_rank_square_submatrix(&a).unwrap();

        assert_eq!(minor.selected_rows.len(), 2);
        assert_eq!(minor.selected_cols.len(), 2);

        let b = a
            .select_rows(&minor.selected_rows)
            .select_cols(&minor.selected_cols);

        assert_ne!(crate::solve::det_bareiss(&b), z(0));
    }

    /// Return no nonempty certified minor for a zero matrix.
    #[test]
    fn find_full_rank_square_submatrix_returns_none_for_zero_matrix() {
        let a = Matrix::from_vec(3, 4, vec![
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
        ]);

        assert_eq!(find_full_rank_square_submatrix(&a), None);
    }

    /// Try a subsequent prime when the initial probe misses the required minor.
    #[test]
    fn find_full_rank_square_submatrix_retries_bad_prime() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(1),
        ]);

        let minor = find_full_rank_square_submatrix_with_primes(&a, &[2, 3]).unwrap();

        assert_eq!(minor.selected_rows.len(), 2);
        assert_eq!(minor.selected_cols.len(), 2);

        let b = a
            .select_rows(&minor.selected_rows)
            .select_cols(&minor.selected_cols);

        assert_ne!(crate::solve::det_bareiss(&b), z(0));
    }

    /// Match the number of rows with an independent set of columns in a wide matrix.
    #[test]
    fn find_full_rank_square_submatrix_for_full_rank_wide_matrix() {
        let a = Matrix::from_vec(2, 4, vec![
            z(2), z(4), z(6), z(8),
            z(3), z(5), z(7), z(9),
        ]);

        let minor = find_full_rank_square_submatrix(&a).unwrap();

        assert_eq!(minor.selected_rows.len(), 2);
        assert_eq!(minor.selected_cols.len(), 2);

        let b = a
            .select_rows(&minor.selected_rows)
            .select_cols(&minor.selected_cols);

        assert_ne!(crate::solve::det_bareiss(&b), z(0));
    }
}
