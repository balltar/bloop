//! Shape- and coefficient-dependent dispatch for compact Hermite bases at every rank.

use rug::Integer;

use crate::full_rank_rectangular_hnf::{
    col_hnf_modular_full_col_rank_auto_det,
    row_hnf_modular_full_row_rank_auto_det,
};
use crate::matrix::Matrix;
use crate::rank::{
    find_independent_col_indices,
    find_independent_row_indices,
};
use crate::rank_deficient::{
    add_cols_to_col_hnf,
    add_rows_to_row_hnf,
};

// The dimension/entry limits below bound the empirically tuned region.
// Rank and arithmetic correctness do not depend on these thresholds.
/// Test whether dimensions and entry sizes fall inside the measured dispatch range.
fn tuned(a: &Matrix<Integer>) -> bool {
    a.rows().max(a.cols()) <= 64 && a.data().iter().all(|x| x.significant_bits() <= 40)
}

// Rank defect over F2 lower-bounds the number of cyclic probes required.
// Test the primitive matrix, so an overall power of two cannot hide its rank.
/// Compute nullity over the binary field after stripping shared powers of two on a square of order at most 64.
pub(crate) fn binary_nullity(a: &Matrix<Integer>) -> usize {
    let n = a.rows();
    let mut bit = u32::MAX;
    for x in a.data() {
        if let Some(v) = x.find_one(0) {
            bit = bit.min(v);
        }
        if bit == 0 {
            break;
        }
    }
    if bit == u32::MAX {
        return n;
    }
    let mut pivots = [0u64; 64];
    let mut rank = 0;
    for row in a.data().chunks_exact(n) {
        let mut mask = 0u64;
        for (j, x) in row.iter().enumerate() {
            mask |= u64::from(x.get_bit(bit)) << j;
        }
        while mask != 0 {
            let j = mask.trailing_zeros() as usize;
            if pivots[j] == 0 {
                pivots[j] = mask;
                rank += 1;
                break;
            }
            mask ^= pivots[j];
        }
    }
    n - rank
}

/// Compact row HNF for every integer matrix. See the dispatch chart in the README.
///
/// For the projection branch see [Pauderis and Storjohann, *Computing the Invariant Structure of Integer Matrices*](https://cs.uwaterloo.ca/~astorjoh/issac80-pauderis.pdf). Cutoffs are empirical choices in this crate.
pub fn row_hnf_general_simple(a: &Matrix<Integer>) -> Matrix<Integer> {
    if a.data().iter().all(|entry| entry == &0) {
        return Matrix::zero(0, a.cols());
    }

    if tuned(a) {
        if a.rows().max(a.cols()) <= 6 && a.data().iter().all(|x| x.significant_bits() <= 8) {
            if let Some(h) = crate::word_hnf::try_hnf(a) {
                return h;
            }
        }
        if a.rows() == a.cols()
            && a.rows() >= 16
            && binary_nullity(a) < if a.rows() >= 32 { 10 } else { 4 }
        {
            thread_local! {
                static PROBES: std::cell::RefCell<rug::rand::RandState<'static>> =
                    std::cell::RefCell::new(rug::rand::RandState::new());
            }
            let result = PROBES.with(|rng| {
                crate::projection_hnf::row_hnf_projection_batched(a, &mut rng.borrow_mut(), 12, 1)
            });
            if let Some(result) = result {
                return result.h;
            }
        }
        if a.data().iter().all(|x| x.significant_bits() <= 8) {
            if let Some(h) = crate::word_hnf::try_insert(a) { return h; }
        }
        return add_rows_to_row_hnf(a, 0);
    }

    let independent_rows = find_independent_row_indices(a);
    if independent_rows.is_empty() {
        // All probe primes may divide every entry of a nonzero input.
        return add_rows_to_row_hnf(a, 0);
    }

    let (basis_rows, leftover_rows) = a.split_on_rows(&independent_rows);
    let Some(h) = row_hnf_modular_full_row_rank_auto_det(&basis_rows) else {
        return add_rows_to_row_hnf(a, 0);
    };

    if leftover_rows.rows() == 0 {
        return h;
    }

    let stacked = Matrix::vcat(&h, &leftover_rows);

    add_rows_to_row_hnf(&stacked, h.rows())
}

/// Simple baseline column-HNF for an arbitrary integer matrix.
///
/// Column-symmetric analogue of [`row_hnf_general_simple`].
pub fn col_hnf_general_simple(a: &Matrix<Integer>) -> Matrix<Integer> {
    if a.data().iter().all(|entry| entry == &0) {
        return Matrix::zero(a.rows(), 0);
    }

    if tuned(a) { return row_hnf_general_simple(&a.transpose()).transpose(); }

    let independent_cols = find_independent_col_indices(a);
    if independent_cols.is_empty() {
        // All probe primes may divide every entry of a nonzero input.
        return add_cols_to_col_hnf(a, 0);
    }

    let (basis_cols, leftover_cols) = a.split_on_cols(&independent_cols);
    let Some(h) = col_hnf_modular_full_col_rank_auto_det(&basis_cols) else {
        return add_cols_to_col_hnf(a, 0);
    };

    if leftover_cols.cols() == 0 {
        return h;
    }

    let stacked = Matrix::hcat(&h, &leftover_cols);

    add_cols_to_col_hnf(&stacked, h.cols())
}

/// Unit tests for general hnf.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::unimodular::pseudo_random_unimodular;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Preserve ambient column count in the empty basis of a zero row lattice.
    #[test]
    fn row_hnf_general_simple_zero_matrix() {
        let a = Matrix::from_vec(3, 4, vec![
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
        ]);

        let h = row_hnf_general_simple(&a);

        assert_eq!(h, Matrix::zero(0, 4));
    }

    /// Remove redundant row generators after an integral change of basis.
    #[test]
    fn row_hnf_general_simple_absorbs_redundant_rows_after_unimodular_mix() {
        let h_expected = Matrix::from_vec(2, 4, vec![
            z(2), z(1), z(3), z(-1),
            z(0), z(4), z(2), z(5),
        ]);

        let redundant = Matrix::from_vec(2, 4, vec![
            // 3 row0 - row1
            z(6), z(-1), z(7), z(-8),
            // row0 + 2 row1
            z(2), z(9), z(7), z(9),
        ]);

        let generators = Matrix::vcat(&h_expected, &redundant);

        let u = pseudo_random_unimodular(4, 40, 123123);
        let a = u.mul(&generators);

        let h = row_hnf_general_simple(&a);

        assert_eq!(h, h_expected);
    }

    /// Detect enlargement of the integral row lattice at fixed rational rank.
    #[test]
    fn row_hnf_general_simple_can_enlarge_lattice_from_redundant_generators() {
        let generators = Matrix::from_vec(3, 2, vec![
            z(2), z(0),
            z(0), z(2),
            z(1), z(1),
        ]);

        let u = pseudo_random_unimodular(3, 35, 456456);
        let a = u.mul(&generators);

        let h = row_hnf_general_simple(&a);

        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(1),
            z(0), z(2),
        ]);

        assert_eq!(h, expected);
    }

    /// Remove redundant column generators after an integral change of basis.
    #[test]
    fn col_hnf_general_simple_absorbs_redundant_cols_after_unimodular_mix() {
        let h_expected = Matrix::from_vec(4, 2, vec![
            z(2),  z(0),
            z(1),  z(4),
            z(3),  z(2),
            z(-1), z(5),
        ]);

        let redundant = Matrix::from_vec(4, 2, vec![
            z(6),  z(2),
            z(-1), z(9),
            z(7),  z(7),
            z(-8), z(9),
        ]);

        let generators = Matrix::hcat(&h_expected, &redundant);

        let v = pseudo_random_unimodular(4, 40, 789789);
        let a = generators.mul(&v);

        let h = col_hnf_general_simple(&a);

        assert_eq!(h, h_expected);
    }

    /// Detect enlargement of the integral column lattice at fixed rational rank.
    #[test]
    fn col_hnf_general_simple_can_enlarge_lattice_from_redundant_generators() {
        let generators = Matrix::from_vec(2, 3, vec![
            z(2), z(0), z(1),
            z(0), z(2), z(1),
        ]);

        let v = pseudo_random_unimodular(3, 35, 987987);
        let a = generators.mul(&v);

        let h = col_hnf_general_simple(&a);

        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(0),
            z(1), z(2),
        ]);

        assert_eq!(h, expected);
    }

    /// Recover the prescribed row lattice with many more generators than pivots.
    #[test]
    fn row_hnf_general_simple_generated_redundant_many_rows() {
        let h_expected = Matrix::from_vec(3, 5, vec![
            z(2), z(1), z(0), z(4), z(-3),
            z(0), z(3), z(2), z(5), z(1),
            z(0), z(0), z(5), z(7), z(-2),
        ]);

        let coeffs = Matrix::from_vec(4, 3, vec![
            z(3),  z(-1), z(0),
            z(1),  z(2),  z(-1),
            z(-2), z(0),  z(1),
            z(4),  z(1),  z(3),
        ]);

        let redundant = coeffs.mul(&h_expected);
        let generators = Matrix::vcat(&h_expected, &redundant);

        let u = pseudo_random_unimodular(generators.rows(), 70, 123456789);
        let a = u.mul(&generators);

        let out = row_hnf_general_simple(&a);

        assert_eq!(out, h_expected);
        assert!(crate::hnf_verify::is_row_hnf(&out));
    }

    /// Recover the prescribed column lattice with many more generators than pivots.
    #[test]
    fn col_hnf_general_simple_generated_redundant_many_cols() {
        let h_expected = Matrix::from_vec(5, 3, vec![
            z(2),  z(0), z(0),
            z(1),  z(3), z(0),
            z(0),  z(2), z(5),
            z(4),  z(5), z(7),
            z(-3), z(1), z(-2),
        ]);

        let coeffs = Matrix::from_vec(3, 4, vec![
            z(3),  z(1),  z(-2), z(4),
            z(-1), z(2),  z(0),  z(1),
            z(0),  z(-1), z(1),  z(3),
        ]);

        let redundant = h_expected.mul(&coeffs);
        let generators = Matrix::hcat(&h_expected, &redundant);

        let v = pseudo_random_unimodular(generators.cols(), 70, 987654321);
        let a = generators.mul(&v);

        let out = col_hnf_general_simple(&a);

        assert_eq!(out, h_expected);
        assert!(crate::hnf_verify::is_col_hnf(&out));
    }

    /// Normalize a lattice generated by a single row.
    #[test]
    fn row_hnf_general_simple_single_generator_lattice() {
        let a = Matrix::from_vec(4, 4, vec![
            z(6),  z(9),  z(12), z(15),
            z(2),  z(3),  z(4),  z(5),
            z(-4), z(-6), z(-8), z(-10),
            z(8),  z(12), z(16), z(20),
        ]);

        let out = row_hnf_general_simple(&a);

        let expected = Matrix::from_vec(1, 4, vec![
            z(2), z(3), z(4), z(5),
        ]);

        assert_eq!(out, expected);
        assert!(crate::hnf_verify::is_row_hnf(&out));
    }

    /// Normalize a lattice generated by a single column.
    #[test]
    fn col_hnf_general_simple_single_generator_lattice() {
        let a = Matrix::from_vec(4, 4, vec![
            z(6),  z(2),  z(-4), z(8),
            z(9),  z(3),  z(-6), z(12),
            z(12), z(4),  z(-8), z(16),
            z(15), z(5),  z(-10), z(20),
        ]);

        let out = col_hnf_general_simple(&a);

        let expected = Matrix::from_vec(4, 1, vec![
            z(2),
            z(3),
            z(4),
            z(5),
        ]);

        assert_eq!(out, expected);
        assert!(crate::hnf_verify::is_col_hnf(&out));
    }
}
