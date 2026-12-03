//! Regression tests for shape preservation, insertion order and unlucky rank primes.

use rug::Integer;
use zzmat::{col_hnf, matrix::Matrix, rank_deficient::{add_cols_to_col_hnf, add_rows_to_row_hnf}, row_hnf};

/// Insert an earlier pivot without changing the integer index of the expected basis.
#[test]
fn insertion_preserves_index_when_new_pivot_precedes_existing_pivot() {
    let a = Matrix::from_vec(2, 2, vec![0.into(), 2.into(), 1.into(), 1.into()]);
    let expected = Matrix::from_vec(2, 2, vec![1.into(), 1.into(), 0.into(), 2.into()]);
    assert_eq!(add_rows_to_row_hnf(&a, 1), expected);
    assert_eq!(add_cols_to_col_hnf(&a.transpose(), 1), expected.transpose());
}

/// Recover a leading coefficient that vanishes modulo the first probe prime.
#[test]
fn modular_prime_can_hide_the_leading_entry() {
    let a = Matrix::from_vec(1, 2, vec![(-101).into(), 1.into()]);
    let expected = Matrix::from_vec(1, 2, vec![101.into(), (-1).into()]);
    assert_eq!(row_hnf(&a), expected);
    assert_eq!(col_hnf(&a.transpose()), expected.transpose());
}

/// Recover positive rank even when every configured probe misses the input.
#[test]
fn all_probe_primes_can_miss_positive_rank() {
    let p = zzmat::pernet_stein::PERNET_STEIN_PRIMES.iter().fold(Integer::from(1), |n, p| n * p);
    let a = Matrix::from_vec(1, 1, vec![p]);
    assert_eq!(row_hnf(&a), a);
    assert_eq!(col_hnf(&a), a);
}

/// Retain ambient row or column count in the corresponding compact empty basis.
#[test]
fn empty_dimensions_preserve_ambient_space() {
    for (m, n) in [(0, 0), (0, 3), (4, 0), (3, 5)] {
        let a = Matrix::zero(m, n);
        assert_eq!(row_hnf(&a), Matrix::zero(0, n));
        assert_eq!(col_hnf(&a), Matrix::zero(m, 0));
    }
}
