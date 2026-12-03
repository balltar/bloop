//! Pernet--Stein-style row-HNF orchestration.
//!
//! This optional reduced-core driver can be compared directly with the default dispatcher.
//!
//! The workflow is:
//!
//! ```text
//! modular full-rank minor discovery
//!     ↓
//! minor-gcd row combination
//!     ↓
//! reduced square HNF
//!     ↓
//! extend columns by kernel-corrected rational solve
//!     ↓
//! insert leftover original rows exactly
//!     ↓
//! verify row-HNF shape / retry prime
//! ```
//!
//! The design follows FLINT's `fmpz_mat_hnf_pernet_stein` structure: choose
//! modular rank data, construct a reduced square problem, recurse or call a
//! determinant-modular square HNF routine, extend columns, then insert remaining
//! rows exactly. FLINT uses implementation cutoffs based on size/bit-size and
//! checks whether the determinant is a small coefficient before recursing; here
//! those choices are exposed as simple constants so they are easy to tune.
//!
//! This module should be viewed as an optimized orchestration layer. The stable
//! correctness baseline remains `general_hnf::row_hnf_general_simple`.
//!
//! [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017) and [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).

use rug::{Complete, Integer};

use crate::integer_ops::bezout_2x2;
use crate::matrix::Matrix;

use crate::solve::{
    det_bareiss,
    mul_common_den_right_assert_integer,
    solve_with_kernel_correction_common_den,
};

/// Construct a Bézout row combination whose determinant is a gcd of two minors.
///
/// # Input shape
///
/// `b` has shape `(r-2) × (r-1)`.
/// `c` and `d` each have shape `1 × (r-1)`.
///
/// Think of the two square matrices:
///
/// ```text
/// [ b ]        [ b ]
/// [ c ]   and  [ d ]
/// ```
///
/// both of shape `(r-1) × (r-1)`.
///
/// # Output
///
/// Returns `(g, row)` where:
///
/// ```text
/// g = gcd(det([b;c]), det([b;d]))
/// row = s*c + t*d
/// ```
///
/// for Bézout coefficients
///
/// ```text
/// s*det([b;c]) + t*det([b;d]) = g.
/// ```
///
/// Consequently, by multilinearity of determinant in the last row:
///
/// ```text
/// det([b; row]) = g.
/// ```
///
/// # Why this is useful
///
/// This is the determinant/Bézout primitive used in Pernet--Stein-style HNF
/// recursion. Instead of computing HNF directly on a rank-`r` problem, one
/// constructs a smaller `(r-1) × (r-1)` square problem whose determinant is a
/// gcd of two adjacent maximal minors. That determinant `g` can then serve as
/// the determinant modulus for a modular square-HNF call, or as the determinant
/// data for a recursive call.
///
/// This function only performs the local arithmetic construction. It does not
/// choose the rows/columns, recurse, or verify pivot structure.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn combine_last_two_rows_by_minor_gcd(
    b: &Matrix<Integer>,
    c: &Matrix<Integer>,
    d: &Matrix<Integer>,
) -> (Integer, Matrix<Integer>) {
    assert_eq!(c.rows(), 1);
    assert_eq!(d.rows(), 1);
    assert_eq!(c.cols(), d.cols());
    assert_eq!(b.cols(), c.cols());
    assert_eq!(b.rows() + 1, b.cols());

    let bc = Matrix::vcat(b, c);
    let bd = Matrix::vcat(b, d);

    let det_c = det_bareiss(&bc);
    let det_d = det_bareiss(&bd);

    let (g, s, t, _u, _v) = bezout_2x2(&det_c, &det_d);

    let mut row = Matrix::zero(1, c.cols());

    for j in 0..c.cols() {
        let sc: Integer = (&s * &c[(0, j)]).complete();
        let td: Integer = (&t * &d[(0, j)]).complete();
        row[(0, j)] = sc + td;
    }

    (g, row)
}

/// Compute the Bézout combination data for the Pernet--Stein rank-drop step.
///
/// # Input
///
/// - `a` is the original integer matrix.
/// - `selected_rows` has length `r`.
/// - `pivot_cols` has length `r`.
///
/// The function uses:
///
/// ```text
/// B = A[selected_rows[0..r-2], pivot_cols[0..r-1]]
/// c = A[selected_rows[r-2],     pivot_cols[0..r-1]]
/// d = A[selected_rows[r-1],     pivot_cols[0..r-1]]
/// ```
///
/// It computes:
///
/// ```text
/// d1 = det([B;c])
/// d2 = det([B;d])
/// g  = gcd(d1,d2)
/// s*d1 + t*d2 = g
/// ```
///
/// and returns `(g,s,t)`.
///
/// The reduced row is then:
///
/// ```text
/// s * A[selected_rows[r-2], *] + t * A[selected_rows[r-1], *].
/// ```
///
/// This function does not build the reduced matrices. Use
/// [`build_reduced_square`] and [`build_reduced_full_width`] for that.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn reduced_problem_combination(
    a: &Matrix<Integer>,
    selected_rows: &[usize],
    pivot_cols: &[usize],
) -> (Integer, Integer, Integer) {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Determinants);
    assert_eq!(selected_rows.len(), pivot_cols.len());

    let r = selected_rows.len();
    assert!(r >= 2);

    for &i in selected_rows {
        assert!(i < a.rows());
    }

    for &j in pivot_cols {
        assert!(j < a.cols());
    }

    let b_rows = &selected_rows[..(r - 2)];
    let minor_cols = &pivot_cols[..(r - 1)];

    let b = a.select_rows(b_rows).select_cols(minor_cols);
    let c = a.select_rows(&[selected_rows[r - 2]]).select_cols(minor_cols);
    let d = a.select_rows(&[selected_rows[r - 1]]).select_cols(minor_cols);

    let bc = Matrix::vcat(&b, &c);
    let bd = Matrix::vcat(&b, &d);

    let det_c = det_bareiss(&bc);
    let det_d = det_bareiss(&bd);

    let (g, s, t, _u, _v) = bezout_2x2(&det_c, &det_d);

    (g, s, t)
}

/// Build the reduced square matrix `C` for the Pernet--Stein rank-drop step.
///
/// This constructs an `(r-1) × (r-1)` matrix from:
///
/// ```text
/// rows:
///     selected_rows[0..r-2]
///     s*selected_rows[r-2] + t*selected_rows[r-1]
///
/// columns:
///     pivot_cols[0..r-1]
/// ```
///
/// If `(g,s,t)` came from [`reduced_problem_combination`], then:
///
/// ```text
/// abs(det(C)) = g.
/// ```
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn build_reduced_square(
    a: &Matrix<Integer>,
    selected_rows: &[usize],
    pivot_cols: &[usize],
    s: &Integer,
    t: &Integer,
) -> Matrix<Integer> {
    assert_eq!(selected_rows.len(), pivot_cols.len());

    let r = selected_rows.len();
    assert!(r >= 2);

    for &i in selected_rows {
        assert!(i < a.rows());
    }

    for &j in pivot_cols {
        assert!(j < a.cols());
    }

    let out_rows = r - 1;
    let out_cols = r - 1;

    let mut out = Matrix::zero(out_rows, out_cols);

    for out_i in 0..(r - 2) {
        let src_i = selected_rows[out_i];

        for out_j in 0..(r - 1) {
            let src_j = pivot_cols[out_j];
            out[(out_i, out_j)] = a[(src_i, src_j)].clone();
        }
    }

    let row_c = selected_rows[r - 2];
    let row_d = selected_rows[r - 1];

    for out_j in 0..(r - 1) {
        let src_j = pivot_cols[out_j];

        let sc: Integer = (s * &a[(row_c, src_j)]).complete();
        let td: Integer = (t * &a[(row_d, src_j)]).complete();

        out[(r - 2, out_j)] = sc + td;
    }

    out
}

/// Build the full-width reduced matrix for the Pernet--Stein rank-drop step.
///
/// This constructs an `(r-1) × n` matrix from:
///
/// ```text
/// rows:
///     selected_rows[0..r-2]
///     s*selected_rows[r-2] + t*selected_rows[r-1]
///
/// columns:
///     all columns of `a`
/// ```
///
/// This is the matrix whose HNF on the pivot columns is later extended to all
/// columns by a rational-solve step.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn build_reduced_full_width(
    a: &Matrix<Integer>,
    selected_rows: &[usize],
    s: &Integer,
    t: &Integer,
) -> Matrix<Integer> {
    let r = selected_rows.len();
    assert!(r >= 2);

    for &i in selected_rows {
        assert!(i < a.rows());
    }

    let mut out = Matrix::zero(r - 1, a.cols());

    for out_i in 0..(r - 2) {
        let src_i = selected_rows[out_i];

        for j in 0..a.cols() {
            out[(out_i, j)] = a[(src_i, j)].clone();
        }
    }

    let row_c = selected_rows[r - 2];
    let row_d = selected_rows[r - 1];

    for j in 0..a.cols() {
        let sc: Integer = (s * &a[(row_c, j)]).complete();
        let td: Integer = (t * &a[(row_d, j)]).complete();

        out[(r - 2, j)] = sc + td;
    }

    out
}

/// Extend a reduced HNF block to all columns, FLINT `add_columns` style.
///
/// # Input
///
/// `b_full` has shape `n × N`.
///
/// Its first `n` columns form the leading square block used for extension.
/// The remaining columns are the columns to be transformed.
///
/// `h1` has shape `n × n` and is the already-computed HNF block for the first
/// `n` columns.
///
/// # Output
///
/// Returns
///
/// ```text
/// [ h1 | h1 * X ]
/// ```
///
/// where `X` solves
///
/// ```text
/// b_full[:, 0..n] * X = b_full[:, n..N].
/// ```
///
/// # Why this exists
///
/// In the Pernet--Stein recursion, after computing the HNF of the reduced
/// square/pivot-column problem, one must extend that HNF to the remaining
/// ambient columns. FLINT's `add_columns` does this by solving a rational
/// system and multiplying by the HNF block, rather than constructing an
/// explicit unimodular witness.
///
/// This wrapper keeps the HNF-specific assembly here, while the kernel-corrected
/// solve itself lives in `solve.rs`.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn extend_reduced_hnf_columns(
    b_full: &Matrix<Integer>,
    h1: &Matrix<Integer>,
) -> Matrix<Integer> {
    let n = h1.rows();

    assert_eq!(h1.rows(), h1.cols());
    assert_eq!(b_full.rows(), n);
    assert!(b_full.cols() >= n);

    if b_full.cols() == n {
        return h1.clone();
    }

    let leading_cols: Vec<usize> = (0..n).collect();
    let extra_cols: Vec<usize> = (n..b_full.cols()).collect();

    let leading = b_full.select_cols(&leading_cols);
    let extra = b_full.select_cols(&extra_cols);

    let x = solve_with_kernel_correction_common_den(&leading, &extra);
    let transformed = mul_common_den_right_assert_integer(h1, &x);

    Matrix::hcat(h1, &transformed)
}

use crate::full_rank_rectangular_hnf::row_hnf_modular_full_row_rank_auto_det;
use crate::full_rank_square_hnf::row_hnf_modular_square_full_rank;
use crate::hnf_verify::is_row_hnf;
use crate::rank::find_full_rank_square_submatrix_with_primes;
use crate::rank_deficient::add_rows_to_row_hnf;

// FLINT's dispatcher uses empirical size/bit-size cutoffs before choosing its
// Pernet--Stein path, and the Pernet--Stein routine recurses only when the
// reduced matrix has more than three rows and the determinant is not a small
// coefficient. We expose analogous policy choices as constants rather than
// baking them into control flow. These are performance choices, not correctness
// assumptions.

/// Minimum reduced square dimension for Pernet--Stein recursion.
///
/// FLINT recurses only when the reduced matrix has more than three rows.
/// For smaller reduced square problems, it directly calls its determinant
/// modular HNF routine.
///
/// We mirror that policy here:
///
/// ```text
/// recurse only if C.rows() > 3
/// ```
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub const PERNET_STEIN_MIN_RECURSE_DIM: usize = 4;

/// Bit-size threshold used as a stand-in for FLINT's "multi-precision det" test.
///
/// FLINT checks whether the determinant `g` is a small machine coefficient or
/// a multi-precision integer. In Rust/Rug we expose this as a tunable bit-size
/// cutoff. The initial conservative choice is 64 bits.
///
/// This is a performance policy, not a mathematical condition.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub const PERNET_STEIN_LARGE_DET_BITS: u32 = 64;

/// Deterministic retry primes for the Pernet--Stein driver.
///
/// FLINT uses random primes and retries when modular pivot data is unlucky.
/// For tests and reproducibility we use a fixed list.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub const PERNET_STEIN_PRIMES: &[u64] = &[
    101, 103, 107, 109, 113, 127, 131, 137,
    139, 149, 151, 157, 163, 167, 173, 179,
    181, 191, 193, 197, 199, 211, 223, 227,
];

/// Decide whether to recurse on the reduced square problem.
///
/// This mirrors the shape of FLINT's internal Pernet--Stein base-case policy:
///
/// ```text
/// if C.rows() > 3 and determinant is "large":
///     recurse
/// else:
///     call determinant-modular square HNF
/// ```
///
/// The exact FLINT test is implementation-specific because FLINT distinguishes
/// small machine coefficients from multi-precision integers. Here we approximate
/// that with a bit threshold.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn should_recurse_pernet_stein(c: &Matrix<Integer>, det: &Integer) -> bool {
    c.rows() >= PERNET_STEIN_MIN_RECURSE_DIM
        && det.significant_bits() > PERNET_STEIN_LARGE_DET_BITS
}

/// Check all coefficients before accepting a modular rank-zero result.
fn is_zero_matrix(a: &Matrix<Integer>) -> bool {
    for i in 0..a.rows() {
        if !a.row_is_zero(i) {
            return false;
        }
    }

    true
}

/// List original row generators still needed after constructing the reduced problem.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
fn indices_not_in_initial_reduced_rows(
    total_rows: usize,
    selected_rows: &[usize],
) -> Vec<usize> {
    let r = selected_rows.len();

    if r < 2 {
        return (0..total_rows)
            .filter(|&i| !selected_rows.contains(&i))
            .collect();
    }

    // The reduced problem keeps selected_rows[0..r-2] literally and replaces
    // selected_rows[r-2], selected_rows[r-1] by a Bezout combination.
    //
    // To recover the original row lattice, we must insert the two original
    // final selected rows, plus all rows not selected at all.
    let kept_literal = &selected_rows[..(r - 2)];

    (0..total_rows)
        .filter(|&i| !kept_literal.contains(&i))
        .collect()
}

/// Undo the pivot-column ordering after extending the reduced Hermite basis.
fn merge_extended_columns_back(
    extended_ordered: &Matrix<Integer>,
    leading_cols: &[usize],
    total_cols: usize,
) -> Matrix<Integer> {
    let n = leading_cols.len();

    assert_eq!(extended_ordered.cols(), total_cols);
    assert!(n <= total_cols);

    let h_block_cols: Vec<usize> = (0..n).collect();
    let rest_block_cols: Vec<usize> = (n..total_cols).collect();

    let h_block = extended_ordered.select_cols(&h_block_cols);
    let rest_block = extended_ordered.select_cols(&rest_block_cols);

    Matrix::merge_cols(leading_cols, &h_block, &rest_block)
}

/// Attempt one Pernet--Stein-style row-HNF step using a single prime.
///
/// # What this does
///
/// This is the first actual Pernet--Stein orchestration layer.
///
/// Given an arbitrary integer matrix `a`, it:
///
/// 1. uses modular echelon over `F_p` to find a full-rank square minor;
/// 2. builds the Pernet--Stein reduced square problem;
/// 3. computes the HNF of that smaller square problem, either recursively or by
///    determinant-modular square HNF;
/// 4. extends the reduced HNF back to all columns using the FLINT-style
///    `add_columns` operation;
/// 5. inserts the original leftover rows exactly using gcd row insertion;
/// 6. checks syntactic row-HNF shape.
///
/// # Why this returns `Option`
///
/// The modular rank data can be unlucky for a chosen prime. FLINT detects this
/// by checking pivot structure and retries another random prime. Here we return
/// `None` when the selected prime fails to produce a coherent HNF-shaped result.
/// The multi-prime wrapper retries using [`PERNET_STEIN_PRIMES`].
///
/// # Important limitation
///
/// This is a conservative driver. It verifies HNF shape, but does not yet carry
/// a witness matrix. Lattice correctness comes from exact insertion and from
/// the extension solve; future witness support should make this check stronger.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn row_hnf_pernet_stein_try_prime(
    a: &Matrix<Integer>,
    p: u64,
) -> Option<Matrix<Integer>> {
    if a.rows() == 0 {
        return Some(a.clone());
    }

    if is_zero_matrix(a) {
        return Some(Matrix::zero(0, a.cols()));
    }

    let minor = find_full_rank_square_submatrix_with_primes(a, &[p])?;
    let r = minor.selected_rows.len();

    if r == 0 {
        return Some(Matrix::zero(0, a.cols()));
    }

    // Rank-one case: there is no Pernet--Stein rank drop to perform.
    // Use the full-row-rank pipeline on the selected row, then insert leftovers.
    if r == 1 {
        let selected = a.select_rows(&minor.selected_rows);

        let h_basis = row_hnf_modular_full_row_rank_auto_det(&selected)?;

        let leftover_indices: Vec<usize> = (0..a.rows())
            .filter(|&i| !minor.selected_rows.contains(&i))
            .collect();

        if leftover_indices.is_empty() {
            return if is_row_hnf(&h_basis) {
                Some(h_basis)
            } else {
                None
            };
        }

        let leftovers = a.select_rows(&leftover_indices);
        let stacked = Matrix::vcat(&h_basis, &leftovers);
        let h = add_rows_to_row_hnf(&stacked, h_basis.rows());

        return if is_row_hnf(&h) {
            Some(h)
        } else {
            None
        };
    }

    let (g, s, t) =
        reduced_problem_combination(a, &minor.selected_rows, &minor.selected_cols);

    if g == 0 {
        return None;
    }

    let c = build_reduced_square(
        a,
        &minor.selected_rows,
        &minor.selected_cols,
        &s,
        &t,
    );

    let h1 = if should_recurse_pernet_stein(&c, &g) {
        row_hnf_pernet_stein_try_prime(&c, p)?
    } else {
        row_hnf_modular_square_full_rank(&c, &g)
    };

    if !is_row_hnf(&h1) {
        return None;
    }

    let b_full = build_reduced_full_width(a, &minor.selected_rows, &s, &t);

    let leading_cols = &minor.selected_cols[..(r - 1)];

    // The extension routine assumes the leading/pivot columns are first.
    // So reorder:
    //
    //     b_full -> [leading | rest]
    //
    // extend there, then merge back into original ambient column order.
    let (leading, rest) = b_full.split_on_cols(leading_cols);
    let b_ordered = Matrix::hcat(&leading, &rest);

    let h2_ordered = extend_reduced_hnf_columns(&b_ordered, &h1);
    let h2 = merge_extended_columns_back(&h2_ordered, leading_cols, a.cols());

    // If the extension did not produce HNF shape, this prime gave unsuitable
    // pivot data. Retry with another prime.
    if !is_row_hnf(&h2) {
        return None;
    }

    let leftover_indices =
        indices_not_in_initial_reduced_rows(a.rows(), &minor.selected_rows);

    if leftover_indices.is_empty() {
        return Some(h2);
    }

    let leftovers = a.select_rows(&leftover_indices);
    let stacked = Matrix::vcat(&h2, &leftovers);

    let h = add_rows_to_row_hnf(&stacked, h2.rows());

    if is_row_hnf(&h) {
        Some(h)
    } else {
        None
    }
}

/// Pernet--Stein-style row-HNF driver with deterministic prime retries.
///
/// This repeatedly calls [`row_hnf_pernet_stein_try_prime`] with fixed primes.
/// It returns the first successful HNF-shaped result.
///
/// This is the deterministic analogue of FLINT's randomized retry loop.
///
/// [Pernet and Stein, *Fast computation of Hermite normal forms of random integer matrices* (2010)](https://doi.org/10.1016/j.jnt.2010.01.017); [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn row_hnf_pernet_stein(a: &Matrix<Integer>) -> Option<Matrix<Integer>> {
    for &p in PERNET_STEIN_PRIMES {
        if let Some(h) = row_hnf_pernet_stein_try_prime(a, p) {
            return Some(h);
        }
    }

    None
}

/// Unit tests for pernet stein.
#[cfg(test)]
mod tests {
    use super::*;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Verify the gcd of two maximal minors using an explicit three-column combination.
    #[test]
    fn combine_last_two_rows_by_minor_gcd_basic_3_by_3() {
        let b = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(0),
            z(0), z(1), z(3),
        ]);

        let c = Matrix::from_vec(1, 3, vec![
            z(4), z(0), z(5),
        ]);

        let d = Matrix::from_vec(1, 3, vec![
            z(2), z(7), z(1),
        ]);

        let bc = Matrix::vcat(&b, &c);
        let bd = Matrix::vcat(&b, &d);

        let det_c = det_bareiss(&bc);
        let det_d = det_bareiss(&bd);

        let (g, row) = combine_last_two_rows_by_minor_gcd(&b, &c, &d);

        let combined = Matrix::vcat(&b, &row);
        let det_combined = det_bareiss(&combined);

        assert_eq!(g, det_combined.abs());
        assert_eq!(g, det_c.gcd(&det_d));
    }

    /// Handle a vanishing candidate minor while retaining the other determinant.
    #[test]
    fn combine_last_two_rows_by_minor_gcd_handles_zero_minor() {
        let b = Matrix::from_vec(1, 2, vec![
            z(2), z(4),
        ]);

        let c = Matrix::from_vec(1, 2, vec![
            z(1), z(2),
        ]);

        let d = Matrix::from_vec(1, 2, vec![
            z(3), z(5),
        ]);

        // det([b;c]) = 0, det([b;d]) = -2.
        let (g, row) = combine_last_two_rows_by_minor_gcd(&b, &c, &d);

        let combined = Matrix::vcat(&b, &row);
        let det_combined = det_bareiss(&combined);

        assert_eq!(g, z(2));
        assert_eq!(det_combined.abs(), g);
    }

    /// Construct a smaller determinant from the Bézout combination of two rows.
    #[test]
    fn combine_last_two_rows_by_minor_gcd_can_produce_smaller_determinant() {
        let b = Matrix::from_vec(1, 2, vec![
            z(6), z(0),
        ]);

        let c = Matrix::from_vec(1, 2, vec![
            z(0), z(10),
        ]);

        let d = Matrix::from_vec(1, 2, vec![
            z(0), z(15),
        ]);

        let det_c = det_bareiss(&Matrix::vcat(&b, &c)).abs();
        let det_d = det_bareiss(&Matrix::vcat(&b, &d)).abs();

        assert_eq!(det_c, z(60));
        assert_eq!(det_d, z(90));

        let (g, row) = combine_last_two_rows_by_minor_gcd(&b, &c, &d);

        let det_combined = det_bareiss(&Matrix::vcat(&b, &row)).abs();

        assert_eq!(g, z(30));
        assert_eq!(det_combined, z(30));
    }

    /// Compare the reduced problem determinant with the predicted gcd.
    #[test]
    fn reduced_problem_combination_builds_square_with_expected_determinant() {
        let a = Matrix::from_vec(4, 5, vec![
            z(1), z(2), z(0), z(4), z(9),
            z(0), z(1), z(3), z(5), z(8),
            z(4), z(0), z(5), z(1), z(7),
            z(2), z(7), z(1), z(6), z(3),
        ]);

        let selected_rows = vec![0, 1, 2, 3];
        let pivot_cols = vec![0, 1, 2, 3];

        let (g, s, t) = reduced_problem_combination(&a, &selected_rows, &pivot_cols);
        let c = build_reduced_square(&a, &selected_rows, &pivot_cols, &s, &t);

        assert_eq!(c.rows(), 3);
        assert_eq!(c.cols(), 3);
        assert_eq!(det_bareiss(&c).abs(), g);
    }

    /// Check the reduced square coefficients against an explicit row combination.
    #[test]
    fn build_reduced_square_matches_manual_construction() {
        let a = Matrix::from_vec(3, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(6), z(7), z(8),
            z(9), z(10), z(11), z(12),
        ]);

        let selected_rows = vec![0, 1, 2];
        let pivot_cols = vec![0, 2, 3];

        let s = z(2);
        let t = z(-1);

        let c = build_reduced_square(&a, &selected_rows, &pivot_cols, &s, &t);

        let expected = Matrix::from_vec(2, 2, vec![
            // selected_rows[0], pivot_cols[0..2] = row 0, cols 0,2
            z(1), z(3),
            // 2 row 1 - row 2, cols 0,2
            z(1), z(3),
        ]);

        assert_eq!(c, expected);
    }

    /// Check the same reduction on all ambient columns.
    #[test]
    fn build_reduced_full_width_matches_manual_construction() {
        let a = Matrix::from_vec(3, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(6), z(7), z(8),
            z(9), z(10), z(11), z(12),
        ]);

        let selected_rows = vec![0, 1, 2];

        let s = z(2);
        let t = z(-1);

        let b_full = build_reduced_full_width(&a, &selected_rows, &s, &t);

        let expected = Matrix::from_vec(2, 4, vec![
            z(1), z(2), z(3), z(4),
            z(1), z(2), z(3), z(4),
        ]);

        assert_eq!(b_full, expected);
    }

    /// Confirm that selecting the pivot columns commutes with the row combination.
    #[test]
    fn reduced_square_is_selected_columns_of_reduced_full_width() {
        let a = Matrix::from_vec(4, 5, vec![
            z(1), z(2), z(0), z(4), z(9),
            z(0), z(1), z(3), z(5), z(8),
            z(4), z(0), z(5), z(1), z(7),
            z(2), z(7), z(1), z(6), z(3),
        ]);

        let selected_rows = vec![0, 1, 2, 3];
        let pivot_cols = vec![0, 1, 2, 3];

        let (_g, s, t) = reduced_problem_combination(&a, &selected_rows, &pivot_cols);

        let c = build_reduced_square(&a, &selected_rows, &pivot_cols, &s, &t);
        let b_full = build_reduced_full_width(&a, &selected_rows, &s, &t);

        let from_full = b_full.select_cols(&pivot_cols[..(pivot_cols.len() - 1)]);

        assert_eq!(c, from_full);
    }

    /// Extend unchanged leading columns with the original trailing columns.
    #[test]
    fn extend_reduced_hnf_columns_identity_case_returns_full_matrix() {
        let b_full = Matrix::from_vec(3, 5, vec![
            z(1), z(2), z(3), z(7),  z(11),
            z(0), z(1), z(4), z(5),  z(13),
            z(2), z(0), z(1), z(17), z(19),
        ]);

        let h1 = b_full.select_cols(&[0, 1, 2]);

        let out = extend_reduced_hnf_columns(&b_full, &h1);

        assert_eq!(out, b_full);
    }

    /// Propagate the hidden row transformation to trailing columns through an exact solve.
    #[test]
    fn extend_reduced_hnf_columns_applies_hidden_row_transform() {
        let leading = Matrix::from_vec(3, 3, vec![
            z(1), z(2), z(3),
            z(0), z(1), z(4),
            z(2), z(0), z(1),
        ]);

        let extra = Matrix::from_vec(3, 2, vec![
            z(7),  z(11),
            z(5),  z(13),
            z(17), z(19),
        ]);

        let b_full = Matrix::hcat(&leading, &extra);

        let u = Matrix::from_vec(3, 3, vec![
            z(1),  z(0), z(0),
            z(2),  z(1), z(0),
            z(-1), z(1), z(1),
        ]);

        let h1 = u.mul(&leading);
        let expected = u.mul(&b_full);

        let out = extend_reduced_hnf_columns(&b_full, &h1);

        assert_eq!(out, expected);
    }

    /// Exercise both the dimension cutoff and the determinant-size cutoff for recursion.
    #[test]
    fn should_recurse_pernet_stein_respects_dimension_and_bits() {
        let small = Matrix::identity(3);
        let large_dim = Matrix::identity(4);

        let small_det = z(17);
        let big_det = Integer::from(1) << 100;

        assert!(!should_recurse_pernet_stein(&small, &big_det));
        assert!(!should_recurse_pernet_stein(&large_dim, &small_det));
        assert!(should_recurse_pernet_stein(&large_dim, &big_det));
    }

    /// Recover the three-by-four reference basis using a single probe prime.
    ///
    /// Fixture: [the 3-by-4 worked example under *Hermite normal form*, Examples](https://en.wikipedia.org/wiki/Hermite_normal_form#Examples).
    #[test]
    fn row_hnf_pernet_stein_try_prime_matches_literature_example() {
        let a = Matrix::from_vec(3, 4, vec![
            z(2), z(3), z(6), z(2),
            z(5), z(6), z(1), z(6),
            z(8), z(3), z(1), z(1),
        ]);

        let h = row_hnf_pernet_stein_try_prime(&a, 101).unwrap();

        let expected = Matrix::from_vec(3, 4, vec![
            z(1), z(0), z(50), z(-11),
            z(0), z(3), z(28), z(-2),
            z(0), z(0), z(61), z(-13),
        ]);

        assert_eq!(h, expected);
        assert!(crate::hnf_verify::is_row_hnf(&h));
    }

    /// Compare the reduced-core driver with the general driver on a deficient input.
    #[test]
    fn row_hnf_pernet_stein_matches_general_simple_on_generated_rank_deficient() {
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

        let u = crate::unimodular::pseudo_random_unimodular(generators.rows(), 70, 444555);
        let a = u.mul(&generators);

        let ps = row_hnf_pernet_stein(&a).unwrap();
        let baseline = crate::general_hnf::row_hnf_general_simple(&a);

        assert_eq!(ps, baseline);
        assert_eq!(ps, h_expected);
        assert!(crate::hnf_verify::is_row_hnf(&ps));
    }

    /// Return an empty basis for the zero lattice.
    #[test]
    fn row_hnf_pernet_stein_handles_zero_matrix() {
        let a = Matrix::from_vec(3, 4, vec![
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
            z(0), z(0), z(0), z(0),
        ]);

        let h = row_hnf_pernet_stein(&a).unwrap();

        assert_eq!(h, Matrix::zero(0, 4));
    }

    /// Handle a single independent row without the recursive rank drop.
    #[test]
    fn row_hnf_pernet_stein_handles_rank_one_matrix() {
        let a = Matrix::from_vec(4, 4, vec![
            z(6),  z(9),  z(12), z(15),
            z(2),  z(3),  z(4),  z(5),
            z(-4), z(-6), z(-8), z(-10),
            z(8),  z(12), z(16), z(20),
        ]);

        let h = row_hnf_pernet_stein(&a).unwrap();

        let expected = Matrix::from_vec(1, 4, vec![
            z(2), z(3), z(4), z(5),
        ]);

        assert_eq!(h, expected);
        assert!(crate::hnf_verify::is_row_hnf(&h));
    }

    /// Compare canonical outputs on seeded rectangular generator sets.
    #[test]
    fn pernet_stein_matches_general_hnf_on_many_generated_examples() {
        for seed in 0u64..50 {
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

            let u = crate::unimodular::pseudo_random_unimodular(
                generators.rows(),
                50 + seed as usize,
                1000 + seed,
            );

            let a = u.mul(&generators);

            let ps = row_hnf_pernet_stein(&a).unwrap();
            let baseline = crate::general_hnf::row_hnf_general_simple(&a);

            assert_eq!(ps, baseline, "seed = {seed}");
            assert_eq!(ps, h_expected, "seed = {seed}");
            assert!(crate::hnf_verify::is_row_hnf(&ps), "seed = {seed}");
        }
    }

    /// Compare canonical outputs on a family of rank-one lattices.
    #[test]
    fn pernet_stein_matches_general_hnf_on_rank_one_family() {
        for seed in 0u64..25 {
            let generators = Matrix::from_vec(4, 4, vec![
                z(6),  z(9),  z(12), z(15),
                z(2),  z(3),  z(4),  z(5),
                z(-4), z(-6), z(-8), z(-10),
                z(8),  z(12), z(16), z(20),
            ]);

            let u = crate::unimodular::pseudo_random_unimodular(
                generators.rows(),
                20 + seed as usize,
                5000 + seed,
            );

            let a = u.mul(&generators);

            let ps = row_hnf_pernet_stein(&a).unwrap();
            let baseline = crate::general_hnf::row_hnf_general_simple(&a);

            assert_eq!(ps, baseline, "seed = {seed}");
            assert!(crate::hnf_verify::is_row_hnf(&ps), "seed = {seed}");
        }
    }

    /// Compare the two drivers across several matrix shapes.
    #[test]
    fn pernet_stein_matches_general_hnf_multiple_shapes() {
        let cases = vec![
            Matrix::from_vec(2, 4, vec![
                z(2), z(1), z(4), z(-1),
                z(0), z(3), z(5), z(2),
            ]),
            Matrix::from_vec(3, 6, vec![
                z(2), z(1), z(0), z(4), z(-3), z(8),
                z(0), z(3), z(2), z(5), z(1),  z(-2),
                z(0), z(0), z(5), z(7), z(-2), z(6),
            ]),
            Matrix::from_vec(4, 7, vec![
                z(2), z(1), z(0), z(0), z(3), z(-1), z(4),
                z(0), z(3), z(1), z(0), z(5), z(2),  z(-2),
                z(0), z(0), z(5), z(2), z(7), z(-3), z(1),
                z(0), z(0), z(0), z(7), z(4), z(6),  z(-5),
            ]),
        ];

        for (case_idx, h_base) in cases.iter().enumerate() {
            for seed in 0u64..40 {
                let extra_count = 3;
                let coeffs = Matrix::from_vec(extra_count, h_base.rows(), {
                    let mut data = Vec::new();

                    for i in 0..extra_count {
                        for j in 0..h_base.rows() {
                            let val = ((seed as i64 + 3 * i as i64 - 2 * j as i64) % 7) - 3;
                            data.push(z(val));
                        }
                    }

                    data
                });

                let redundant = coeffs.mul(h_base);
                let generators = Matrix::vcat(h_base, &redundant);

                let u = crate::unimodular::pseudo_random_unimodular(
                    generators.rows(),
                    60 + seed as usize,
                    7000 + seed + 100 * case_idx as u64,
                );

                let a = u.mul(&generators);

                let ps = row_hnf_pernet_stein(&a).unwrap();
                let baseline = crate::general_hnf::row_hnf_general_simple(&a);

                assert_eq!(ps, baseline, "case={case_idx}, seed={seed}");
                assert_eq!(ps, *h_base, "case={case_idx}, seed={seed}");
                assert!(crate::hnf_verify::is_row_hnf(&ps));
            }
        }
    }
}
