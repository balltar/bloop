//! Fraction-free determinants, scaled exact linear solves and integer kernel corrections.
//!
//! [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).

// src/solve.rs

use rug::{Complete, Integer};

use crate::matrix::Matrix;

/// A rational matrix represented with one common denominator.
///
/// It represents:
///
/// ```text
/// num / den
/// ```
///
/// where `den > 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RationalMatrixCommonDen {
    /// Integer numerator of the scaled solution matrix.
    pub num: Matrix<Integer>,
    /// Positive scalar denominator common to every entry.
    pub den: Integer,
}

/// Fraction-free determinant using Bareiss elimination.
///
/// This uses only integer arithmetic and exact divisions. Row swaps are used
/// if a pivot is zero.
///
/// The empty square has determinant one.
///
/// [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
pub fn det_bareiss(a: &Matrix<Integer>) -> Integer {
    assert_eq!(a.rows(), a.cols());

    eliminate_bareiss(&mut a.clone(), a.rows())
}

// Triangularize the first n columns, applying every update (including swaps)
// to the attached right-hand sides. Return the signed determinant of the core.
/// Triangularize the leading square block and all attached columns; return its signed determinant.
///
/// [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
fn eliminate_bareiss(work: &mut Matrix<Integer>, n: usize) -> Integer {
    if n == 0 {
        return Integer::from(1);
    }
    let mut sign = 1;
    let mut previous = Integer::from(1);
    for k in 0..n - 1 {
        if work[(k, k)] == 0 {
            let Some(row) = (k + 1..n).find(|&i| work[(i, k)] != 0) else {
                return Integer::from(0);
            };
            work.swap_rows(k, row);
            sign = -sign;
        }
        let pivot = work[(k, k)].clone();
        for i in k + 1..n {
            let factor = work[(i, k)].clone();
            for j in k + 1..work.cols() {
                let mut value = (&pivot * &work[(i, j)]).complete();
                value -= &factor * &work[(k, j)];
                if k > 0 {
                    value.div_exact_mut(&previous);
                }
                work[(i, j)] = value;
            }
            work[(i, k)] = Integer::from(0);
        }
        previous = pivot;
    }
    sign * work[(n - 1, n - 1)].clone()
}

/// Copy a matrix with one column replaced by a selected RHS column for the determinant oracle.
#[cfg(test)]
fn replace_col(
    a: &Matrix<Integer>,
    col: usize,
    rhs: &Matrix<Integer>,
    rhs_col: usize,
) -> Matrix<Integer> {
    assert_eq!(a.rows(), a.cols());
    assert_eq!(a.rows(), rhs.rows());
    assert!(col < a.cols());
    assert!(rhs_col < rhs.cols());

    let mut out = a.clone();

    for i in 0..a.rows() {
        out[(i, col)] = rhs[(i, rhs_col)].clone();
    }

    out
}

/// Solve B X = RHS for a nonsingular n × n integer core and n × k RHS.
/// Return N and d = |det B| satisfying B N = d RHS.
/// One fraction-free elimination serves all k columns.
///
/// [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
pub fn solve_left_common_den(
    b: &Matrix<Integer>,
    rhs: &Matrix<Integer>,
) -> RationalMatrixCommonDen {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Solve);
    let n = b.rows();
    assert_eq!(b.cols(), n);
    assert_eq!(rhs.rows(), n);
    let mut triangular = Matrix::hcat(b, rhs);
    let den = eliminate_bareiss(&mut triangular, n).abs();
    assert!(den != 0, "singular matrix in solve_left_common_den");

    // Solve the transformed system for d X. Cramer's rule guarantees
    // that each quotient is integral, even after pivot swaps.
    let mut num = Matrix::zero(n, rhs.cols());
    for i in (0..n).rev() {
        for t in 0..rhs.cols() {
            let mut value = (&den * &triangular[(i, n + t)]).complete();
            for j in i + 1..n {
                value -= &triangular[(i, j)] * &num[(j, t)];
            }
            value.div_exact_mut(&triangular[(i, i)]);
            num[(i, t)] = value;
        }
    }
    RationalMatrixCommonDen { num, den }
}

/// Compute `left * x`, where `x = num / den`, and assert the result is integral.
///
/// This is the operation needed in the full-row-rank rectangular HNF extension:
///
/// ```text
/// A = [B | C]
/// H = HNF(B)
/// X = B^{-1} C
/// C' = H X = H B^{-1} C.
/// ```
///
/// The matrix `X` is usually rational. The transformed block `C'` is integral
/// because `H = U B` for some unimodular integer matrix `U`, hence
/// `H B^{-1} C = U C`.
pub fn mul_common_den_right_assert_integer(
    left: &Matrix<Integer>,
    x: &RationalMatrixCommonDen,
) -> Matrix<Integer> {
    assert_eq!(left.cols(), x.num.rows());
    assert!(x.den > 0);

    let prod = left.mul(&x.num);
    divide_matrix_exact(&prod, &x.den)
}

/// Compute `x * right`, where `x = num / den`, and assert the result is integral.
///
/// This is the symmetric operation needed in the full-column-rank rectangular
/// HNF extension:
///
/// ```text
/// A = [B]
///     [C]
///
/// K = col_HNF(B)
/// X = C B^{-1}
/// C' = X K.
/// ```
///
/// The output is integral because `K = B V` for some unimodular integer matrix
/// `V`, hence `C B^{-1} K = C V`.
pub fn mul_common_den_left_assert_integer(
    x: &RationalMatrixCommonDen,
    right: &Matrix<Integer>,
) -> Matrix<Integer> {
    assert_eq!(x.num.cols(), right.rows());
    assert!(x.den > 0);

    let prod = x.num.mul(right);
    divide_matrix_exact(&prod, &x.den)
}

/// Divide every entry by a positive denominator, asserting that all quotients are integral.
pub fn divide_matrix_exact(a: &Matrix<Integer>, den: &Integer) -> Matrix<Integer> {
    assert!(*den > 0);

    let mut out = Matrix::zero(a.rows(), a.cols());

    for i in 0..a.rows() {
        for j in 0..a.cols() {
            let q: Integer = (&a[(i, j)] / den).complete();
            let check: Integer = (&q * den).complete();

            assert_eq!(
                check,
                a[(i, j)],
                "entry ({},{}) not divisible by denominator",
                i,
                j,
            );

            out[(i, j)] = q;
        }
    }

    out
}

/// Copy the matrix with the indicated column omitted, preserving the other columns in order.
fn delete_col(a: &Matrix<Integer>, deleted_col: usize) -> Matrix<Integer> {
    assert!(deleted_col < a.cols());

    let mut out = Matrix::zero(a.rows(), a.cols() - 1);

    for i in 0..a.rows() {
        let mut out_j = 0;

        for j in 0..a.cols() {
            if j == deleted_col {
                continue;
            }

            out[(i, out_j)] = a[(i, j)].clone();
            out_j += 1;
        }
    }

    out
}

/// Compute an integer right-kernel vector for an `(n-1) × n` full-row-rank matrix.
///
/// # Input
///
/// `b` must have shape `(n-1) × n` and rank `n-1`.
///
/// # Output
///
/// Returns an `n × 1` integer matrix `k` such that
///
/// ```text
/// b * k = 0.
/// ```
///
/// The entries are signed maximal minors:
///
/// ```text
/// k_j = (-1)^j det(b with column j deleted).
/// ```
///
/// This is the standard cofactor construction of a kernel vector for a
/// codimension-one row space. For example, for a `1 × 2` matrix `[a b]`, this
/// gives `[b, -a]^T`.
pub fn integer_right_kernel_rank_n_minus_one(b: &Matrix<Integer>) -> Matrix<Integer> {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Kernel);
    assert!(b.cols() >= 1);
    assert_eq!(b.rows() + 1, b.cols());

    let n = b.cols();
    let mut k = Matrix::zero(n, 1);

    for j in 0..n {
        let minor = delete_col(b, j);
        let mut entry = det_bareiss(&minor);

        if j % 2 == 1 {
            entry = -entry;
        }

        k[(j, 0)] = entry;
    }

    assert!(
        !k.col_is_zero(0),
        "rank n-1 kernel construction produced zero vector"
    );

    k
}

/// Solve `B X = RHS` using FLINT's kernel-correction pattern.
///
/// # Input
///
/// `b` is an `n × n` nonsingular integer matrix whose first `n-1` rows have
/// rank `n-1`.
///
/// `rhs` is an `n × t` integer matrix.
///
/// # Output
///
/// Returns `X = num / den` satisfying
///
/// ```text
/// B X = RHS.
/// ```
///
/// # Algorithm
///
/// Let `B1` be the first `n-1` rows of `B`.
/// Compute an integer kernel vector
///
/// ```text
/// k ∈ ker(B1).
/// ```
///
/// Choose a simple completion row `w = e_l` with `k_l != 0`, and form
///
/// ```text
/// Bu = [B1]
///      [ w]
/// ```
///
/// which is nonsingular because `w · k != 0`.
///
/// First solve
///
/// ```text
/// Bu X0 = RHS.
/// ```
///
/// This guarantees the first `n-1` equations are satisfied. The final row of
/// `B` may not be satisfied. Since adding any multiple of `k` to a solution
/// preserves the first `n-1` equations, correct each RHS column by
///
/// ```text
/// X_j = X0_j + alpha_j k
/// ```
///
/// where `alpha_j` is chosen so that the true final row equation of `B` holds.
///
/// This is the arithmetic core of FLINT's `add_columns` correction step, but
/// represented with a common denominator instead of an explicit rational matrix.
///
/// [FLINT 3.6.0, `hnf_pernet_stein.c`](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c).
pub fn solve_with_kernel_correction_common_den(
    b: &Matrix<Integer>,
    rhs: &Matrix<Integer>,
) -> RationalMatrixCommonDen {
    assert_eq!(b.rows(), b.cols());
    assert_eq!(b.rows(), rhs.rows());

    let n = b.rows();
    assert!(n >= 1);

    if n == 1 {
        return solve_left_common_den(b, rhs);
    }

    let prefix_rows: Vec<usize> = (0..(n - 1)).collect();
    let b1 = b.select_rows(&prefix_rows);

    let k = integer_right_kernel_rank_n_minus_one(&b1);

    let completion_col = (0..n)
        .find(|&i| k[(i, 0)] != 0)
        .expect("kernel vector should be nonzero");

    let mut bu = Matrix::zero(n, n);

    for i in 0..(n - 1) {
        for j in 0..n {
            bu[(i, j)] = b[(i, j)].clone();
        }
    }

    for j in 0..n {
        bu[(n - 1, j)] = if j == completion_col {
            Integer::from(1)
        } else {
            Integer::from(0)
        };
    }

    let x0 = solve_left_common_den(&bu, rhs);

    let mut gamma = Integer::from(0);

    for i in 0..n {
        let term: Integer = (&b[(n - 1, i)] * &k[(i, 0)]).complete();
        gamma += term;
    }

    assert!(
        gamma != 0,
        "true final row must not annihilate the kernel vector"
    );

    let gamma_abs = gamma.clone().abs();
    let gamma_sign = if gamma < 0 {
        Integer::from(-1)
    } else {
        Integer::from(1)
    };

    let new_den: Integer = (&x0.den * &gamma_abs).complete();
    let mut new_num = Matrix::zero(n, rhs.cols());

    for col in 0..rhs.cols() {
        let mut predicted_num = Integer::from(0);

        for i in 0..n {
            let term: Integer = (&b[(n - 1, i)] * &x0.num[(i, col)]).complete();
            predicted_num += term;
        }

        let target_scaled: Integer = (&rhs[(n - 1, col)] * &x0.den).complete();
        let alpha_num: Integer = target_scaled - predicted_num;
        let alpha_signed: Integer = (&alpha_num * &gamma_sign).complete();

        for i in 0..n {
            let base_part: Integer = (&x0.num[(i, col)] * &gamma_abs).complete();
            let correction_part: Integer = (&k[(i, 0)] * &alpha_signed).complete();

            new_num[(i, col)] = base_part + correction_part;
        }
    }

    RationalMatrixCommonDen {
        num: new_num,
        den: new_den,
    }
}

/// Unit tests for solve.
#[cfg(test)]
mod tests {
    use super::*;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Check the scaled matrix equation entry by entry against the original right-hand sides.
    fn assert_solves_common_den(
        b: &Matrix<Integer>,
        x: &RationalMatrixCommonDen,
        rhs: &Matrix<Integer>,
    ) {
        let lhs_num = b.mul(&x.num);

        for i in 0..rhs.rows() {
            for j in 0..rhs.cols() {
                let expected: Integer = (&rhs[(i, j)] * &x.den).complete();
                assert_eq!(lhs_num[(i, j)], expected);
            }
        }
    }

    /// Compare a shared fraction-free solve with Cramer's rule when pivoting swaps rows.
    #[test]
    fn shared_solve_matches_cramer_after_pivot_swaps() {
        // Requires a swap on the second elimination step.
        let b = Matrix::from_vec(3, 3, [2, 1, 0, 4, 2, 3, 1, 4, 5].map(z).to_vec());
        let rhs = Matrix::from_vec(3, 2, [1, -1, 2, 5, 7, 3].map(z).to_vec());
        let solution = solve_left_common_den(&b, &rhs);
        let det = det_bareiss(&b);
        assert_eq!(det, -21);
        assert_eq!(solution.den, 21);
        for t in 0..rhs.cols() {
            for j in 0..b.rows() {
                assert_eq!(solution.num[(j, t)], -det_bareiss(&replace_col(&b, j, &rhs, t)));
            }
        }
        assert_solves_common_den(&b, &solution, &rhs);
    }

    /// Preserve empty RHS dimensions and the determinant denominator.
    #[test]
    fn shared_solve_preserves_empty_shapes_and_denominator() {
        let empty = solve_left_common_den(&Matrix::zero(0, 0), &Matrix::zero(0, 3));
        assert_eq!(empty.num, Matrix::zero(0, 3));
        assert_eq!(empty.den, 1);
        let b = Matrix::from_vec(1, 1, vec![z(-7)]);
        let empty_rhs = solve_left_common_den(&b, &Matrix::zero(1, 0));
        assert_eq!(empty_rhs.num, Matrix::zero(1, 0));
        assert_eq!(empty_rhs.den, 7);
    }

    /// Compare a two-by-two Bareiss determinant with its explicit signed value.
    #[test]
    fn det_bareiss_2_by_2() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(4),
            z(3), z(5),
        ]);

        assert_eq!(det_bareiss(&a), z(-2));
    }

    /// Compare a three-by-three Bareiss determinant with its explicit signed value.
    #[test]
    fn det_bareiss_3_by_3() {
        let a = Matrix::from_vec(3, 3, vec![
            z(2), z(1), z(3),
            z(4), z(5), z(8),
            z(2), z(1), z(8),
        ]);

        assert_eq!(det_bareiss(&a), z(30));
    }

    /// Recover a nonintegral rational solution to a diagonal system.
    #[test]
    fn solve_left_common_den_diagonal_non_integral_solution() {
        let b = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(3),
        ]);

        let rhs = Matrix::from_vec(2, 2, vec![
            z(1), z(2),
            z(3), z(4),
        ]);

        let x = solve_left_common_den(&b, &rhs);

        let expected_num = Matrix::from_vec(2, 2, vec![
            z(3), z(6),
            z(6), z(8),
        ]);

        assert_eq!(x.den, z(6));
        assert_eq!(x.num, expected_num);
        assert_solves_common_den(&b, &x, &rhs);
    }

    /// Recover an integral solution when the coefficient matrix is unimodular.
    #[test]
    fn solve_left_common_den_unimodular_case() {
        let b = Matrix::from_vec(2, 2, vec![
            z(2), z(1),
            z(1), z(1),
        ]);

        let rhs = Matrix::from_vec(2, 2, vec![
            z(5), z(7),
            z(3), z(4),
        ]);

        let x = solve_left_common_den(&b, &rhs);

        assert_eq!(x.den, z(1));
        assert_solves_common_den(&b, &x, &rhs);
    }

    /// Solve several RHS columns over a single three-by-three factorization.
    #[test]
    fn solve_left_common_den_three_by_three_multi_rhs() {
        let b = Matrix::from_vec(3, 3, vec![
            z(2), z(1), z(3),
            z(4), z(5), z(8),
            z(2), z(1), z(8),
        ]);

        let rhs = Matrix::from_vec(3, 2, vec![
            z(1), z(0),
            z(0), z(1),
            z(2), z(3),
        ]);

        let x = solve_left_common_den(&b, &rhs);

        assert_eq!(x.den, z(30));
        assert_solves_common_den(&b, &x, &rhs);
    }

    /// Recover the transformed trailing columns by exact common-denominator multiplication.
    #[test]
    fn mul_common_den_right_assert_integer_for_row_hnf_rest() {
        let b = Matrix::from_vec(2, 2, vec![
            z(2), z(4),
            z(3), z(5),
        ]);

        let c = Matrix::from_vec(2, 2, vec![
            z(6), z(8),
            z(7), z(9),
        ]);

        let h = Matrix::from_vec(2, 2, vec![
            z(1), z(1),
            z(0), z(2),
        ]);

        let x = solve_left_common_den(&b, &c);
        let rest = mul_common_den_right_assert_integer(&h, &x);

        // H B^{-1} C = U C, where U = [[-1,1],[3,-2]]
        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(1),
            z(4), z(6),
        ]);

        assert_eq!(rest, expected);
    }

    /// Recover the transformed trailing rows by exact common-denominator multiplication.
    #[test]
    fn mul_common_den_left_assert_integer_for_col_hnf_rest() {
        let b = Matrix::from_vec(2, 2, vec![
            z(2), z(3),
            z(4), z(5),
        ]);

        let c = Matrix::from_vec(2, 2, vec![
            z(6), z(7),
            z(8), z(9),
        ]);

        let k = Matrix::from_vec(2, 2, vec![
            z(1), z(0),
            z(1), z(2),
        ]);

        // Need X = C B^{-1}. Reuse left solve by transposing:
        //
        // X B = C
        // B^T X^T = C^T.
        let x_t = solve_left_common_den(&b.transpose(), &c.transpose());

        let x = RationalMatrixCommonDen {
            num: x_t.num.transpose(),
            den: x_t.den,
        };

        let rest = mul_common_den_left_assert_integer(&x, &k);

        // C B^{-1} K.
        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(4),
            z(1), z(6),
        ]);

        assert_eq!(rest, expected);
    }

    /// Reject a numerator entry that is not divisible by the asserted common denominator.
    #[test]
    #[should_panic]
    fn divide_matrix_exact_panics_on_non_integral_entry() {
        let a = Matrix::from_vec(1, 2, vec![z(4), z(5)]);
        let _ = divide_matrix_exact(&a, &z(2));
    }

    /// Verify that a cofactor vector annihilates a matrix of corank one.
    #[test]
    fn integer_right_kernel_rank_n_minus_one_basic() {
        let b = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(0), z(1), z(4),
        ]);

        let k = integer_right_kernel_rank_n_minus_one(&b);
        let prod = b.mul(&k);

        assert_eq!(prod, Matrix::zero(2, 1));
        assert!(!k.col_is_zero(0));
    }

    /// Check the signs of the kernel generator in the one-by-two case.
    #[test]
    fn integer_right_kernel_rank_n_minus_one_one_by_two() {
        let b = Matrix::from_vec(1, 2, vec![
            z(6), z(10),
        ]);

        let k = integer_right_kernel_rank_n_minus_one(&b);
        let prod = b.mul(&k);

        assert_eq!(k, Matrix::from_vec(2, 1, vec![z(10), z(-6)]));
        assert_eq!(prod, Matrix::zero(1, 1));
    }

    /// Compare the kernel-corrected system with a direct exact solve.
    #[test]
    fn solve_with_kernel_correction_matches_direct_square_solve() {
        let b = Matrix::from_vec(3, 3, vec![
            z(1), z(2), z(3),
            z(0), z(1), z(4),
            z(2), z(0), z(1),
        ]);

        let rhs = Matrix::from_vec(3, 2, vec![
            z(7),  z(11),
            z(5),  z(13),
            z(17), z(19),
        ]);

        let x = solve_with_kernel_correction_common_den(&b, &rhs);

        let lhs_num = b.mul(&x.num);

        for i in 0..rhs.rows() {
            for j in 0..rhs.cols() {
                let expected: Integer = (&rhs[(i, j)] * &x.den).complete();
                assert_eq!(lhs_num[(i, j)], expected);
            }
        }

        let direct = solve_left_common_den(&b, &rhs);

        // They may use different common denominators, so compare cross-multiplied.
        for i in 0..x.num.rows() {
            for j in 0..x.num.cols() {
                let left: Integer = (&x.num[(i, j)] * &direct.den).complete();
                let right: Integer = (&direct.num[(i, j)] * &x.den).complete();
                assert_eq!(left, right);
            }
        }
    }

    /// Reconstruct one right-hand side by kernel correction.
    #[test]
    fn solve_with_kernel_correction_handles_single_rhs() {
        let b = Matrix::from_vec(2, 2, vec![
            z(1), z(2),
            z(3), z(5),
        ]);

        let rhs = Matrix::from_vec(2, 1, vec![
            z(7),
            z(13),
        ]);

        let x = solve_with_kernel_correction_common_den(&b, &rhs);
        let lhs_num = b.mul(&x.num);

        for i in 0..rhs.rows() {
            let expected: Integer = (&rhs[(i, 0)] * &x.den).complete();
            assert_eq!(lhs_num[(i, 0)], expected);
        }
    }
}// Reusable fraction-free LU. The lower triangle retains the multipliers used
// at each elimination step. Later swaps permute those stored multipliers too.
pub(crate) struct FractionFreeLu {
    lu: Matrix<Integer>,
    order: Vec<usize>,
    pub(crate) determinant_abs: Integer,
}

impl FractionFreeLu {
    /// Factor a square integer matrix once, retaining swaps and multipliers for repeated solves; return None if singular.
    ///
    /// [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
    pub(crate) fn factor(a: &Matrix<Integer>) -> Option<Self> {
        let n = a.rows();
        assert_eq!(n, a.cols());
        let mut lu = a.clone();
        let mut order: Vec<_> = (0..n).collect();
        let mut previous = Integer::from(1);
        for k in 0..n.saturating_sub(1) {
            if lu[(k, k)] == 0 {
                let i = (k + 1..n).find(|&i| lu[(i, k)] != 0)?;
                lu.swap_rows(i, k);
                order.swap(i, k);
            }
            let (top, bottom) = lu.data_mut().split_at_mut((k + 1) * n);
            let pivot_row = &top[k * n..];
            for row in bottom.chunks_exact_mut(n) {
                let (left, tail) = row.split_at_mut(k + 1);
                for (x, y) in tail.iter_mut().zip(&pivot_row[k + 1..]) {
                    *x *= &pivot_row[k];
                    *x -= &left[k] * y;
                    if k != 0 {
                        x.div_exact_mut(&previous);
                    }
                }
            }
            previous.clone_from(&pivot_row[k]);
        }
        let determinant_abs = if n == 0 {
            Integer::from(1)
        } else {
            lu[(n - 1, n - 1)].clone().abs()
        };
        if determinant_abs == 0 {
            return None;
        }
        Some(Self {
            lu,
            order,
            determinant_abs,
        })
    }

    /// Compute |det A| A^-1 B, replaying elimination on just the new columns.
    ///
    /// [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
    pub(crate) fn solve_scaled(&self, rhs: &Matrix<Integer>) -> Matrix<Integer> {
        let n = self.lu.rows();
        assert_eq!(n, rhs.rows());
        let mut x = rhs.select_rows(&self.order);
        let width = rhs.cols();
        if width == 0 {
            return x;
        }
        for k in 0..n.saturating_sub(1) {
            let (top, bottom) = x.data_mut().split_at_mut((k + 1) * width);
            let pivot_rhs = &top[k * width..];
            for (i, row) in bottom.chunks_exact_mut(width).enumerate() {
                for (v, t) in row.iter_mut().zip(pivot_rhs) {
                    *v *= &self.lu[(k, k)];
                    *v -= &self.lu[(k + 1 + i, k)] * t;
                    if k != 0 {
                        v.div_exact_mut(&self.lu[(k - 1, k - 1)]);
                    }
                }
            }
        }
        for i in (0..n).rev() {
            let (top, bottom) = x.data_mut().split_at_mut((i + 1) * width);
            let row = &mut top[i * width..];
            for v in row.iter_mut() {
                *v *= &self.determinant_abs;
            }
            for (j, known) in bottom.chunks_exact(width).enumerate() {
                for (v, t) in row.iter_mut().zip(known) {
                    *v -= &self.lu[(i, i + 1 + j)] * t;
                }
            }
            for v in row {
                v.div_exact_mut(&self.lu[(i, i)]);
            }
        }
        x
    }
}

/// Tests for replaying fraction-free factors after row permutations.
#[cfg(test)]
mod reusable_factor_tests {
    use super::*;
    /// Replay late row swaps on previously stored multipliers and fresh RHS columns.
    #[test]
    fn late_swaps_permute_old_multipliers_and_new_rhs() {
        let a = Matrix::from_vec(
            3,
            3,
            vec![2, 4, 1, 3, 6, 5, 1, 1, 1]
                .into_iter()
                .map(Integer::from)
                .collect(),
        );
        let factors = FractionFreeLu::factor(&a).unwrap();
        for width in [0, 1, 4] {
            let b = Matrix::from_vec(
                3,
                width,
                (0..3 * width).map(|i| Integer::from(i) - 7).collect(),
            );
            let expected = solve_left_common_den(&a, &b);
            assert_eq!(factors.determinant_abs, expected.den);
            assert_eq!(factors.solve_scaled(&b), expected.num);
        }
    }
}

