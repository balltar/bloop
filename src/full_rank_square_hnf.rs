//! Shrinking-modulus Hermite reduction of a nonsingular square integer matrix.
//!
//! [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c).

// src/hnf.rs

use rug::{Complete, Integer};

use crate::integer_ops::bezout_2x2;
use crate::matrix::Matrix;

/// Reduce `x` modulo `modulus` into the canonical interval `[0, modulus)`.
fn mod_floor(x: &Integer, modulus: &Integer) -> Integer {
    debug_assert!(*modulus > 0);
    x.clone().modulo(modulus)
}

/// Represent residues in (floor(R/2) - R, floor(R/2)], including the
/// positive midpoint for even R. Both endpoints are fixed during a pivot.
struct CenteredInterval {
    lower: Integer,
    upper: Integer,
}

impl CenteredInterval {
    /// Precompute the two endpoints of the centered residue interval for one positive pivot modulus.
    fn new(modulus: &Integer) -> Self {
        let upper: Integer = (modulus >> 1u32).complete();
        let lower = (&upper - modulus).complete();
        Self { lower, upper }
    }

    /// Replace an entry outside this interval by its centered representative for the same modulus.
    fn reduce(&self, value: &mut Integer, modulus: &Integer) {
        if *value > self.lower && *value <= self.upper {
            return;
        }
        value.modulo_mut(modulus);
        if *value > self.upper {
            *value -= modulus;
        }
    }
}

/// Scale a row suffix interval and reduce each changed entry modulo the positive modulus.
fn scale_row_mod_floor_range(
    work: &mut Matrix<Integer>,
    row: usize,
    scalar: &Integer,
    start_col: usize,
    end_col: usize,
    modulus: &Integer,
) {
    for j in start_col..end_col {
        let val: Integer = (scalar * &work[(row, j)]).into();
        work[(row, j)] = mod_floor(&val, modulus);
    }
}

/// Scale a column interval and reduce each changed entry modulo the positive modulus.
fn scale_col_mod_floor_range(
    work: &mut Matrix<Integer>,
    col: usize,
    scalar: &Integer,
    start_row: usize,
    end_row: usize,
    modulus: &Integer,
) {
    for i in start_row..end_row {
        let val: Integer = (scalar * &work[(i, col)]).into();
        work[(i, col)] = mod_floor(&val, modulus);
    }
}

/// Floor quotient `floor(num / den)` for `den > 0`.
///
/// Rug's `/` on `Integer` references gives truncating division after completion,
/// so we correct by one when the remainder is negative.
fn floor_div_pos(num: &Integer, den: &Integer) -> Integer {
    debug_assert!(*den > 0);

    let mut q: Integer = (num / den).complete();
    let qd: Integer = (&q * den).complete();
    let r: Integer = (num - &qd).complete();

    if r < 0 {
        q -= 1;
    }

    q
}

/// Square full-rank modular row-HNF with caller-supplied determinant multiple.
///
/// # Input
///
/// `a` must be square and nonsingular over `Z`.
/// `det_multiple` must be a positive multiple of `abs(det(a))`.
///
/// This function does not verify nonsingularity or the determinant-multiple
/// condition. Supplying a bad modulus can produce garbage.
///
/// # Mathematical invariant
///
/// Let `L_k` be the active tail lattice after the first `k` pivots have been
/// fixed. The changing value `R` is a multiple of `[Z^(n-k) : L_k]`.
/// Therefore
///
/// ```text
/// R * Z^(n-k) <= L_k.
/// ```
///
/// Hence replacing active row tails by congruent representatives modulo `R`
/// does not change the active tail lattice. This is the actual modular
/// justification. It is not ordinary exact row reduction with cosmetic
/// coefficient trimming.
///
/// Over a PID/PIR this recursive tail-lattice structure stays inside free
/// modules. Over a general Dedekind or hereditary setting, the analogous
/// conductor/annihilator-ideal modular reduction still makes sense, but the
/// recursive tail may be projective/non-free, so one must carry ideals or
/// pseudo-bases rather than plain matrices.
///
/// [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c); [FLINT 3.6.0, divisible-pivot shear in the minors kernel](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_minors.c).
pub fn row_hnf_modular_square_full_rank(
    a: &Matrix<Integer>,
    det_multiple: &Integer,
) -> Matrix<Integer> {
    #[cfg(feature = "bench-profile")]
    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Square);
    assert_eq!(a.rows(), a.cols());
    assert!(*det_multiple > 0);

    let n = a.rows();
    let mut work = a.clone();
    let mut r_mod = det_multiple.clone();

    for k in 0..n {
        let interval = CenteredInterval::new(&r_mod);
        if work[(k, k)] == 0 {
            work[(k, k)] = r_mod.clone();
        }

        // Clear entries below the diagonal in column k, modulo the current R.
        for i in (k + 1)..n {
            if work[(i, k)] == 0 {
                continue;
            }

            // If the pivot divides the target, a single shear clears it.
            // The pivot row is unchanged; only the target needs centering.
            if work[(i, k)].is_divisible(&work[(k, k)]) {
                let q = (&work[(i, k)] / &work[(k, k)]).complete();
                let (above, below) = work.data_mut().split_at_mut(i * n);
                let top = &above[k * n + k..(k + 1) * n];
                let bottom = &mut below[k..n];
                {
                    #[cfg(feature = "bench-profile")]
                    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::RowPair);
                    for (target, pivot) in bottom.iter_mut().zip(top) {
                        *target -= &q * pivot;
                    }
                }
                {
                    #[cfg(feature = "bench-profile")]
                    let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Center);
                    for target in bottom {
                        interval.reduce(target, &r_mod);
                    }
                }
                continue;
            }

            let (_g, s, t, u, v) = {
                #[cfg(feature = "bench-profile")]
                let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Bezout);
                bezout_2x2(&work[(k, k)], &work[(i, k)])
            };
            {
                #[cfg(feature = "bench-profile")]
                let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::RowPair);
                work.apply_row_2x2_range(k, i, &s, &t, &u, &v, k, n);
            }
            {
                #[cfg(feature = "bench-profile")]
                let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Center);
                for row in [k, i] {
                    for entry in work.row_range_mut(row, k, n) {
                        interval.reduce(entry, &r_mod);
                    }
                }
            }
        }

        // Normalize the pivot modulo R.
        //
        // If d = gcd(work[k,k], R) and s*work[k,k] + t*R = d,
        // then multiplying row k by s gives pivot d modulo R.
        let pivot = work[(k, k)].clone();
        let (d, s, _t, _u, _v) = bezout_2x2(&pivot, &r_mod);

        scale_row_mod_floor_range(&mut work, k, &s, k, n, &r_mod);

        if work[(k, k)] == 0 {
            work[(k, k)] = r_mod.clone();
        }

        // Exact HNF reduction above the pivot.
        //
        // This is not modulo R. It canonicalizes entries above the pivot into
        // [0, pivot).
        let pivot = work[(k, k)].clone();
        assert!(pivot > 0);

        for i in (0..k).rev() {
            let q = floor_div_pos(&work[(i, k)], &pivot);

            if q != 0 {
                let mut neg_q = q;
                neg_q = -neg_q;
                work.add_row_multiple_range(i, k, &neg_q, k, n);
            }
        }

        r_mod = (&r_mod / &d).complete();
    }

    work
}

/// Square full-rank modular column-HNF with caller-supplied determinant multiple.
///
/// This is the column-symmetric version of
/// [`row_hnf_modular_square_full_rank`]. It uses column operations directly
/// rather than computing row-HNF of a transpose.
///
/// The convention is the transpose convention: diagonal pivots are positive,
/// entries to the right of each pivot are zero, and entries left of the pivot
/// in the pivot row are reduced modulo the pivot.
///
/// [FLINT 3.6.0, determinant-modular HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_modular.c); [FLINT 3.6.0, divisible-pivot shear in the minors kernel](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_minors.c).
pub fn col_hnf_modular_square_full_rank(
    a: &Matrix<Integer>,
    det_multiple: &Integer,
) -> Matrix<Integer> {
    assert_eq!(a.rows(), a.cols());
    assert!(*det_multiple > 0);

    let n = a.rows();
    let mut work = a.clone();
    let mut r_mod = det_multiple.clone();

    for k in 0..n {
        let interval = CenteredInterval::new(&r_mod);
        if work[(k, k)] == 0 {
            work[(k, k)] = r_mod.clone();
        }

        // Clear entries right of the diagonal in row k, modulo the current R.
        for j in (k + 1)..n {
            if work[(k, j)] == 0 {
                continue;
            }

            let a0 = work[(k, k)].clone();
            let b0 = work[(k, j)].clone();
            let (_g, s, t, u, v) = bezout_2x2(&a0, &b0);

            // Right multiplication by [[s,u],[t,v]] sends row entries
            // (a0,b0) to (g,0).
            work.apply_col_2x2_range(k, j, &s, &u, &t, &v, k, n);

            for col in [k, j] {
                for row in k..n {
                    interval.reduce(&mut work[(row, col)], &r_mod);
                }
            }
        }

        // Normalize the pivot modulo R.
        let pivot = work[(k, k)].clone();
        let (d, s, _t, _u, _v) = bezout_2x2(&pivot, &r_mod);

        scale_col_mod_floor_range(&mut work, k, &s, k, n, &r_mod);

        if work[(k, k)] == 0 {
            work[(k, k)] = r_mod.clone();
        }

        // Exact column-HNF reduction left of the pivot.
        let pivot = work[(k, k)].clone();
        assert!(pivot > 0);

        for j in (0..k).rev() {
            let q = floor_div_pos(&work[(k, j)], &pivot);

            if q != 0 {
                let mut neg_q = q;
                neg_q = -neg_q;
                work.add_col_multiple_range(j, k, &neg_q, k, n);
            }
        }

        r_mod = (&r_mod / &d).complete();
    }

    work
}



/// Unit tests for full rank square hnf.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::unimodular::pseudo_random_unimodular;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Check positive pivots, upper triangularity and canonical residues in a square row-form fixture.
    fn is_row_hnf_square(h: &Matrix<Integer>) -> bool {
        if h.rows() != h.cols() {
            return false;
        }
    
        let n = h.rows();
    
        for i in 0..n {
            if h[(i, i)] <= 0 {
                return false;
            }
    
            for r in (i + 1)..n {
                if h[(r, i)] != 0 {
                    return false;
                }
            }
    
            for r in 0..i {
                if h[(r, i)] < 0 || h[(r, i)] >= h[(i, i)] {
                    return false;
                }
            }
        }
    
        true
    }
    
    /// Check the corresponding lower-triangular pivot and residue conditions in a column-form fixture.
    fn is_col_hnf_square(h: &Matrix<Integer>) -> bool {
        if h.rows() != h.cols() {
            return false;
        }
    
        let n = h.rows();
    
        for i in 0..n {
            if h[(i, i)] <= 0 {
                return false;
            }
    
            for c in (i + 1)..n {
                if h[(i, c)] != 0 {
                    return false;
                }
            }
    
            for c in 0..i {
                if h[(i, c)] < 0 || h[(i, c)] >= h[(i, i)] {
                    return false;
                }
            }
        }
    
        true
    }
    
    /// Compute the determinant of a two-by-two test matrix directly.
    fn det_2(a: &Matrix<Integer>) -> Integer {
        assert_eq!(a.rows(), 2);
        assert_eq!(a.cols(), 2);
    
        (&a[(0, 0)] * &a[(1, 1)]).complete() - (&a[(0, 1)] * &a[(1, 0)]).complete()
    }
    
    /// Compute the determinant of a three-by-three test matrix by expansion.
    fn det_3(a: &Matrix<Integer>) -> Integer {
        assert_eq!(a.rows(), 3);
        assert_eq!(a.cols(), 3);
    
        let t1: Integer = &a[(0, 0)] * (&a[(1, 1)] * &a[(2, 2)]).complete();
        let t2: Integer = &a[(0, 1)] * (&a[(1, 2)] * &a[(2, 0)]).complete();
        let t3: Integer = &a[(0, 2)] * (&a[(1, 0)] * &a[(2, 1)]).complete();
    
        let t4: Integer = &a[(0, 2)] * (&a[(1, 1)] * &a[(2, 0)]).complete();
        let t5: Integer = &a[(0, 0)] * (&a[(1, 2)] * &a[(2, 1)]).complete();
        let t6: Integer = &a[(0, 1)] * (&a[(1, 0)] * &a[(2, 2)]).complete();
    
        t1 + t2 + t3 - t4 - t5 - t6
    }

    /// Compare centered residues at both endpoints for even and odd moduli.
    #[test]
    fn centered_interval_preserves_midpoint_convention() {
        for r in 1..=11 {
            let modulus = Integer::from(r);
            let interval = CenteredInterval::new(&modulus);
            for x in -40i32..=40 {
                let residue = x.rem_euclid(r);
                let expected = if residue > r / 2 { residue - r } else { residue };
                let mut value = Integer::from(x);
                interval.reduce(&mut value, &modulus);
                assert_eq!(value, expected);
            }
        }
    }

    /// Compare the two-by-two modular row form with the expected basis.
    #[test]
    fn row_hnf_modular_square_2_by_2() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(4),
            z(3), z(5),
        ]);

        let h = row_hnf_modular_square_full_rank(&a, &z(2));

        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(1),
            z(0), z(2),
        ]);

        assert_eq!(h, expected);
    }

    /// Compare the three-by-three modular row form with the expected basis.
    #[test]
    fn row_hnf_modular_square_3_by_3() {
        // This is obtained from the HNF below by unimodular row operations.
        let a = Matrix::from_vec(3, 3, vec![
            z(2), z(1), z(3),
            z(4), z(5), z(8),
            z(2), z(1), z(8),
        ]);

        let h = row_hnf_modular_square_full_rank(&a, &z(30));

        let expected = Matrix::from_vec(3, 3, vec![
            z(2), z(1), z(3),
            z(0), z(3), z(2),
            z(0), z(0), z(5),
        ]);

        assert_eq!(h, expected);
    }

    /// Compare the two-by-two modular column form with the expected basis.
    #[test]
    fn col_hnf_modular_square_2_by_2() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(3),
            z(4), z(5),
        ]);

        let h = col_hnf_modular_square_full_rank(&a, &z(2));

        let expected = Matrix::from_vec(2, 2, vec![
            z(1), z(0),
            z(1), z(2),
        ]);

        assert_eq!(h, expected);
    }

    /// Compare the three-by-three modular column form with the expected basis.
    #[test]
    fn col_hnf_modular_square_3_by_3() {
        // Transpose-symmetric analogue of the row test, but computed by
        // direct column operations.
        let a = Matrix::from_vec(3, 3, vec![
            z(2), z(4), z(2),
            z(1), z(5), z(1),
            z(3), z(8), z(8),
        ]);

        let h = col_hnf_modular_square_full_rank(&a, &z(30));

        let expected = Matrix::from_vec(3, 3, vec![
            z(2), z(0), z(0),
            z(1), z(3), z(0),
            z(3), z(2), z(5),
        ]);

        assert_eq!(h, expected);
    }

    /// Verify canonical row residues and preservation of the two-dimensional lattice index.
    #[test]
    fn row_hnf_modular_outputs_row_hnf_shape_and_det_2_by_2() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(4),
            z(3), z(5),
        ]);

        let h = row_hnf_modular_square_full_rank(&a, &z(2));

        assert!(is_row_hnf_square(&h));
        assert_eq!(det_2(&h), det_2(&a).abs());
    }

    /// Verify canonical row residues and preservation of the three-dimensional lattice index.
    #[test]
    fn row_hnf_modular_outputs_row_hnf_shape_and_det_3_by_3() {
        let a = Matrix::from_vec(3, 3, vec![
            z(2), z(1), z(3),
            z(4), z(5), z(8),
            z(2), z(1), z(8),
        ]);

        let h = row_hnf_modular_square_full_rank(&a, &z(30));

        assert!(is_row_hnf_square(&h));
        assert_eq!(det_3(&h), det_3(&a).abs());
    }

    /// Verify canonical column residues and preservation of the two-dimensional lattice index.
    #[test]
    fn col_hnf_modular_outputs_col_hnf_shape_and_det_2_by_2() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(3),
            z(4), z(5),
        ]);

        let h = col_hnf_modular_square_full_rank(&a, &z(2));

        assert!(is_col_hnf_square(&h));
        assert_eq!(det_2(&h), det_2(&a).abs());
    }

    /// Verify canonical column residues and preservation of the three-dimensional lattice index.
    #[test]
    fn col_hnf_modular_outputs_col_hnf_shape_and_det_3_by_3() {
        let a = Matrix::from_vec(3, 3, vec![
            z(2), z(4), z(2),
            z(1), z(5), z(1),
            z(3), z(8), z(8),
        ]);

        let h = col_hnf_modular_square_full_rank(&a, &z(30));

        assert!(is_col_hnf_square(&h));
        assert_eq!(det_3(&h), det_3(&a).abs());
    }

    /// Recover a known three-dimensional row basis from an equivalent input.
    #[test]
    fn row_hnf_modular_roundtrip_from_known_hnf_3_by_3() {
        let h_expected = Matrix::from_vec(3, 3, vec![
            z(2), z(1), z(3),
            z(0), z(3), z(2),
            z(0), z(0), z(5),
        ]);

        // Unimodular row operation:
        // A = U * H where det(U)=1.
        let u = Matrix::from_vec(3, 3, vec![
            z(1), z(0), z(0),
            z(2), z(1), z(0),
            z(-1), z(1), z(1),
        ]);

        let a = u.mul(&h_expected);

        let h = row_hnf_modular_square_full_rank(&a, &z(30));

        assert_eq!(h, h_expected);
        assert!(is_row_hnf_square(&h));
    }

    /// Recover a known three-dimensional column basis from an equivalent input.
    #[test]
    fn col_hnf_modular_roundtrip_from_known_hnf_3_by_3() {
        let h_expected = Matrix::from_vec(3, 3, vec![
            z(2), z(0), z(0),
            z(1), z(3), z(0),
            z(3), z(2), z(5),
        ]);

        // Unimodular column operation:
        // A = H * V where det(V)=1.
        let v = Matrix::from_vec(3, 3, vec![
            z(1), z(2), z(-1),
            z(0), z(1), z(1),
            z(0), z(0), z(1),
        ]);

        let a = h_expected.mul(&v);

        let h = col_hnf_modular_square_full_rank(&a, &z(30));

        assert_eq!(h, h_expected);
        assert!(is_col_hnf_square(&h));
    }

    /// Undo seeded unimodular row changes by canonical reduction.
    #[test]
    fn row_hnf_modular_square_roundtrip_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(4, 4, vec![
            z(2), z(1), z(0), z(3),
            z(0), z(3), z(2), z(1),
            z(0), z(0), z(5), z(4),
            z(0), z(0), z(0), z(7),
        ]);

        let u = pseudo_random_unimodular(4, 40, 123456);
        let a = u.mul(&h_expected);

        let h = row_hnf_modular_square_full_rank(&a, &z(210));

        assert_eq!(h, h_expected);
    }

    /// Undo seeded unimodular column changes by canonical reduction.
    #[test]
    fn col_hnf_modular_square_roundtrip_with_generated_unimodular() {
        let h_expected = Matrix::from_vec(4, 4, vec![
            z(2), z(0), z(0), z(0),
            z(1), z(3), z(0), z(0),
            z(0), z(2), z(5), z(0),
            z(3), z(1), z(4), z(7),
        ]);

        let v = pseudo_random_unimodular(4, 40, 78910);
        let a = h_expected.mul(&v);

        let h = col_hnf_modular_square_full_rank(&a, &z(210));

        assert_eq!(h, h_expected);
    }
}
