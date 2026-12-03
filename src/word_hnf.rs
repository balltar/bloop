//! Checked Euclidean elimination for tiny matrices and checked row insertion
//! for small entries. Promotion preserves the exact generated lattice.
use crate::matrix::Matrix;
use rug::Integer;

/// Try checked Euclidean elimination on a nonempty small matrix; overflow requests a wider kernel.
///
/// [FLINT 3.6.0, classical Euclidean HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_classical.c).
pub(crate) fn try_hnf(a: &Matrix<Integer>) -> Option<Matrix<Integer>> {
    let n = a.cols();
    let m = a.rows();
    let mut rows: Vec<Vec<i64>> = a
        .data()
        .chunks(n)
        .map(|r| r.iter().map(Integer::to_i64).collect::<Option<_>>())
        .collect::<Option<_>>()?;
    let mut k = 0;
    for j in 0..n {
        while let Some(i) = (k..m)
            .filter(|&i| rows[i][j] != 0)
            .min_by_key(|&i| rows[i][j].unsigned_abs())
        {
            rows.swap(i, k);
            let (top, bottom) = rows.split_at_mut(k + 1);
            let (above, pivot) = top.split_at_mut(k);
            let pivot = &mut pivot[0][j..];
            if pivot[0] < 0 {
                for v in pivot.iter_mut() {
                    *v = v.checked_neg()?;
                }
            }
            let mut done = true;
            for row in bottom.iter_mut() {
                if row[j] == 0 {
                    continue;
                }
                reduce(&mut row[j..], pivot)?;
                done &= row[j] == 0;
            }
            if done {
                for row in above {
                    reduce(&mut row[j..], pivot)?;
                }
                k += 1;
                break;
            }
        }
        if k == m {
            break;
        }
    }
    Some(Matrix::from_vec(
        k,
        n,
        rows.into_iter()
            .take(k)
            .flatten()
            .map(Integer::from)
            .collect(),
    ))
}

/// Clear or reduce the leading target by a Euclidean row shear, returning None on overflow.
fn reduce(target: &mut [i64], pivot: &[i64]) -> Option<()> {
    let q = target[0].div_euclid(pivot[0]);
    if q != 0 {
        for (x, &y) in target.iter_mut().zip(pivot) {
            *x = i64::try_from(i128::from(*x) - i128::from(q) * i128::from(y)).ok()?;
        }
    }
    Some(())
}

// Use one insertion algorithm at either precision. A failed checked update
// discards only this private attempt; the arbitrary-precision input is intact.
trait Cell: Copy + Ord + Into<i128> + TryFrom<i128> {
    /// Return the signed quotient if the positive pivot divides the entry, or None otherwise.
    fn exact_quotient(x: Self, pivot: Self) -> Option<i128>;
    /// Divide by the positive pivot and return the floor quotient and least nonnegative remainder.
    fn quotient_remainder(x: Self, pivot: Self) -> (i128, Self);
    /// Evaluate `x - q*y` for word-sized row entries and return None on checked overflow.
    fn subtract(x: Self, q: i128, y: Self) -> Option<Self>;
    /// Evaluate a two-term Bézout combination and return None if the checked arithmetic overflows.
    fn combine(s: i128, x: Self, t: i128, y: Self) -> Option<Self>;
}

impl Cell for i64 {
    /// Return the signed quotient if the positive pivot divides the entry, or None otherwise.
    fn exact_quotient(x: Self, pivot: Self) -> Option<i128> {
        if pivot == 1 {
            return Some(x.into());
        }
        if x % pivot == 0 {
            Some((x / pivot).into())
        } else {
            None
        }
    }
    /// Divide by the positive pivot and return the floor quotient and least nonnegative remainder.
    fn quotient_remainder(x: Self, pivot: Self) -> (i128, Self) {
        if pivot == 1 {
            return (x.into(), 0);
        }
        (x.div_euclid(pivot).into(), x.rem_euclid(pivot))
    }

    /// Evaluate `x - q*y` for word-sized row entries and return None on checked overflow.
    fn subtract(x: Self, q: i128, y: Self) -> Option<Self> {
        i64::try_from(i128::from(x) - q * i128::from(y)).ok()
    }
    /// Evaluate a two-term Bézout combination and return None if the checked arithmetic overflows.
    fn combine(s: i128, x: Self, t: i128, y: Self) -> Option<Self> {
        i64::try_from((s * i128::from(x)).checked_add(t * i128::from(y))?).ok()
    }
}
impl Cell for i128 {
    /// Return the signed quotient if the positive pivot divides the entry, or None otherwise.
    fn exact_quotient(x: Self, pivot: Self) -> Option<i128> {
        if pivot == 1 {
            return Some(x.into());
        }
        if x % pivot == 0 {
            Some((x / pivot).into())
        } else {
            None
        }
    }
    /// Divide by the positive pivot and return the floor quotient and least nonnegative remainder.
    fn quotient_remainder(x: Self, pivot: Self) -> (i128, Self) {
        if pivot == 1 {
            return (x.into(), 0);
        }
        (x.div_euclid(pivot).into(), x.rem_euclid(pivot))
    }

    /// Evaluate `x - q*y` for word-sized row entries and return None on checked overflow.
    fn subtract(x: Self, q: i128, y: Self) -> Option<Self> {
        x.checked_sub(q.checked_mul(y)?)
    }
    /// Evaluate a two-term Bézout combination and return None if the checked arithmetic overflows.
    fn combine(s: i128, x: Self, t: i128, y: Self) -> Option<Self> {
        s.checked_mul(x)?.checked_add(t.checked_mul(y)?)
    }
}

/// Insert using 64-bit rows, retry at 128 bits, and resume from a completed prefix if available.
pub(crate) fn try_insert(a: &Matrix<Integer>) -> Option<Matrix<Integer>> {
    if let Some(h) = insert::<i64>(a, |_, _| {}) {
        return Some(h);
    }
    let mut checkpoint = (0, Vec::new());
    let wide = insert::<i128>(a, |first, basis| {
        if first != 0 && (first % 4 == 0 || a.rows() - first <= 4) {
            checkpoint.0 = first;
            checkpoint.1.resize_with(basis.len(), Vec::new);
            checkpoint.1.clone_from_slice(basis);
        }
    });
    if wide.is_some() {
        return wide;
    }
    let (first, basis) = checkpoint;
    if first == 0 {
        return None;
    }
    // Only completely inserted generators appear in this canonical prefix.
    // A failed word update touches a private buffer after the snapshot.
    let n = a.cols();
    let rank = basis.len();
    let entries = basis
        .into_iter()
        .flatten()
        .map(Integer::from)
        .chain(a.data()[first * n..].iter().cloned())
        .collect();
    let work = Matrix::from_vec(rank + a.rows() - first, n, entries);
    Some(crate::rank_deficient::add_rows_to_row_hnf(&work, rank))
}

/// Insert rows at the selected word width and expose only completed bases to the checkpoint callback.
fn insert<T: Cell>(
    a: &Matrix<Integer>,
    mut checkpoint: impl FnMut(usize, &[Vec<T>]),
) -> Option<Matrix<Integer>> {
    let n = a.cols();
    let mut basis: Vec<Vec<T>> = Vec::with_capacity(a.rows().min(n));
    let mut pivots: Vec<usize> = Vec::with_capacity(a.rows().min(n));
    let mut row = Vec::with_capacity(n);
    for (i, source) in a.data().chunks_exact(n).enumerate() {
        checkpoint(i, &basis);
        row.clear();
        for x in source {
            row.push(T::try_from(x.to_i128()?).ok()?);
        }
        let mut start = 0;
        let mut dirty = basis.len();
        let mut slot = 0;
        while slot < basis.len() {
            let p = pivots[slot];
            if row[start..p].iter().any(|&v| v.into() != 0) {
                break;
            }
            let upper = &mut basis[slot];
            let (pivot, entry) = (upper[p].into(), row[p].into());
            if entry != 0 {
                if let Some(q) = T::exact_quotient(row[p], upper[p]) {
                    shear(&mut row[p + 1..], &upper[p + 1..], q)?;
                } else {
                    let (g, s, t) = extended_gcd(pivot, entry)?;
                    let v = pivot / g;
                    let u = (entry / g).checked_neg()?;
                    upper[p] = T::try_from(g).ok()?;
                    for (x, y) in upper[p + 1..].iter_mut().zip(&mut row[p + 1..]) {
                        let (old_x, old_y) = (*x, *y);
                        *x = T::combine(s, old_x, t, old_y)?;
                        *y = T::combine(u, old_x, v, old_y)?;
                    }
                    dirty = dirty.min(slot);
                }
                row[p] = T::try_from(0).ok()?;
            }
            start = p + 1;
            slot += 1;
        }
        if let Some(offset) = row[start..].iter().position(|&v| v.into() != 0) {
            let p = start + offset;
            if row[p].into() < 0 {
                for x in &mut row[p..] {
                    *x = T::try_from((*x).into().checked_neg()?).ok()?;
                }
            }
            pivots.insert(slot, p);
            basis.insert(slot, std::mem::replace(&mut row, Vec::with_capacity(n)));
            dirty = dirty.min(slot);
        }
        for j in dirty..basis.len() {
            let (above, rest) = basis.split_at_mut(j);
            let upper = &rest[0];
            let p = pivots[j];
            let d = upper[p].into();
            for r in above {
                let x = r[p].into();
                if x >= 0 && x < d {
                    continue;
                }
                let (q, rem) = T::quotient_remainder(r[p], upper[p]);
                r[p] = rem;
                shear(&mut r[p + 1..], &upper[p + 1..], q)?;
            }
        }
        if basis.len() == n && (0..n).all(|j| basis[j][j].into() == 1) {
            break;
        }
    }
    let entries = basis
        .iter()
        .flatten()
        .map(|&x| Integer::from(x.into()))
        .collect();
    Some(Matrix::from_vec(basis.len(), n, entries))
}

/// Subtract the specified multiple of a source suffix, reporting overflow to the private trial.
fn shear<T: Cell>(target: &mut [T], source: &[T], q: i128) -> Option<()> {
    for (x, &y) in target.iter_mut().zip(source) {
        *x = T::subtract(*x, q, y)?;
    }
    Some(())
}

// Euclidean remainders are nonnegative. Checked coefficients let the caller
// resume with GMP for the few cases that exceed the native accumulator.
/// Return a positive gcd and signed Bézout coefficients, or None on checked arithmetic overflow.
///
/// [Knuth, *The Art of Computer Programming*, vol. 2, §4.5.2, extended Euclidean algorithm](https://www-cs.stanford.edu/~knuth/taocp.html).
fn extended_gcd(pivot: i128, entry: i128) -> Option<(i128, i128, i128)> {
    let (mut a, mut b) = (pivot, entry.checked_abs()?);
    let (mut s, mut t) = (1i128, 0i128);
    let (mut u, mut v) = (0i128, 1i128);
    while b != 0 {
        let q = a / b;
        (a, b) = (b, a % b);
        (s, t) = (t, s.checked_sub(q.checked_mul(t)?)?);
        (u, v) = (v, u.checked_sub(q.checked_mul(v)?)?);
    }
    Some((a, s, if entry < 0 { u.checked_neg()? } else { u }))
}

/// Unit tests for word hnf.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank_deficient::add_rows_to_row_hnf;

    /// Force promotion at both word limits and compare against insertion from the original input.
    #[test]
    fn promotes_then_falls_back_without_using_partial_updates() {
        // Upper triangular bidiagonal prefix. Its unit pivots propagate
        // powers of 127 into a free column during canonical reduction.
        for (n, fits_wide) in [(12, true), (22, false)] {
            let mut a = Matrix::zero(n, n + 1);
            for i in 0..n {
                a[(i, i)] = 1.into();
                a[(i, i + 1)] = 127.into();
            }
            assert!(insert::<i64>(&a, |_, _| {}).is_none());
            assert_eq!(insert::<i128>(&a, |_, _| {}).is_some(), fits_wide);
            assert_eq!(crate::row_hnf(&a), add_rows_to_row_hnf(&a, 0));
        }
    }

    /// Exercise signed Bézout coefficients and a new pivot preceding an established pivot.
    #[test]
    fn signed_bezout_and_insertion_before_an_existing_pivot() {
        let mut a = Matrix::from_vec(
            4,
            4,
            [0, 0, 6, 1, 0, 2, -4, 5, 7, 0, 0, -1, -2, 3, 6, 2]
                .into_iter()
                .map(Integer::from)
                .collect(),
        );
        for _ in 0..4 {
            assert_eq!(
                insert::<i64>(&a, |_, _| {}).unwrap(),
                add_rows_to_row_hnf(&a, 0)
            );
            a.swap_rows(0, 3);
            a.swap_rows(1, 2);
            a = a.transpose();
        }
    }
}

/// Boundary cases for the two checked insertion precisions.
#[cfg(test)]
mod cell_tests {
    use super::Cell;

    /// Signed exact division, Euclidean residues, cancellation and overflow at both widths.
    #[test]
    fn checked_cell_contract() {
        assert_eq!(i64::exact_quotient(-12,3),Some(-4));
        assert_eq!(i128::exact_quotient(-11,3),None);
        assert_eq!(i128::exact_quotient(i128::MIN,1),Some(i128::MIN));
        assert_eq!(i64::quotient_remainder(-11,3),(-4,1));
        assert_eq!(i128::quotient_remainder(-11,3),(-4,1));
        assert_eq!(i64::subtract(i64::MAX,2,i64::MAX),Some(-i64::MAX));
        assert_eq!(i128::subtract(i128::MAX,-1,1),None);
        assert_eq!(i64::combine(2,7,-1,14),Some(0));
        assert_eq!(i128::combine(2,i128::MAX,0,1),None);
    }
}
