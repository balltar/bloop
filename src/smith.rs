//! Deterministic Smith invariant factors over the integers.
//!
//! [McKernan, Algebra 100B, Lecture 14, Smith reduction over a Euclidean domain](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
use crate::{integer_ops::bezout_2x2, matrix::Matrix};
use rug::{Assign, Complete, Integer};

/// Returns the positive Smith invariant factors in divisibility order, including ones.
/// Small inputs can use checked Euclidean reduction. On squares of order 8 through 16
/// with large binary nullity, try determinant-certified prime-power factors first.
/// See [Dumas, Saunders and Villard (2001)](https://doi.org/10.1006/jsco.2001.0451).
/// The general path splits off unit factors using compact Hermite form.
/// Compare [FLINT 3.6.0 Hermite-based Smith reduction](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf.c).
/// The vector length is the rank. Fill the remaining diagonal positions with
/// zeros to obtain the Smith form in the input shape.
///
/// ```
/// use rug::Integer;
/// use zzmat::{matrix::Matrix, smith_invariants};
/// let a = Matrix::from_vec(2, 2, [6, 0, 0, 10].map(Integer::from).to_vec());
/// assert_eq!(smith_invariants(&a), [2, 30]);
/// ```
///
/// [McKernan, Algebra 100B, Lecture 14, Smith reduction over a Euclidean domain](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
pub fn smith_invariants(a: &Matrix<Integer>) -> Vec<Integer> {
    if is_diagonal(a) {
        return diagonal_factors(a);
    }
    if tiny_shape(a) {
        if let Some((d, _, _)) = word_reduce(a, false) {
            return (0..a.rows().min(a.cols()))
                .map(|i| d[i][i])
                .take_while(|&v| v != 0)
                .map(Integer::from)
                .collect();
        }
    }
    if a.rows().min(a.cols()) < 4 {
        let mut d = a.clone();
        let rank = reduce(&mut d, None);
        return (0..rank).map(|i| d[(i, i)].clone()).collect();
    }
    let mut content = Integer::new();
    for x in a.data() {
        content.gcd_mut(x);
        if content == 1 {
            break;
        }
    }
    let mut primitive;
    let input = if content > 1 {
        primitive = a.clone();
        for x in primitive.data_mut() {
            x.div_exact_mut(&content);
        }
        &primitive
    } else {
        a
    };
    let transposed;
    let oriented = if input.cols() > input.rows() {
        transposed = input.transpose();
        &transposed
    } else {
        input
    };
    if many_even_factors(input) {
        if let Some(mut factors) = local_factors(input) {
            if content > 1 {
                for f in &mut factors {
                    *f *= &content;
                }
            }
            return factors;
        }
    }
    let h = crate::row_hnf(oriented);
    let mut keep_rows = Vec::new();
    let mut keep_cols = vec![true; h.cols()];
    for i in 0..h.rows() {
        let j = h
            .first_nonzero_in_row(i, 0, h.cols())
            .expect("compact HNF has nonzero rows");
        if h[(i, j)] == 1 {
            keep_cols[j] = false;
        } else {
            keep_rows.push(i);
        }
    }
    // A unit pivot column is e_i, so clearing its row leaves the complementary block intact.
    let mut factors = vec![content.clone(); h.rows() - keep_rows.len()];
    if keep_rows.is_empty() {
        return factors;
    }
    let cols: Vec<_> = (0..h.cols()).filter(|&j| keep_cols[j]).collect();
    let mut tail = h.select_rows(&keep_rows).select_cols(&cols);
    if tail.rows() == 1 {
        let mut g = Integer::new();
        for x in tail.data() {
            g.gcd_mut(x);
        }
        factors.push(g * content);
    } else {
        let rank = if is_diagonal(&tail) {
            normalize_diagonal(&mut tail, None)
        } else {
            reduce(&mut tail, None)
        };
        factors.extend((0..rank).map(|i| (&tail[(i, i)] * &content).complete()));
    }
    factors
}

/// A Smith decomposition in the convention `u * a * v == d`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmithDecomposition {
    /// Unimodular left multiplier, square of order equal to the input row count.
    pub u: Matrix<Integer>,
    /// Smith diagonal in the original rectangular shape, including trailing zeros.
    pub d: Matrix<Integer>,
    /// Unimodular right multiplier, square of order equal to the input column count.
    pub v: Matrix<Integer>,
}

impl SmithDecomposition {
    /// Check the dimensions, canonical diagonal, both unimodular determinants and exact
    /// product against the original input. Verification is opt-in and does not rerun SNF.
    pub fn verifies(&self, a: &Matrix<Integer>) -> bool {
        let (m, n) = (a.rows(), a.cols());
        if (self.d.rows(), self.d.cols()) != (m, n)
            || (self.u.rows(), self.u.cols()) != (m, m)
            || (self.v.rows(), self.v.cols()) != (n, n)
            || !is_diagonal(&self.d)
        {
            return false;
        }
        for i in 0..m.min(n) {
            let x = &self.d[(i, i)];
            if x < &0 {
                return false;
            }
            if i > 0 && x != &0 {
                let prev = &self.d[(i - 1, i - 1)];
                if prev == &0 || !x.is_divisible(prev) {
                    return false;
                }
            }
        }
        crate::solve::det_bareiss(&self.u).abs() == 1
            && crate::solve::det_bareiss(&self.v).abs() == 1
            && self.u.mul(a).mul(&self.v) == self.d
    }
}

/// Compute a Smith diagonal and both integral changes of basis at any rank.
/// Medium squares carry the identity through an initial row HNF to recover its multiplier.
/// Compare [FLINT 3.6.0 Smith transforms](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf_transform.c).
/// For an m by n input the shapes are m by m, m by n, and n by n.
/// The diagonal is canonical; the choices of unimodular multipliers can vary.
///
/// ```
/// use rug::Integer;
/// use zzmat::{matrix::Matrix, smith_decomposition};
/// let a = Matrix::from_vec(2, 2, [6,0,0,10].map(Integer::from).to_vec());
/// let s = smith_decomposition(&a);
/// assert_eq!(s.u.mul(&a).mul(&s.v), s.d);
/// assert_eq!(s.d.data(), &[2,0,0,30].map(Integer::from));
/// ```
///
/// [McKernan, Algebra 100B, Lecture 14, Smith reduction over a Euclidean domain](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
pub fn smith_decomposition(a: &Matrix<Integer>) -> SmithDecomposition {
    if tiny_shape(a)
        || (a.rows().min(a.cols()) >= 2 && a.rows().max(a.cols()) <= 16 && is_diagonal(a))
    {
        if let Some((d, u, vt)) = word_reduce(a, true) {
            return SmithDecomposition {
                d: from_words(a.rows(), a.cols(), d),
                u: from_words(a.rows(), a.rows(), u),
                v: from_words(a.cols(), a.cols(), vt).transpose(),
            };
        }
    }
    let mut u = Matrix::identity(a.rows());
    let mut v = Matrix::identity(a.cols());
    let mut d = a.clone();
    if is_diagonal(&d) {
        normalize_diagonal(&mut d, Some((&mut u, &mut v)));
    } else {
        if a.rows() == a.cols() && (12..=64).contains(&a.rows()) {
            let augmented = Matrix::hcat(a, &u);
            let reduced = if many_even_factors(a) {
                sorted_insert(&augmented)
            } else {
                crate::row_hnf(&augmented)
            };
            (d, u) = reduced.split_on_cols(&(0..a.cols()).collect::<Vec<_>>());
            if clear_triangular(&mut d, &mut v) {
                normalize_diagonal(&mut d, Some((&mut u, &mut v)));
                return SmithDecomposition { u, d, v };
            }
        }
        reduce(&mut d, Some((&mut u, &mut v)));
    }
    SmithDecomposition { u, d, v }
}

/// Return the nonzero diagonal factors, using checked word lcms when possible.
/// A failed conversion or lcm restarts the pair repairs on arbitrary-precision integers.
/// See [FLINT diagonal Smith reduction](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf_diagonal.c).
fn diagonal_factors(a: &Matrix<Integer>) -> Vec<Integer> {
    let mut values: Vec<_> = (0..a.rows().min(a.cols()))
        .filter(|&i| a[(i, i)] != 0)
        .map(|i| a[(i, i)].clone().abs())
        .collect();
    if let Some(small) = values
        .iter()
        .map(Integer::to_u64)
        .collect::<Option<Vec<_>>>()
        .and_then(word_chain)
    {
        return small.into_iter().map(Integer::from).collect();
    }
    for i in 0..values.len() {
        for j in i + 1..values.len() {
            if values[i] == 1 {
                break;
            }
            if !values[j].is_divisible(&values[i]) {
                let g = values[i].gcd_ref(&values[j]).complete();
                let q = values[i].div_exact_ref(&g).complete();
                values[j] *= q;
                values[i] = g;
            }
        }
    }
    values
}

/// Repair a positive word diagonal by gcd/lcm exchanges, returning None if an lcm exceeds u64.
fn word_chain(mut values: Vec<u64>) -> Option<Vec<u64>> {
    for i in 0..values.len() {
        for j in i + 1..values.len() {
            let a = values[i];
            if a == 1 {
                break;
            }
            let mut r = values[j] % a;
            if r == 0 {
                continue;
            }
            let mut g = a;
            while r != 0 {
                (g, r) = (r, g % r);
            }
            values[j] = values[j].checked_mul(a / g)?;
            values[i] = g;
        }
    }
    Some(values)
}

/// Clear an upper-triangular prefix with divisible pivot rows by right shears. Every
/// completed column update preserves D = U A V even when a later pivot requires fallback.
fn clear_triangular(d: &mut Matrix<Integer>, v: &mut Matrix<Integer>) -> bool {
    let n = d.cols();
    for i in 0..n {
        if d[(i, i)] == 0 {
            return is_diagonal(d);
        }
        for j in i + 1..n {
            if d[(i, j)] == 0 {
                continue;
            }
            if !d[(i, j)].is_divisible(&d[(i, i)]) {
                return false;
            }
            let q = -d[(i, j)].div_exact_ref(&d[(i, i)]).complete();
            // The leading block was already cleared and echelon form has zeros below this pivot.
            d[(i, j)] = Integer::new();
            Pair::Shear(&q).cols(v, i, j, 0);
        }
    }
    true
}

/// Test whether all off-diagonal entries vanish, also for rectangular matrices.
fn is_diagonal(a: &Matrix<Integer>) -> bool {
    (0..a.rows()).all(|i| (0..a.cols()).all(|j| i == j || a[(i, j)] == 0))
}

/// Normalize signs and replace each obstructing diagonal pair by its gcd and lcm.
/// With witnesses, apply a determinant-one Bézout pair and two column shears.
/// See [FLINT 3.6.0 diagonal reduction](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf_diagonal.c).
fn normalize_diagonal(
    d: &mut Matrix<Integer>,
    mut witnesses: Option<(&mut Matrix<Integer>, &mut Matrix<Integer>)>,
) -> usize {
    let n = d.rows().min(d.cols());
    for i in 0..n {
        if d[(i, i)] < 0 {
            d[(i, i)] *= -1;
            if let Some((u, _)) = witnesses.as_mut() {
                u.scale_row(i, &Integer::from(-1));
            }
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            if d[(i, i)] == 1 {
                break;
            }
            if d[(j, j)] == 0 {
                continue;
            }
            if d[(i, i)] == 0 {
                d[(i, i)] = std::mem::take(&mut d[(j, j)]);
                if let Some((u, v)) = witnesses.as_mut() {
                    u.swap_rows(i, j);
                    v.swap_cols(i, j);
                }
            } else if !d[(j, j)].is_divisible(&d[(i, i)]) {
                let g = if let Some((u, v)) = witnesses.as_mut() {
                    let (g, s, t, neg_b, a) = bezout_2x2(&d[(i, i)], &d[(j, j)]);
                    Pair::Bezout(&s, &t, &neg_b, &a).rows(u, i, j, 0);
                    v.add_col_multiple(i, j, &Integer::from(1));
                    Pair::Shear(&(&t * &neg_b).complete()).cols(v, i, j, 0);
                    g
                } else {
                    d[(i, i)].gcd_ref(&d[(j, j)]).complete()
                };
                let scale = d[(i, i)].div_exact_ref(&g).complete();
                d[(j, j)] *= scale;
                d[(i, i)] = g;
            }
        }
    }
    (0..n).take_while(|&i| d[(i, i)] != 0).count()
}

/// An elementary operation on a pivot and a later coordinate.
enum Pair<'a> {
    /// Add the given multiple of the pivot to the target.
    Shear(&'a Integer),
    /// Apply the two rows of the Bézout matrix to the coordinate pair.
    Bezout(&'a Integer, &'a Integer, &'a Integer, &'a Integer),
}
impl Pair<'_> {
    /// Update both entries with one reusable integer for the first output.
    fn apply(&self, pivot: &mut Integer, target: &mut Integer, scratch: &mut Integer) {
        match *self {
            Self::Shear(q) => {
                if *pivot != 0 {
                    *target += q * &*pivot;
                }
            }
            Self::Bezout(s, t, u, v) => {
                if *pivot == 0 && *target == 0 {
                    return;
                }
                scratch.assign(s * &*pivot);
                *scratch += t * &*target;
                *target *= v;
                *target += u * &*pivot;
                std::mem::swap(pivot, scratch);
            }
        }
    }
    /// Transform rows i and j starting at column start, with i < j.
    fn rows(&self, a: &mut Matrix<Integer>, i: usize, j: usize, start: usize) {
        let n = a.cols();
        let (top, bottom) = a.data_mut().split_at_mut(j * n);
        let mut tmp = Integer::new();
        for (x, y) in top[i * n + start..(i + 1) * n]
            .iter_mut()
            .zip(&mut bottom[start..n])
        {
            self.apply(x, y, &mut tmp);
        }
    }
    /// Transform columns i and j starting at row start, with i < j.
    fn cols(&self, a: &mut Matrix<Integer>, i: usize, j: usize, start: usize) {
        let n = a.cols();
        let mut tmp = Integer::new();
        for row in a.data_mut()[start * n..].chunks_exact_mut(n) {
            let (left, right) = row.split_at_mut(j);
            self.apply(&mut left[i], &mut right[0], &mut tmp);
        }
    }
}

/// Select a smallest nonzero pivot, stopping early on a unit.
fn choose_pivot(a: &Matrix<Integer>, k: usize) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for i in k..a.rows() {
        for j in k..a.cols() {
            let x = &a[(i, j)];
            if x == &0 {
                continue;
            }
            if x == &1 || x == &-1 {
                return Some((i, j));
            }
            if best.is_none_or(|pos| x.cmp_abs(&a[pos]).is_lt()) {
                best = Some((i, j));
            }
        }
    }
    best
}

/// Reduce the active block in place and return its rank. With identities supplied,
/// mirror each row operation on all of U and each column operation on all of V.
/// Only the working matrix has zeros that justify suffix-only updates.
///
/// [McKernan, Algebra 100B, Lecture 14, Smith reduction over a Euclidean domain](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
fn reduce(
    work: &mut Matrix<Integer>,
    mut witnesses: Option<(&mut Matrix<Integer>, &mut Matrix<Integer>)>,
) -> usize {
    let (m, n) = (work.rows(), work.cols());
    let mut rank = 0;
    for k in 0..m.min(n) {
        let pivot = choose_pivot(work, k);
        let Some((i, j)) = pivot else { break };
        work.swap_rows(k, i);
        work.swap_cols(k, j);
        if let Some((u, v)) = witnesses.as_mut() {
            u.swap_rows(k, i);
            v.swap_cols(k, j);
        }
        if work[(k, k)] < 0 {
            work.scale_row(k, &Integer::from(-1));
            if let Some((u, _)) = witnesses.as_mut() {
                u.scale_row(k, &Integer::from(-1));
            }
        }

        loop {
            for i in k + 1..m {
                let p = &work[(k, k)];
                let x = &work[(i, k)];
                if x == &0 {
                    continue;
                }
                if x.is_divisible(p) {
                    let q = -x.div_exact_ref(p).complete();
                    Pair::Shear(&q).rows(work, k, i, k + 1);
                    work[(i, k)] = Integer::new();
                    if let Some((u, _)) = witnesses.as_mut() {
                        Pair::Shear(&q).rows(u, k, i, 0);
                    }
                } else {
                    let (g, s, t, u, v) = bezout_2x2(p, x);
                    Pair::Bezout(&s, &t, &u, &v).rows(work, k, i, k + 1);
                    work[(k, k)] = g;
                    work[(i, k)] = Integer::new();
                    if let Some((left, _)) = witnesses.as_mut() {
                        Pair::Bezout(&s, &t, &u, &v).rows(left, k, i, 0);
                    }
                }
            }
            let mut column_clear = true;
            for j in k + 1..n {
                let p = &work[(k, k)];
                let x = &work[(k, j)];
                if x == &0 {
                    continue;
                }
                if x.is_divisible(p) {
                    let q = -x.div_exact_ref(p).complete();
                    if !column_clear {
                        Pair::Shear(&q).cols(work, k, j, k + 1);
                    }
                    work[(k, j)] = Integer::new();
                    if let Some((_, v)) = witnesses.as_mut() {
                        Pair::Shear(&q).cols(v, k, j, 0);
                    }
                } else {
                    let (g, s, t, u, v) = bezout_2x2(p, x);
                    // Column operations multiply on the right.
                    column_clear = false;
                    Pair::Bezout(&s, &t, &u, &v).cols(work, k, j, k + 1);
                    work[(k, k)] = g;
                    work[(k, j)] = Integer::new();
                    if let Some((_, right)) = witnesses.as_mut() {
                        Pair::Bezout(&s, &t, &u, &v).cols(right, k, j, 0);
                    }
                }
            }
            // A column Bezout step can reintroduce entries below the pivot.
            if (k + 1..m).any(|i| work[(i, k)] != 0) {
                continue;
            }
            let p = &work[(k, k)];
            let obstruction =
                (k + 1..m).find(|&i| (k + 1..n).any(|j| !work[(i, j)].is_divisible(p)));
            if let Some(i) = obstruction {
                // Column k is clear, so this keeps p in place and puts a
                // nonmultiple in its row. The next clearing pass shrinks p.
                work.add_row_multiple_range(k, i, &Integer::from(1), k, n);
                if let Some((u, _)) = witnesses.as_mut() {
                    u.add_row_multiple(k, i, &Integer::from(1));
                }
            } else {
                rank += 1;
                break;
            }
        }
    }
    rank
}

/// Bound the speculative word reduction's working set. All arithmetic remains checked.
fn tiny_shape(a: &Matrix<Integer>) -> bool {
    (2..=6).contains(&a.rows()) && (2..=6).contains(&a.cols())
}

/// Materialize the word result in the public arbitrary-precision representation.
fn from_words(m: usize, n: usize, rows: Vec<Vec<i64>>) -> Matrix<Integer> {
    Matrix::from_vec(
        m,
        n,
        rows.into_iter().flatten().map(Integer::from).collect(),
    )
}

/// Construct the rows of a word identity for tracking a unimodular change of basis.
fn word_identity(n: usize) -> Vec<Vec<i64>> {
    (0..n)
        .map(|i| (0..n).map(|j| i64::from(i == j)).collect())
        .collect()
}

/// Compute x - q*y in a wide register before narrowing the exact result.
fn subtract_multiple(x: i64, q: i64, y: i64) -> Option<i64> {
    i64::try_from(i128::from(x) - i128::from(q) * i128::from(y)).ok()
}

/// Subtract q times a source row from a distinct target row, starting at column k.
fn shear_rows(rows: &mut [Vec<i64>], i: usize, j: usize, k: usize, q: i64) -> Option<()> {
    for col in k..rows[i].len() {
        rows[i][col] = subtract_multiple(rows[i][col], q, rows[j][col])?;
    }
    Some(())
}

/// Reduce by Euclidean shears, restarting at a smaller pivot for each nonzero remainder.
/// With witnesses, rows of the third result represent columns of V. Any overflow discards
/// the private attempt; callers retain A for the GMP path.
/// See [McKernan, Algebra 100B, Lecture 14](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
fn word_reduce(
    a: &Matrix<Integer>,
    witness: bool,
) -> Option<(Vec<Vec<i64>>, Vec<Vec<i64>>, Vec<Vec<i64>>)> {
    let (m, n) = (a.rows(), a.cols());
    let mut d: Vec<Vec<i64>> = a
        .data()
        .chunks_exact(n)
        .map(|r| r.iter().map(Integer::to_i64).collect())
        .collect::<Option<_>>()?;
    let mut u = if witness {
        word_identity(m)
    } else {
        Vec::new()
    };
    let mut vt = if witness {
        word_identity(n)
    } else {
        Vec::new()
    };
    for k in 0..m.min(n) {
        let mut smallest = u64::MAX;
        let mut pos = None;
        'scan: for i in k..m {
            for j in k..n {
                let x = d[i][j].unsigned_abs();
                if x != 0 && x < smallest {
                    pos = Some((i, j));
                    smallest = x;
                    if x == 1 {
                        break 'scan;
                    }
                }
            }
        }
        let Some((i, j)) = pos else {
            break;
        };
        d.swap(i, k);
        if witness {
            u.swap(i, k);
            vt.swap(j, k);
        }
        for r in &mut d {
            r.swap(j, k);
        }
        'pivot: loop {
            let p = d[k][k];
            for i in k + 1..m {
                if d[i][k] == 0 {
                    continue;
                }
                let q = d[i][k].checked_div(p)?;
                shear_rows(&mut d, i, k, k, q)?;
                if witness {
                    shear_rows(&mut u, i, k, 0, q)?;
                }
                if d[i][k] != 0 {
                    d.swap(i, k);
                    if witness {
                        u.swap(i, k);
                    }
                    continue 'pivot;
                }
            }
            for j in k + 1..n {
                if d[k][j] == 0 {
                    continue;
                }
                let q = d[k][j].checked_div(p)?;
                // The cleared pivot column has no support below k.
                d[k][j] = subtract_multiple(d[k][j], q, p)?;
                if witness {
                    shear_rows(&mut vt, j, k, 0, q)?;
                }
                if d[k][j] != 0 {
                    for row in &mut d {
                        row.swap(k, j);
                    }
                    if witness {
                        vt.swap(k, j);
                    }
                    continue 'pivot;
                }
            }
            if p.unsigned_abs() > 1 {
                if let Some(i) = (k + 1..m).find(|&i| d[i][k + 1..].iter().any(|x| x % p != 0)) {
                    shear_rows(&mut d, k, i, k, -1)?;
                    if witness {
                        shear_rows(&mut u, k, i, 0, -1)?;
                    }
                    continue;
                }
            }
            if p < 0 {
                d[k][k] = p.checked_neg()?;
                if witness {
                    for x in &mut u[k] {
                        *x = x.checked_neg()?;
                    }
                }
            }
            break;
        }
    }
    Some((d, u, vt))
}

/// Select small square inputs with many even invariant factors using binary rank as a cheap screen.
fn many_even_factors(a: &Matrix<Integer>) -> bool {
    a.rows() == a.cols()
        && (8..=16).contains(&a.rows())
        && crate::general_hnf::binary_nullity(a) >= a.rows() / 2
}

/// Insert rows of modest height first to limit intermediate growth. The same permutation
/// carries the identity columns on augmented inputs. Failed checked insertion retries exactly.
fn sorted_insert(a: &Matrix<Integer>) -> Matrix<Integer> {
    let mut order: Vec<_> = (0..a.rows()).collect();
    order.sort_by_cached_key(|&i| {
        a.data()[i * a.cols()..(i + 1) * a.cols()]
            .iter()
            .map(|x| u64::from(x.significant_bits()))
            .sum::<u64>()
    });
    let sorted = a.select_rows(&order);
    crate::word_hnf::try_insert(&sorted).unwrap_or_else(|| crate::row_hnf(&sorted))
}

/// Compute the absolute determinant using checked fraction-free elimination, or decline on overflow.
/// See [Bareiss (1968), Sylvester's identity](https://doi.org/10.1090/S0025-5718-1968-0226829-0).
fn word_det(a: &Matrix<Integer>) -> Option<u64> {
    let n = a.rows();
    if n == 0 {
        return Some(1);
    }
    let mut d: Vec<_> = a
        .data()
        .iter()
        .map(Integer::to_i128)
        .collect::<Option<_>>()?;
    let mut prev = 1i128;
    for k in 0..n - 1 {
        if d[k * n + k] == 0 {
            let Some(r) = (k + 1..n).find(|&r| d[r * n + k] != 0) else {
                return Some(0);
            };
            for j in k..n {
                d.swap(k * n + j, r * n + j);
            }
        }
        let pivot = d[k * n + k];
        for i in k + 1..n {
            for j in k + 1..n {
                let lhs = pivot.checked_mul(d[i * n + j])?;
                let rhs = d[i * n + k].checked_mul(d[k * n + j])?;
                d[i * n + j] = lhs.checked_sub(rhs)?.checked_div(prev)?;
            }
        }
        prev = pivot;
    }
    u64::try_from(d[n * n - 1].unsigned_abs()).ok()
}

/// Recover factors of a nonsingular small square from prime-power Smith forms. The exact
/// determinant bounds the valuations and certifies that the tested primes exhaust the support.
/// See [Dumas, Saunders and Villard (2001), On Efficient Sparse Integer Matrix Smith Normal Form Computations](https://doi.org/10.1006/jsco.2001.0451).
fn local_factors(a: &Matrix<Integer>) -> Option<Vec<Integer>> {
    let det = word_det(a)?;
    if det == 0 {
        return None;
    }
    let mut remaining = det;
    let mut powers = Vec::new();
    for p in [2u32, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
        let mut modulus = 1u32;
        while remaining % u64::from(p) == 0 {
            remaining /= u64::from(p);
            modulus = modulus.checked_mul(p)?;
        }
        if modulus > 1 {
            powers.push((p, modulus));
        }
        if remaining == 1 {
            break;
        }
    }
    if remaining != 1 {
        return None;
    }
    let mut factors = vec![1u64; a.rows()];
    for (p, modulus) in powers {
        accumulate_local_factors(a, p, modulus, &mut factors);
    }
    (factors.iter().try_fold(1u64, |acc, x| acc.checked_mul(*x)) == Some(det))
        .then(|| factors.into_iter().map(Integer::from).collect())
}

/// Split off units over Z/(p^e), then divide the remaining block by p. Each division
/// contributes one p to every remaining factor. Unit row scalings avoid modular inverses.
/// See [Dumas, Saunders and Villard (2001), local Smith forms](https://doi.org/10.1006/jsco.2001.0451).
fn accumulate_local_factors(a: &Matrix<Integer>, p: u32, power: u32, factors: &mut [u64]) {
    let n = a.rows();
    let mut d: Vec<_> = a.data().iter().map(|x| u64::from(x.mod_u(power))).collect();
    let mut m = u64::from(power);
    let p = u64::from(p);
    let mut k = 0;
    while k < n && m > 1 {
        let pos = (k..n).find_map(|i| (k..n).find(|&j| d[i * n + j] % p != 0).map(|j| (i, j)));
        if let Some((i, j)) = pos {
            for col in k..n {
                d.swap(k * n + col, i * n + col);
            }
            for row in k..n {
                d.swap(row * n + k, row * n + j);
            }
            let u = d[k * n + k];
            for i in k + 1..n {
                let x = d[i * n + k];
                if x == 0 {
                    continue;
                }
                for j in k + 1..n {
                    let y = (u * d[i * n + j]) % m;
                    let z = (x * d[k * n + j]) % m;
                    d[i * n + j] = (y + m - z) % m;
                }
            }
            k += 1;
        } else {
            for i in k..n {
                factors[i] *= p;
                for j in k..n {
                    d[i * n + j] /= p;
                }
            }
            m /= p;
        }
    }
}

/// Algebraic identities and boundary conditions for the internal Smith kernels.
#[cfg(test)]
mod tests {
    use super::*;

    /// Compare the local exponents to a prescribed chain after unimodular coordinate changes.
    #[test]
    fn local_layers_and_determinant_certificate() {
        let a = from_words(3, 3, vec![vec![0, -6, -6], vec![2, 2, 0], vec![0, 0, 30]]);
        assert_eq!(word_det(&a), Some(360));
        let mut powers = vec![1; 3];
        accumulate_local_factors(&a, 2, 8, &mut powers);
        assert_eq!(powers, [2, 2, 2]);
        accumulate_local_factors(&a, 3, 9, &mut powers);
        assert_eq!(powers, [2, 6, 6]);
        assert_eq!(local_factors(&a).unwrap(), [2, 6, 30]);
        assert_eq!(local_factors(&Matrix::identity(3)).unwrap(), [1, 1, 1]);
        assert_eq!(
            local_factors(&from_words(2, 2, vec![vec![37, 0], vec![0, 1]])),
            None
        );
        assert_eq!(local_factors(&Matrix::zero(2, 2)), None);
        let mut overflow = Matrix::identity(2);
        overflow[(0, 0)] = Integer::from(1) << 126;
        overflow[(1, 1)] = 4.into();
        assert_eq!(word_det(&overflow), None);
        let big = from_words(2, 2, vec![vec![1i64 << 32, 0], vec![0, 1]]);
        assert_eq!(local_factors(&big), None);
    }

    /// Exhaust every two-by-two matrix with coefficients from -2 to 2. Gcd and determinant
    /// give an independent oracle for both the local and checked Euclidean algorithms.
    #[test]
    fn small_kernels_against_two_by_two_minors() {
        for code in 0..625 {
            let xs: Vec<i64> = (0..4).map(|i| (code / 5i64.pow(i)) % 5 - 2).collect();
            let a = Matrix::from_vec(2, 2, xs.iter().copied().map(Integer::from).collect());
            let det = (xs[0] * xs[3] - xs[1] * xs[2]).unsigned_abs();
            assert_eq!(word_det(&a), Some(det));
            let mut g = Integer::new();
            for x in a.data() {
                g.gcd_mut(x);
            }
            let (d, u, vt) = word_reduce(&a, true).unwrap();
            let b = from_words(2, 2, d);
            assert_eq!(
                from_words(2, 2, u)
                    .mul(&a)
                    .mul(&from_words(2, 2, vt).transpose()),
                b
            );
            assert_eq!(b[(0, 1)], 0);
            assert_eq!(b[(1, 0)], 0);
            assert_eq!(b[(0, 0)], g);
            let last = if det == 0 {
                Integer::new()
            } else {
                Integer::from(det) / &g
            };
            assert_eq!(b[(1, 1)], last);
            if det != 0 {
                assert_eq!(local_factors(&a).unwrap(), [g, last]);
            }
        }
    }

    /// Overflow, cancellation and suffix boundaries of checked shear operations.
    #[test]
    fn word_arithmetic_boundaries() {
        assert_eq!(subtract_multiple(i64::MAX, 2, i64::MAX), Some(-i64::MAX));
        assert_eq!(subtract_multiple(i64::MAX, -1, 1), None);
        let mut rows = vec![vec![1, 2, 3], vec![4, 5, 6]];
        shear_rows(&mut rows, 1, 0, 1, -2).unwrap();
        assert_eq!(rows[1], [4, 9, 12]);
        shear_rows(&mut rows, 1, 0, 3, 100).unwrap();
        assert_eq!(rows[1], [4, 9, 12]);
        let a = from_words(2, 2, vec![vec![i64::MIN, 0], vec![0, 0]]);
        assert!(word_reduce(&a, true).is_none());
        assert_eq!(smith_invariants(&a), [Integer::from(1) << 63]);
        assert_eq!(smith_decomposition(&a).d[(0, 0)], Integer::from(1) << 63);
        assert_eq!(word_identity(1), [vec![1]]);
    }

    /// Word lcm overflow and wider inputs both restart diagonal normalization exactly.
    #[test]
    fn diagonal_chain_promotes_and_compacts() {
        assert_eq!(word_chain(vec![]), Some(vec![]));
        assert_eq!(word_chain(vec![6, 10, 15]), Some(vec![1, 30, 30]));
        assert_eq!(word_chain(vec![2, u64::MAX]), None);
        let mut a = Matrix::zero(4, 5);
        a[(1, 1)] = Integer::from(u64::MAX);
        a[(3, 3)] = (-2).into();
        assert!(is_diagonal(&a));
        assert_eq!(
            diagonal_factors(&a),
            [Integer::from(1), Integer::from(u64::MAX) * 2]
        );
        let huge = (Integer::from(1) << 190u32) + 1;
        a[(1, 1)] = huge;
        let ds = diagonal_factors(&a);
        let mut u = Matrix::identity(4);
        let mut v = Matrix::identity(5);
        let mut d = a.clone();
        assert_eq!(normalize_diagonal(&mut d, Some((&mut u, &mut v))), 2);
        assert_eq!(u.mul(&a).mul(&v), d);
        assert_eq!(ds, [d[(0, 0)].clone(), d[(1, 1)].clone()]);
    }

    /// Compare ordered coordinate updates with explicit scalar arithmetic, preserving untouched prefixes.
    #[test]
    fn pair_orientation_and_active_suffix() {
        let (s, t, u, v) = (
            Integer::from(1),
            Integer::from(2),
            Integer::from(-1),
            Integer::from(-1),
        );
        let op = Pair::Bezout(&s, &t, &u, &v);
        let (mut x, mut y, mut tmp) = (0.into(), 0.into(), 99.into());
        op.apply(&mut x, &mut y, &mut tmp);
        assert_eq!((x, y), (0.into(), 0.into()));
        let a = from_words(2, 2, vec![vec![1, 2], vec![3, 4]]);
        let mut b = a.clone();
        op.rows(&mut b, 0, 1, 1);
        assert_eq!(b, from_words(2, 2, vec![vec![1, 10], vec![3, -6]]));
        let mut b = a.clone();
        op.cols(&mut b, 0, 1, 1);
        assert_eq!(b, from_words(2, 2, vec![vec![1, 2], vec![11, -7]]));
        assert_eq!(choose_pivot(&a, 0), Some((0, 0)));
        assert_eq!(choose_pivot(&Matrix::zero(2, 3), 0), None);
        let mut b = a;
        assert_eq!(reduce(&mut b, None), 2);
        assert_eq!(b, from_words(2, 2, vec![vec![1, 0], vec![0, 2]]));
    }

    /// Binary nullity gates work only on selected shapes and row sorting preserves the input lattice.
    #[test]
    fn dispatch_and_row_permutation() {
        let mut a = Matrix::identity(8);
        assert!(!many_even_factors(&a));
        for i in 3..8 {
            a[(i, i)] = 2.into();
        }
        a.add_row_multiple(0, 7, &5.into());
        assert!(many_even_factors(&a));
        assert_eq!(sorted_insert(&a), crate::row_hnf(&a));
        assert!(tiny_shape(&Matrix::zero(2, 6)));
        assert!(!tiny_shape(&Matrix::zero(1, 6)));
        assert!(!many_even_factors(&Matrix::zero(8, 9)));
    }
}

/// Regression tests for pivot columns with and without a usable shear.
#[cfg(test)]
mod triangular_tests {
    use super::*;

    /// Verify the exact product after early exit, full success, and a trailing zero pivot.
    #[test]
    fn partial_shears_preserve_the_product() {
        for (row, completed) in [(vec![2, 4, 3], false), (vec![2, 4, -6], true)] {
            let a = from_words(3, 3, vec![row, vec![0, 3, 6], vec![0, 0, 0]]);
            let mut d = a.clone();
            let mut v = Matrix::identity(3);
            assert_eq!(clear_triangular(&mut d, &mut v), completed);
            assert_eq!(a.mul(&v), d);
            assert_eq!(crate::solve::det_bareiss(&v), 1);
            if completed {
                assert!(is_diagonal(&d));
            }
        }
    }
}
