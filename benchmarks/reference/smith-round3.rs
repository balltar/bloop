//! Deterministic Smith invariant factors over the integers.
//!
//! [McKernan, Algebra 100B, Lecture 14, Smith reduction over a Euclidean domain](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
use crate::{integer_ops::bezout_2x2, matrix::Matrix};
use rug::{Assign, Complete, Integer};

/// Returns the positive Smith invariant factors in divisibility order, including ones.
/// One compact Hermite form can split off unit factors before exact residual reduction.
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
    if is_diagonal(a) || a.rows().min(a.cols()) < 4 {
        let mut d = a.clone();
        let rank = if is_diagonal(&d) {
            normalize_diagonal(&mut d, None)
        } else {
            reduce(&mut d, None)
        };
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
    let h = if input.cols() > input.rows() {
        crate::row_hnf(&input.transpose())
    } else {
        crate::row_hnf(input)
    };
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
    let mut u = Matrix::identity(a.rows());
    let mut v = Matrix::identity(a.cols());
    let mut d = a.clone();
    if is_diagonal(&d) {
        normalize_diagonal(&mut d, Some((&mut u, &mut v)));
    } else {
        if a.rows() == a.cols() && (12..=64).contains(&a.rows()) {
            let augmented = Matrix::hcat(a, &u);
            let reduced = crate::row_hnf(&augmented);
            (d, u) = reduced.split_on_cols(&(0..a.cols()).collect::<Vec<_>>());
        }
        reduce(&mut d, Some((&mut u, &mut v)));
    }
    SmithDecomposition { u, d, v }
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
