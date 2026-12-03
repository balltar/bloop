//! Deterministic Smith invariant factors over the integers.
//!
//! [McKernan, Algebra 100B, Lecture 14, Smith reduction over a Euclidean domain](https://mathweb.ucsd.edu/~jmckerna/Teaching/23-24/Winter/100B/l_14.pdf).
use crate::{integer_ops::bezout_2x2, matrix::Matrix};
use rug::{Complete, Integer};

/// Returns the positive Smith invariant factors in divisibility order, including ones.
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
    let mut d = a.clone();
    let rank = reduce(&mut d, None);
    (0..rank).map(|i| d[(i, i)].clone()).collect()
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
    reduce(&mut d, Some((&mut u, &mut v)));
    SmithDecomposition { u, d, v }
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
        let pivot = (k..m).find_map(|i| (k..n).find(|&j| work[(i, j)] != 0).map(|j| (i, j)));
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
                    work.add_row_multiple_range(i, k, &q, k, n);
                    if let Some((u, _)) = witnesses.as_mut() {
                        u.add_row_multiple(i, k, &q);
                    }
                } else {
                    let (_, s, t, u, v) = bezout_2x2(p, x);
                    work.apply_row_2x2_range(k, i, &s, &t, &u, &v, k, n);
                    if let Some((left, _)) = witnesses.as_mut() {
                        left.apply_row_2x2(k, i, &s, &t, &u, &v);
                    }
                }
            }
            for j in k + 1..n {
                let p = &work[(k, k)];
                let x = &work[(k, j)];
                if x == &0 {
                    continue;
                }
                if x.is_divisible(p) {
                    let q = -x.div_exact_ref(p).complete();
                    work.add_col_multiple_range(j, k, &q, k, m);
                    if let Some((_, v)) = witnesses.as_mut() {
                        v.add_col_multiple(j, k, &q);
                    }
                } else {
                    let (_, s, t, u, v) = bezout_2x2(p, x);
                    // Column operations multiply on the right.
                    work.apply_col_2x2_range(k, j, &s, &u, &t, &v, k, m);
                    if let Some((_, right)) = witnesses.as_mut() {
                        right.apply_col_2x2(k, j, &s, &u, &t, &v);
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
