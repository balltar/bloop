//! Word-prime LU factors for exact determinant and adjugate-vector products.
//! Intermediate dot products fit u64: n <= 64 and every prime is below 2^26.
//!
//! [FLINT, *A multimodular determinant*, Hadamard bound and signed CRT](https://flintlib.org/doc/tutorials/getting-started/multimodular.html).
use crate::matrix::Matrix;
use rug::{Complete, Integer, rand::RandState};

/// Compute the multiplicative inverse of a nonzero residue modulo a word prime.
fn inverse(x: u64, p: u64) -> u64 {
    let (mut a, mut b) = (p as i64, x as i64);
    let (mut u, mut v) = (0i64, 1i64);
    while b != 0 {
        let q = a / b;
        (a, b) = (b, a - q * b);
        (u, v) = (v, u - q * v);
    }
    u.rem_euclid(p as i64) as u64
}

// First 128 primes above 2^25. This covers the admitted Hadamard bounds.
const PRIMES: [u32; 128] = [
    33554467, 33554473, 33554501, 33554503, 33554509, 33554519, 33554527, 33554579, 33554581,
    33554593, 33554639, 33554641, 33554693, 33554699, 33554737, 33554743, 33554761, 33554771,
    33554789, 33554831, 33554839, 33554849, 33554867, 33554891, 33554903, 33554929, 33554951,
    33554959, 33554971, 33554977, 33554993, 33555019, 33555037, 33555061, 33555073, 33555077,
    33555079, 33555089, 33555101, 33555131, 33555149, 33555163, 33555167, 33555191, 33555199,
    33555209, 33555217, 33555241, 33555251, 33555259, 33555271, 33555281, 33555283, 33555287,
    33555289, 33555293, 33555317, 33555341, 33555373, 33555377, 33555383, 33555391, 33555397,
    33555419, 33555421, 33555439, 33555449, 33555461, 33555469, 33555481, 33555493, 33555497,
    33555499, 33555517, 33555527, 33555553, 33555563, 33555583, 33555611, 33555617, 33555629,
    33555647, 33555659, 33555661, 33555667, 33555679, 33555701, 33555703, 33555727, 33555737,
    33555751, 33555757, 33555799, 33555817, 33555853, 33555859, 33555883, 33555901, 33555913,
    33555931, 33555947, 33555959, 33555971, 33555989, 33555997, 33556009, 33556027, 33556037,
    33556051, 33556063, 33556069, 33556087, 33556093, 33556111, 33556123, 33556157, 33556183,
    33556189, 33556207, 33556231, 33556301, 33556339, 33556343, 33556357, 33556361, 33556381,
    33556399, 33556403,
];

#[derive(Clone, Copy)]
struct WordMod {
    p: u64,
    reciprocal: u64,
}

impl WordMod {
    /// Precompute the rounding-down reciprocal for this nonzero word modulus.
    fn new(p: u64) -> Self {
        Self {
            p,
            reciprocal: ((1u128 << 64) / u128::from(p)) as u64,
        }
    }

    /// Reduce a word with the precomputed reciprocal, correcting the approximate quotient by at most one.
    #[inline]
    fn reduce(self, x: u64) -> u64 {
        // The reciprocal rounds down, so q is exact or one too small.
        let q = ((u128::from(x) * u128::from(self.reciprocal)) >> 64) as u64;
        let r = x - q * self.p;
        if r >= self.p { r - self.p } else { r }
    }
}

struct PrimeLu {
    p: u64,
    word: WordMod,
    // Negated strict L and U entries for substitution by multiply-add.
    lu: Vec<u32>,
    order: Vec<usize>,
    diagonal_inv: Vec<u64>,
    det: u64,
    crt_inv: u64,
}

impl PrimeLu {
    /// Factor the integer matrix modulo one good prime and retain the permutation and determinant residue.
    fn new(a: &[i64], n: usize, p: u64, modulus: &Integer) -> Option<Self> {
        let word = WordMod::new(p);
        let mut work: Vec<u64> = a
            .iter()
            .map(|&x| {
                let r = word.reduce(x.unsigned_abs());
                if x < 0 && r != 0 { p - r } else { r }
            })
            .collect();
        let mut order: Vec<_> = (0..n).collect();
        let mut diagonal_inv = Vec::with_capacity(n);
        let mut det = 1;
        for k in 0..n {
            let i = (k..n).find(|&i| word.reduce(work[i * n + k]) != 0)?;
            if i != k {
                for j in 0..n {
                    work.swap(k * n + j, i * n + j);
                }
                order.swap(i, k);
                det = p - det;
            }
            let (top, bottom) = work.split_at_mut((k + 1) * n);
            let pivot = &mut top[k * n..];
            for x in &mut pivot[k..] {
                *x = word.reduce(*x);
            }
            let inv = inverse(pivot[k], p);
            diagonal_inv.push(inv);
            det = word.reduce(det * pivot[k]);
            for row in bottom.chunks_exact_mut(n) {
                let negative = word.reduce((p - word.reduce(row[k])) * inv);
                row[k] = negative;
                for (x, y) in row[k + 1..].iter_mut().zip(&pivot[k + 1..]) {
                    *x += negative * y;
                }
            }
            for x in &mut pivot[k + 1..] {
                *x = p - *x;
            }
        }
        let crt_inv = inverse(modulus.mod_u(p as u32).into(), p);
        Some(Self {
            p,
            word,
            lu: work.into_iter().map(|x| x as u32).collect(),
            order,
            diagonal_inv,
            det,
            crt_inv,
        })
    }

    /// Apply the signed adjugate modulo this factor's prime to one probe, writing into the supplied buffer.
    fn adjugate_column(&self, b: &[u32], x: &mut [u64]) {
        let n = b.len();
        for i in 0..n {
            let row = &self.lu[i * n..(i + 1) * n];
            let mut sum = u64::from(b[self.order[i]]);
            for (&l, &v) in row[..i].iter().zip(&x[..i]) {
                sum += u64::from(l) * v;
            }
            x[i] = self.word.reduce(sum);
        }
        for i in (0..n).rev() {
            let row = &self.lu[i * n..(i + 1) * n];
            let mut sum = x[i];
            for (&u, &v) in row[i + 1..].iter().zip(&x[i + 1..]) {
                sum += u64::from(u) * v;
            }
            x[i] = self
                .word
                .reduce(self.word.reduce(sum) * self.diagonal_inv[i]);
        }
        for v in x {
            *v = self.word.reduce(*v * self.det);
        }
    }

    /// Incorporate one determinant residue in the running Chinese-remainder reconstruction.
    ///
    /// [FLINT, *A multimodular determinant*, Hadamard bound and signed CRT](https://flintlib.org/doc/tutorials/getting-started/multimodular.html).
    fn extend(&self, x: &mut Integer, residue: u64, modulus: &Integer) {
        let delta = residue + self.p - u64::from(x.mod_u(self.p as u32));
        let digit = self.word.reduce(delta * self.crt_inv);
        *x += modulus * (digit as u32);
    }
}

pub(crate) struct CrtFactors {
    factors: Vec<(PrimeLu, Integer)>,
    modulus: Integer,
    probe_bits: u32,
    n: usize,
    pub(crate) determinant_abs: Integer,
}

impl CrtFactors {
    /// Collect prime factors until signed reconstruction is unique under the Hadamard bound; return None for the fallback path.
    ///
    /// [FLINT, *A multimodular determinant*, Hadamard bound and signed CRT](https://flintlib.org/doc/tutorials/getting-started/multimodular.html).
    pub(crate) fn new(a: &Matrix<Integer>) -> Option<Self> {
        let n = a.rows();
        if !(8..=64).contains(&n) {
            return None;
        }
        let bits = a.data().iter().map(Integer::significant_bits).max()?;
        if bits > 40 {
            return None;
        }
        let entries: Vec<_> = a.data().iter().map(|x| x.to_i64().unwrap()).collect();
        let probe_bits = bits.clamp(1, 16);
        // Each determinant for Cramer's rule obeys the row-norm Hadamard
        // bound, including replacement of any one column by a probe.
        let bound = entries
            .chunks_exact(n)
            .map(|row| {
                row.iter()
                    .map(|x| 64 - x.unsigned_abs().leading_zeros())
                    .max()
                    .unwrap()
                    .max(probe_bits)
            })
            .sum::<u32>()
            + ((n as u32) * (n.next_power_of_two().ilog2())).div_ceil(2);
        let mut modulus = Integer::from(1);
        let mut det = Integer::from(0);
        let mut factors = Vec::new();
        let mut skipped = 0;
        for &prime in &PRIMES {
            let Some(lu) = PrimeLu::new(&entries, n, prime.into(), &modulus) else {
                skipped += 1;
                if skipped == 3 {
                    return None;
                }
                continue;
            };
            lu.extend(&mut det, lu.det, &modulus);
            factors.push((lu, modulus.clone()));
            modulus *= prime;
            if modulus.significant_bits() > bound + 1 {
                if (&det << 1u32).complete() > modulus {
                    det -= &modulus;
                }
                // Precompute CRT basis M_i = M/p_i and its inverse modulo p_i.
                for (lu, m) in &mut factors {
                    *m = (&modulus / (lu.p as u32)).complete();
                    lu.crt_inv = inverse(m.mod_u(lu.p as u32).into(), lu.p);
                }
                return Some(Self {
                    factors,
                    modulus,
                    n,
                    probe_bits,
                    determinant_abs: det.abs(),
                });
            }
        }
        None
    }

    /// Reconstruct signed adjugate-vector products for a block of bounded random columns by CRT.
    ///
    /// [FLINT, *A multimodular determinant*, Hadamard bound and signed CRT](https://flintlib.org/doc/tutorials/getting-started/multimodular.html).
    pub(crate) fn probes(&self, width: usize, rng: &mut RandState<'_>) -> Matrix<Integer> {
        let mut out: Matrix<Integer> = Matrix::zero(self.n, width);
        let half = (&self.modulus >> 1u32).complete();
        let mut x = vec![0; self.n];
        for j in 0..width {
            let b: Vec<_> = (0..self.n).map(|_| rng.bits(self.probe_bits)).collect();
            for (lu, m) in &self.factors {
                lu.adjugate_column(&b, &mut x);
                for (i, &v) in x.iter().enumerate() {
                    let digit = lu.word.reduce(v * lu.crt_inv) as u32;
                    out[(i, j)] += m * digit;
                }
            }
            for i in 0..self.n {
                out[(i, j)].modulo_mut(&self.modulus);
                if out[(i, j)] > half {
                    out[(i, j)] -= &self.modulus;
                }
            }
        }
        out
    }
}

/// Unit tests for projection crt.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::det_bareiss;

    /// Check the signed adjugate identity after a pivot swap and a prime dividing the determinant.
    #[test]
    fn signed_adjugate_with_pivot_swaps_and_bad_prime() {
        let n = 8;
        let mut a = Matrix::identity(n);
        a[(0, 0)] = PRIMES[0].into();
        a[(1, 1)] = (-(1i64 << 38) + 17).into();
        for i in 0..n - 1 {
            a[(i, i + 1)] = Integer::from(1234567 * (i + 1));
        }
        a.swap_rows(2, 7);
        let f = CrtFactors::new(&a).unwrap();
        let det = det_bareiss(&a);
        assert_eq!(f.determinant_abs, det.clone().abs());
        let mut rng = RandState::new();
        let mut replay = rng.clone();
        let x = f.probes(3, &mut rng);
        let mut expected = Matrix::zero(n, 3);
        for j in 0..3 {
            for i in 0..n {
                expected[(i, j)] = (&det * replay.bits(f.probe_bits)).complete();
            }
        }
        assert_eq!(a.mul(&x), expected);
    }

    /// Force three modular failures and verify the exact backup result.
    #[test]
    fn three_bad_primes_use_exact_backup() {
        let mut a = Matrix::identity(8);
        for i in 0..3 {
            a[(i, i)] = PRIMES[i].into();
        }
        assert!(CrtFactors::new(&a).is_none());
        let mut rng = RandState::new();
        assert_eq!(
            crate::projection_hnf::row_hnf_projection(&a, &mut rng, 8).h,
            a
        );
    }

    /// Compare reciprocal reduction with machine remainder near modulus and word boundaries.
    #[test]
    fn reciprocal_reduction_at_word_boundaries() {
        for &prime in &PRIMES {
            let p = u64::from(prime);
            let word = WordMod::new(p);
            for x in [
                0,
                p - 1,
                p,
                p + 1,
                p * p - 1,
                64 * p * p,
                u64::MAX - 1,
                u64::MAX,
            ] {
                assert_eq!(word.reduce(x), x % p);
            }
        }
    }
}
