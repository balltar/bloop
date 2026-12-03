//! Certified Las Vegas row HNF by certified intersections of congruence kernels.
//! See `docs/PROJECTION-HNF.md` for the original construction and `docs/HNF-PUSH.md` for the default dispatch.
//!
//! Random-projection precedent: [Pauderis and Storjohann, *Computing the Invariant Structure of Integer Matrices*](https://cs.uwaterloo.ca/~astorjoh/issac80-pauderis.pdf); this crate uses an exact lattice-index certificate.
use crate::full_rank_square_hnf::row_hnf_modular_square_full_rank;
use crate::hnf_ops::reduce_above_pivot;
use crate::matrix::Matrix;
use crate::solve::FractionFreeLu;
use rug::{Complete, Integer, rand::RandState};

/// Row HNF for a nonsingular square integer matrix, with trial diagnostics.
pub struct ProjectionResult {
    /// Canonical row Hermite basis of the input lattice.
    pub h: Matrix<Integer>,
    /// Columns examined, including probes which gave no index increase.
    pub probes_used: usize,
    /// True if the probe budget ran out and the modular square kernel finished the calculation.
    pub used_fallback: bool,
}

/// Basis of the integer rows x with x*w = 0 modulo d, and its index.
/// Suffix gcds give the successive pivot moduli. The residual is always
/// divisible by the gcd of the current suffix.
fn congruence_basis(w: &[Integer], d: &Integer) -> (Matrix<Integer>, Integer) {
    let n = w.len();
    let mut h = Matrix::zero(n, n);
    let mut suffix = d.clone();
    let mut corrections = vec![Integer::from(0); n];
    let mut suffix_gcd = vec![Integer::from(1); n];
    for j in (0..n).rev() {
        if suffix == 1 {
            h[(j, j)] = Integer::from(1);
            continue;
        }
        let (g, s, _) = w[j].extended_gcd_ref(&suffix).complete();
        h[(j, j)] = (&suffix / &g).complete();
        suffix = g;
        suffix_gcd[j] = suffix.clone();
        corrections[j] = -s;
    }
    for i in 0..n {
        let mut residual = (&h[(i, i)] * &w[i]).complete();
        for j in i + 1..n {
            if h[(j, j)] == 1 {
                continue;
            }
            let mut x = (&residual / &suffix_gcd[j]).complete();
            x *= &corrections[j];
            x.modulo_mut(&h[(j, j)]);
            if j + 1 < n {
                residual += &x * &w[j];
            }
            h[(i, j)] = x;
        }
    }
    (h, (d / &suffix).complete())
}

// Both inputs are upper triangular. While updating row i, every source
// row below i still contains its original entries.
/// Replace H by the normalized row HNF of its upper triangular product K H.
fn compose(k: &Matrix<Integer>, h: &mut Matrix<Integer>) {
    let n = h.rows();
    for i in 0..n {
        let (top, bottom) = h.data_mut().split_at_mut((i + 1) * n);
        let row = &mut top[i * n..];
        if k[(i, i)] != 1 {
            for x in &mut row[i..] {
                *x *= &k[(i, i)];
            }
        }
        for (offset, source) in bottom.chunks_exact(n).enumerate() {
            let j = i + 1 + offset;
            let coeff = &k[(i, j)];
            if coeff == &0 {
                continue;
            }
            for (x, y) in row[j..].iter_mut().zip(&source[j..]) {
                if y != &0 {
                    *x += coeff * y;
                }
            }
        }
    }
    for j in 0..n {
        if h[(j, j)] != 1 {
            reduce_above_pivot(h, j, j);
        }
    }
}

/// Compute certified square HNF using up to `width` probes, one at a time.
/// Reuse the exact factors and return the modular HNF if the budget runs out.
///
/// Projection precedent: [Pauderis and Storjohann, *Computing the Invariant Structure of Integer Matrices*](https://cs.uwaterloo.ca/~astorjoh/issac80-pauderis.pdf). The certificate used here is the exact lattice index.
pub fn row_hnf_projection(
    a: &Matrix<Integer>,
    rng: &mut RandState<'_>,
    width: usize,
) -> ProjectionResult {
    row_hnf_projection_batched(a, rng, width, 1)
        .expect("projection requires a nonsingular square matrix")
}

enum ProbeFactors {
    Modular(crate::projection_crt::CrtFactors),
    Bareiss(FractionFreeLu),
}

impl ProbeFactors {
    /// Prefer reusable word-prime factors and fall back to exact fraction-free factorization.
    ///
    /// [Bareiss, *Sylvester’s identity and multistep integer-preserving Gaussian elimination* (1968)](https://doi.org/10.1090/S0025-5718-1968-0226829-0); [FLINT, *A multimodular determinant*, Hadamard bound and signed CRT](https://flintlib.org/doc/tutorials/getting-started/multimodular.html).
    fn new(a: &Matrix<Integer>) -> Option<Self> {
        #[cfg(feature = "bench-profile")]
        let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Determinants);
        if let Some(factors) = crate::projection_crt::CrtFactors::new(a) {
            return Some(Self::Modular(factors));
        }
        FractionFreeLu::factor(a).map(Self::Bareiss)
    }

    /// Borrow the exact positive lattice index shared across the projection solves.
    fn determinant_abs(&self) -> &Integer {
        match self {
            Self::Modular(f) => &f.determinant_abs,
            Self::Bareiss(f) => &f.determinant_abs,
        }
    }

    /// Generate a block of integer character weights from the retained factors and caller RNG.
    fn probes(&self, n: usize, width: usize, rng: &mut RandState<'_>) -> Matrix<Integer> {
        #[cfg(feature = "bench-profile")]
        let _timer = crate::bench_profile::Timer::start(crate::bench_profile::Stage::Solve);
        match self {
            Self::Modular(f) => f.probes(width, rng),
            Self::Bareiss(f) => {
                let rhs = Matrix::from_vec(
                    n,
                    width,
                    (0..n * width)
                        .map(|_| Integer::random_bits(64, rng).into())
                        .collect(),
                );
                f.solve_scaled(&rhs)
            }
        }
    }
}

/// Return None for a singular square input. Solve at most `budget` probes,
/// in blocks of at most `batch`, reusing one exact factorization.
///
/// Projection precedent: [Pauderis and Storjohann, *Computing the Invariant Structure of Integer Matrices*](https://cs.uwaterloo.ca/~astorjoh/issac80-pauderis.pdf). The certificate used here is the exact lattice index.
pub fn row_hnf_projection_batched(
    a: &Matrix<Integer>,
    rng: &mut RandState<'_>,
    budget: usize,
    batch: usize,
) -> Option<ProjectionResult> {
    assert_eq!(a.cols(), a.rows());
    assert!(budget > 0 && batch > 0);
    // Positive scalar content commutes with HNF. Dense primitive inputs
    // usually finish the gcd scan within a few entries.
    let mut content = Integer::from(0);
    for x in a.data() {
        content.gcd_mut(x);
        if content == 1 {
            break;
        }
    }
    let mut primitive;
    let base = if content > 1 {
        primitive = a.clone();
        if content.is_power_of_two() {
            let shift = content.significant_bits() - 1;
            for x in primitive.data_mut() {
                *x >>= shift;
            }
        } else {
            for x in primitive.data_mut() {
                x.div_exact_mut(&content);
            }
        }
        &primitive
    } else {
        a
    };
    let factors = ProbeFactors::new(base)?;
    let n = a.rows();
    let d = factors.determinant_abs();
    let mut h: Matrix<Integer> = Matrix::identity(n);
    let mut index = Integer::from(1);
    let mut used = 0;
    while &index != d && used < budget {
        let width = batch.min(budget - used);
        let block = factors.probes(n, width, rng);
        for j in 0..width {
            let col = block.select_cols(&[j]);
            let (k, gain) = if index == 1 {
                congruence_basis(col.data(), d)
            } else {
                // The quotient of the current lattice by row(A) has order
                // d/index. This annihilates each remaining character, so
                // every weight is divisible by index.
                let remaining = d.div_exact_ref(&index).complete();
                let mut weights = h.mul(&col);
                for x in weights.data_mut() {
                    x.div_exact_mut(&index);
                    x.modulo_mut(&remaining);
                }
                congruence_basis(weights.data(), &remaining)
            };
            used += 1;
            if gain == 1 {
                continue;
            }
            if index == 1 {
                h = k;
            } else {
                compose(&k, &mut h);
            }
            index *= gain;
            if &index == d {
                break;
            }
        }
    }
    let used_fallback = &index != d;
    if used_fallback {
        h = row_hnf_modular_square_full_rank(base, d);
    }
    if content > 1 {
        for v in h.data_mut() {
            *v *= &content;
        }
    }
    Some(ProjectionResult {
        h,
        probes_used: used,
        used_fallback,
    })
}

/// Unit tests for projection hnf.
#[cfg(test)]
mod tests {
    use super::*;
    /// Require fallback for a single probe when the quotient has two independent invariant factors.
    #[test]
    fn two_nontrivial_invariants_require_more_than_one_projection() {
        let a = Matrix::from_vec(
            3,
            3,
            vec![1, 0, 0, 0, 3, 0, 0, 0, 3]
                .into_iter()
                .map(Integer::from)
                .collect(),
        );
        let mut rng = RandState::new();
        rng.seed(&101.into());
        let trial = row_hnf_projection(&a, &mut rng, 1);
        assert!(trial.used_fallback);
        assert_eq!(trial.h, a);
        let trial = row_hnf_projection(&a, &mut rng, 32);
        assert!(!trial.used_fallback);
        assert!(trial.probes_used >= 2);
        assert_eq!(trial.h, a);
    }

    /// Compare projections with exact insertion for all small nonsingular two-by-two matrices in the grid.
    #[test]
    fn all_small_nonsingular_matrices_match_exact_insertion() {
        let mut rng = RandState::new();
        for code in 0..625 {
            let entries = (0..4)
                .map(|j| Integer::from((code / 5i32.pow(j)) % 5 - 2))
                .collect();
            let a = Matrix::from_vec(2, 2, entries);
            if crate::solve::det_bareiss(&a) == 0 {
                continue;
            }
            let expected = crate::rank_deficient::add_rows_to_row_hnf(&a, 0);
            assert_eq!(row_hnf_projection(&a, &mut rng, 3).h, expected);
        }
    }
}

/// Regression tests for content normalization and singular projection dispatch.
#[cfg(test)]
mod dispatch_regressions {
    use super::*;

    /// Exercise content removal on a large odd scalar and fallback on a late singular pivot.
    #[test]
    fn large_odd_content_and_late_singular_pivot() {
        let mut a: Matrix<Integer> = Matrix::identity(16);
        a[(15, 15)] = 19.into();
        a[(15, 0)] = 11.into();
        let scalar = (Integer::from(1) << 72u32) + 1u32;
        for v in a.data_mut() {
            *v *= &scalar;
        }
        let expected = crate::rank_deficient::add_rows_to_row_hnf(&a, 0);
        let mut rng = RandState::new();
        assert_eq!(row_hnf_projection(&a, &mut rng, 8).h, expected);

        let mut singular: Matrix<Integer> = Matrix::identity(16);
        singular[(15, 15)] = 0.into();
        singular[(15, 0)] = 3.into();
        assert!(row_hnf_projection_batched(&singular, &mut rng, 2, 1).is_none());
        assert_eq!(
            crate::row_hnf(&singular),
            crate::rank_deficient::add_rows_to_row_hnf(&singular, 0)
        );
    }
}
