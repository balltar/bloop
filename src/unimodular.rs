//! Generate reproducible integer changes of basis using elementary operations.
//!
//! [Vigna, SplitMix64 reference implementation](https://prng.di.unimi.it/splitmix64.c).

use rug::Integer;

use crate::matrix::Matrix;

/// Deterministically generate a unimodular `n × n` integer matrix.
///
/// This is mainly a test utility. It starts from `I_n` and applies elementary
/// row operations:
///
/// - row swaps,
/// - row sign changes,
/// - row additions `R_i <- R_i + c R_j`.
///
/// Each operation is unimodular, so the final matrix is unimodular.
///
/// The generator is deterministic from `seed`, so failing tests are reproducible.
///
/// [Vigna, SplitMix64 reference implementation](https://prng.di.unimi.it/splitmix64.c).
pub fn pseudo_random_unimodular(n: usize, steps: usize, seed: u64) -> Matrix<Integer> {
    let mut u = Matrix::identity(n);
    let mut rng = SplitMix64::new(seed);

    if n <= 1 {
        return u;
    }

    for _ in 0..steps {
        let op = rng.next_u64() % 3;

        match op {
            0 => {
                let i = (rng.next_u64() as usize) % n;
                let mut j = (rng.next_u64() as usize) % n;
                if i == j {
                    j = (j + 1) % n;
                }
                u.swap_rows(i, j);
            }
            1 => {
                let i = (rng.next_u64() as usize) % n;
                u.scale_row(i, &Integer::from(-1));
            }
            _ => {
                let i = (rng.next_u64() as usize) % n;
                let mut j = (rng.next_u64() as usize) % n;
                if i == j {
                    j = (j + 1) % n;
                }

                let coeff_raw = (rng.next_u64() % 7) as i64 - 3;
                let coeff = if coeff_raw == 0 { 1 } else { coeff_raw };

                u.add_row_multiple(i, j, &Integer::from(coeff));
            }
        }
    }

    u
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initialize deterministic SplitMix64 state from the supplied seed.
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance the SplitMix64 state and return the mixed 64-bit output.
    ///
    /// [Vigna, SplitMix64 reference implementation](https://prng.di.unimi.it/splitmix64.c).
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

/// Unit tests for unimodular.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::det_bareiss;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Reproduce the same change of basis from the same generator seed.
    #[test]
    fn pseudo_random_unimodular_is_deterministic() {
        let a = pseudo_random_unimodular(4, 20, 12345);
        let b = pseudo_random_unimodular(4, 20, 12345);
        assert_eq!(a, b);
    }

    /// Verify that a generated change of basis has determinant of absolute value one.
    #[test]
    fn pseudo_random_unimodular_has_det_plus_or_minus_one() {
        let u = pseudo_random_unimodular(5, 50, 9876);
        let d = det_bareiss(&u);
        assert!(d == z(1) || d == z(-1));
    }

    /// Exercise the order-one generator without attempting a two-row operation.
    #[test]
    fn pseudo_random_unimodular_one_by_one() {
        let u = pseudo_random_unimodular(1, 100, 42);
        assert_eq!(u, Matrix::identity(1));
    }
}
