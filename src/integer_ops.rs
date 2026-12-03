//! Signed Bézout transformations and Euclidean division for integer normal forms.

// src/integer_ops.rs

use rug::{ops::DivRounding, Complete, Integer};

/// Returns (g, s, t, u, v) where:
///
/// g = gcd(a, b) >= 0
/// s*a + t*b = g
/// `[[s, t], [u, v]] * [a, b]^T = [g, 0]^T`
/// `det [[s,t],[u,v]] = 1`
///
/// u = -b/g
/// v =  a/g
///
/// [Knuth, *The Art of Computer Programming*, vol. 2, §4.5.2, extended Euclidean algorithm](https://www-cs.stanford.edu/~knuth/taocp.html).
pub fn bezout_2x2(a: &Integer, b: &Integer) -> (Integer, Integer, Integer, Integer, Integer) {
    if a == &0 && b == &0 {
        return (
            0.into(),
            1.into(),
            0.into(),
            0.into(),
            1.into(),
        );
    }

    let (mut g, mut s, mut t) = Integer::extended_gcd_ref(a, b).complete();

    if g < 0 {
        g = (-g).into();
        s = (-s).into();
        t = (-t).into();
    }

    let u: Integer = (-(b / &g).complete()).into();
    let v: Integer = (a / &g).into();

    (g, s, t, u, v)
}

/// Return `floor(num / den)` for positive denominator `den`.
///
/// Uses Rug's floor division to give the Euclidean residue condition
/// Euclidean floor division so that
///
/// ```text
/// num - floor(num/den) * den ∈ [0, den)
/// ```
///
/// when `den > 0`.
pub fn floor_div_pos(num: &Integer, den: &Integer) -> Integer {
    assert!(*den > 0);

    num.clone().div_floor(den)
}

/// Unit tests for integer ops.
#[cfg(test)]
mod tests {
    use super::*;
    use rug::{Complete, Integer};

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Compute the determinant of a two-by-two Bézout transformation in the test oracle.
    fn det(a: &Integer, b: &Integer, c: &Integer, d: &Integer) -> Integer {
        (a * d).complete() - (b * c).complete()
    }

    /// Verify the Bézout image and unit determinant for positive inputs.
    #[test]
    fn bezout_2x2_basic_positive() {
        let (g, s, t, u, v) = bezout_2x2(&z(30), &z(18));

        assert_eq!(g, z(6));
        assert_eq!((&s * z(30) + &t * z(18)), g);
        assert_eq!((&u * z(30) + &v * z(18)), z(0));
        assert_eq!(det(&s, &t, &u, &v).abs(), z(1));
    }

    /// Check the sign convention for a negative input coefficient.
    #[test]
    fn bezout_2x2_handles_negative_entries() {
        let (g, s, t, u, v) = bezout_2x2(&z(-42), &z(30));

        assert_eq!(g, z(6));
        assert_eq!((&s * z(-42) + &t * z(30)), g);
        assert_eq!((&u * z(-42) + &v * z(30)), z(0));
        assert_eq!(det(&s, &t, &u, &v).abs(), z(1));
    }

    /// Clear a pair with a zero leading coefficient by a unimodular operation.
    #[test]
    fn bezout_2x2_handles_zero_first() {
        let (g, s, t, u, v) = bezout_2x2(&z(0), &z(25));

        assert_eq!(g, z(25));
        assert_eq!((&s * z(0) + &t * z(25)), g);
        assert_eq!((&u * z(0) + &v * z(25)), z(0));
        assert_eq!(det(&s, &t, &u, &v).abs(), z(1));
    }

    /// Preserve a primitive pivot when the second input is zero.
    #[test]
    fn bezout_2x2_handles_zero_second() {
        let (g, s, t, u, v) = bezout_2x2(&z(25), &z(0));

        assert_eq!(g, z(25));
        assert_eq!((&s * z(25) + &t * z(0)), g);
        assert_eq!((&u * z(25) + &v * z(0)), z(0));
        assert_eq!(det(&s, &t, &u, &v).abs(), z(1));
    }

    /// Use the identity transformation when both coefficients vanish.
    #[test]
    fn bezout_2x2_zero_zero_is_identity_convention() {
        let (g, s, t, u, v) = bezout_2x2(&z(0), &z(0));

        assert_eq!(g, z(0));
        assert_eq!((s, t, u, v), (z(1), z(0), z(0), z(1)));
    }

    /// Check Euclidean floor quotients on both sides of zero.
    #[test]
    fn floor_div_pos_handles_positive_and_negative_numerators() {
        assert_eq!(floor_div_pos(&z(17), &z(6)), z(2));
        assert_eq!(floor_div_pos(&z(12), &z(6)), z(2));
        assert_eq!(floor_div_pos(&z(0), &z(6)), z(0));
        assert_eq!(floor_div_pos(&z(-1), &z(6)), z(-1));
        assert_eq!(floor_div_pos(&z(-7), &z(6)), z(-2));
    }
}
