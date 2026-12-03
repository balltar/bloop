//! Time the general and reduced-core HNF drivers on seeded redundant generators.

use std::time::Instant;

use rug::Integer;

use zzmat::{
    general_hnf::row_hnf_general_simple,
    matrix::Matrix,
    pernet_stein::row_hnf_pernet_stein,
    unimodular::pseudo_random_unimodular,
};

/// Convert a small signed test coefficient to an arbitrary-precision integer.
fn z(x: i64) -> Integer {
    x.into()
}

/// Build the benchmark's rank-r echelon basis with n ambient columns.
fn make_hnf(r: usize, n: usize) -> Matrix<Integer> {
    let mut h = Matrix::zero(r, n);

    for i in 0..r {
        h[(i, i)] = Integer::from((i as i64) + 2);

        for j in (i + 1)..n {
            h[(i, j)] = Integer::from(((3 * i + 5 * j) as i64 % 11) - 5);
        }
    }

    h
}

/// Generate a seeded example with redundant generators by mixing rows of the initial echelon matrix.
fn make_case(r: usize, n: usize, extra: usize, seed: u64) -> Matrix<Integer> {
    let h = make_hnf(r, n);

    let mut coeff_data = Vec::new();

    for i in 0..extra {
        for j in 0..r {
            coeff_data.push(z(((seed as i64 + i as i64 - 2 * j as i64) % 9) - 4));
        }
    }

    let coeffs = Matrix::from_vec(extra, r, coeff_data);
    let redundant = coeffs.mul(&h);
    let generators = Matrix::vcat(&h, &redundant);

    let u = pseudo_random_unimodular(generators.rows(), 100, seed);
    u.mul(&generators)
}

/// Time both HNF drivers on the same generated matrices and verify agreement.
fn main() {
    let cases = [
        (4, 8, 4),
        (8, 16, 8),
        (12, 24, 12),
    ];

    for (r, n, extra) in cases {
        let a = make_case(r, n, extra, 12345 + r as u64);

        let t0 = Instant::now();
        let h_general = row_hnf_general_simple(&a);
        let dt_general = t0.elapsed();

        let t1 = Instant::now();
        let h_ps = row_hnf_pernet_stein(&a).unwrap();
        let dt_ps = t1.elapsed();

        assert_eq!(h_general, h_ps);

        println!(
            "r={r:2}, n={n:2}, extra={extra:2}: general={:?}, pernet_stein={:?}",
            dt_general,
            dt_ps,
        );
    }
}
