//! Check Smith factors by determinantal divisors and certify both change-of-basis matrices.

use rug::Integer;
use zzmat::{
    matrix::Matrix, smith_invariants, solve::det_bareiss, unimodular::pseudo_random_unimodular,
};

/// Verify sign normalization, a diagonal divisibility obstruction, and rank-zero conventions.
#[test]
fn diagonal_obstructions_signs_and_empty_shapes() {
    for (m, n) in [(0, 0), (0, 7), (4, 0), (3, 5)] {
        assert!(smith_invariants(&Matrix::zero(m, n)).is_empty());
    }
    for (m, n, entries, expected) in [
        (2, 2, vec![6, 0, 0, 10], vec![2, 30]),
        (3, 3, vec![0, 0, 0, 0, -6, 0, 0, 0, 10], vec![2, 30]),
        (1, 4, vec![0, -18, 0, 30], vec![6]),
        (4, 1, vec![0, -18, 0, 30], vec![6]),
        (1, 1, vec![-1], vec![1]),
    ] {
        let a = Matrix::from_vec(m, n, entries.into_iter().map(Integer::from).collect());
        assert_eq!(smith_invariants(&a), expected);
    }
}

/// Recover prescribed factors and verify both multipliers after independent unimodular scrambles.
#[test]
fn scrambled_known_diagonals() {
    let big: Integer = (Integer::from(1) << 150u32) + 1;
    let chains: Vec<Vec<Integer>> = vec![
        vec![],
        vec![1.into()],
        vec![6.into(), 6.into()],
        vec![
            1.into(),
            2.into(),
            6.into(),
            30.into(),
            210.into(),
            2310.into(),
        ],
        vec![big.clone(), big * 13],
    ];
    for factors in chains {
        for (m, n) in [(6, 6), (9, 6), (6, 9)] {
            let mut d = Matrix::zero(m, n);
            for (i, x) in factors.iter().enumerate() {
                d[(i, i)] = x.clone();
            }
            for seed in 1..=12 {
                let u = pseudo_random_unimodular(m, 8 * m, seed);
                let v = pseudo_random_unimodular(n, 8 * n, seed + 971);
                let a = u.mul(&d).mul(&v);
                check_witness(&a);
                assert_eq!(smith_invariants(&a), factors, "shape {m}x{n} seed {seed}");
            }
        }
    }
}

// Delta_k is the gcd of all k-row, k-column minors. Its successive ratios
// recover the invariant factors independently of Smith reduction.
/// Compare products of the leading Smith factors with gcds of all minors of the corresponding orders.
fn check_minors(a: &Matrix<Integer>) {
    check_witness(a);
    let factors = smith_invariants(a);
    assert!(factors.iter().all(|x| x > &0));
    assert!(factors.windows(2).all(|d| d[1].is_divisible(&d[0])));
    assert!(factors.len() <= a.rows().min(a.cols()));
    let mut product = Integer::from(1);
    for k in 1..=a.rows().min(a.cols()) {
        product *= factors.get(k - 1).cloned().unwrap_or_default();
        let subsets = |n: usize| {
            (0..1usize << n)
                .filter(|s| s.count_ones() as usize == k)
                .map(|s| (0..n).filter(|i| s & (1 << i) != 0).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let mut gcd = Integer::new();
        for rows in subsets(a.rows()) {
            for cols in subsets(a.cols()) {
                gcd.gcd_mut(&det_bareiss(&a.select_rows(&rows).select_cols(&cols)));
            }
        }
        assert_eq!(product, gcd, "minor size {k}, input {a:?}");
    }
}

/// Compare Smith factors against determinantal divisors on an exhaustive grid and on seeded larger minors.
#[test]
fn determinantal_divisors() {
    for code in 0..729 {
        let a = Matrix::from_vec(
            2,
            3,
            (0..6)
                .map(|i| Integer::from((code / 3i32.pow(i)) % 3 - 1))
                .collect(),
        );
        check_minors(&a);
        check_minors(&a.transpose());
    }
    let mut state = 531u64;
    for _ in 0..100 {
        let a = Matrix::from_vec(
            3,
            4,
            (0..12)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    Integer::from(((state >> 32) % 31) as i32 - 15)
                })
                .collect(),
        );
        check_minors(&a);
    }
}

/// Verify both transformation determinants, the full rectangular diagonal and the exact product.
fn check_witness(a: &Matrix<Integer>) {
    let cert = zzmat::smith_decomposition(a);
    assert_eq!(cert.u.rows(), a.rows());
    assert_eq!(cert.u.cols(), a.rows());
    assert_eq!(cert.v.rows(), a.cols());
    assert_eq!(cert.v.cols(), a.cols());
    assert_eq!(det_bareiss(&cert.u).abs(), 1);
    assert_eq!(det_bareiss(&cert.v).abs(), 1);
    assert_eq!(cert.u.mul(a).mul(&cert.v), cert.d);
    let mut expected = Matrix::zero(a.rows(), a.cols());
    for (i, d) in smith_invariants(a).into_iter().enumerate() {
        expected[(i, i)] = d;
    }
    assert_eq!(cert.d, expected);
}

/// Check both identity-sized witnesses for empty shapes and the correction of diag(6,10).
#[test]
fn witnesses_for_empty_shapes_and_obstructions() {
    for (m, n) in [(0, 0), (0, 4), (5, 0), (4, 6)] {
        check_witness(&Matrix::zero(m, n));
    }
    check_witness(&Matrix::from_vec(
        2,
        2,
        [6, 0, 0, 10].map(Integer::from).to_vec(),
    ));
}

/// A unit pivot away from the leading diagonal splits off even when a nonunit precedes it.
#[test]
fn interior_unit_pivot_and_its_transpose() {
    let a = Matrix::from_vec(
        4,
        6,
        [
            0, 2, 0, 1, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 6, 0, 6, 0, 0, 0, 0, 0, 0,
        ]
        .map(Integer::from)
        .to_vec(),
    );
    check_minors(&a);
    check_minors(&a.transpose());
}

/// Exercise augmented HNF on a singular square with a large invariant factor.
#[test]
fn augmented_hnf_preserves_singular_witness() {
    let mut d = Matrix::zero(12, 12);
    let large = (Integer::from(1) << 130u32) * 6;
    let chain: Vec<Integer> = vec![1.into(), 1.into(), 2.into(), 6.into(), large];
    for (i, x) in chain.iter().enumerate() {
        d[(i, i)] = x.clone();
    }
    let a = pseudo_random_unimodular(12, 60, 27)
        .mul(&d)
        .mul(&pseudo_random_unimodular(12, 60, 901));
    assert_eq!(smith_invariants(&a), chain);
    check_witness(&a);
}

/// Flip a single coefficient bit, including changes invisible to the matrix product on the kernel.
#[test]
fn independently_rejects_corrupted_certificates() {
    let mut a = Matrix::zero(3, 4);
    a[(0, 0)] = 2.into();
    let cert = zzmat::smith_decomposition(&a);
    assert!(cert.verifies(&a));
    let mut bad = cert.clone();
    bad.d[(0, 0)] ^= 1;
    assert!(!bad.verifies(&a));
    let mut bad = cert.clone();
    bad.u[(2, 2)] ^= 1;
    assert_eq!(bad.u.mul(&a).mul(&bad.v), bad.d);
    assert!(!bad.verifies(&a));
    let mut bad = cert.clone();
    bad.v[(3, 3)] ^= 1;
    assert!(!bad.verifies(&a));
    let mut bad = cert;
    bad.v = Matrix::identity(3);
    assert!(!bad.verifies(&a));
    for pair in [[6, 10], [-2, 6], [0, 2]] {
        let mut d = Matrix::zero(2, 2);
        d[(0, 0)] = pair[0].into();
        d[(1, 1)] = pair[1].into();
        let bad = zzmat::SmithDecomposition {
            u: Matrix::identity(2),
            v: Matrix::identity(2),
            d: d.clone(),
        };
        assert!(!bad.verifies(&d));
    }
    for (m, n) in [(0, 0), (0, 4), (3, 0)] {
        let a = Matrix::zero(m, n);
        assert!(zzmat::smith_decomposition(&a).verifies(&a));
    }
}

/// Compare the public local-factor dispatch with a known chain after nontrivial left and right changes.
#[test]
fn public_prime_power_path_and_rough_determinant_fallback() {
    for last in [30, 30 * 37, 0] {
        let factors = [1, 1, 2, 2, 6, 6, 30, last];
        let mut d = Matrix::zero(8, 8);
        for (i, &x) in factors.iter().enumerate() {
            d[(i, i)] = x.into();
        }
        let u = pseudo_random_unimodular(8, 24, 458);
        let v = pseudo_random_unimodular(8, 24, 794);
        let a = u.mul(&d).mul(&v);
        assert_eq!(
            smith_invariants(&a),
            factors.into_iter().filter(|&x| x != 0).collect::<Vec<_>>()
        );
        assert!(zzmat::smith_decomposition(&a).verifies(&a));
    }
}
