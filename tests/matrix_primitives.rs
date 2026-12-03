//! Independent small examples for arithmetic wrappers and their row/column conventions.
use rug::Integer;
use zzmat::{
    matrix::{Matrix, Ring},
    modular_matrix::ModMatrix,
};

/// Build a two-by-two integer matrix from row-major coefficients.
fn square(xs: [i64; 4]) -> Matrix<Integer> {
    Matrix::from_vec(2, 2, xs.map(Integer::from).to_vec())
}

/// Compare the left and right two-row/column operations against hand-computed products.
#[test]
fn elementary_left_and_right_operations() {
    let a = square([2, -3, 5, 7]);
    let [p, q, r, s] = [1, 2, -1, -1].map(Integer::from);
    let mut b = a.clone();
    b.apply_row_2x2(0, 1, &p, &q, &r, &s);
    assert_eq!(b, square([12, 11, -7, -4]));
    let mut b = a.clone();
    b.apply_col_2x2(0, 1, &p, &q, &r, &s);
    assert_eq!(b, square([5, 7, -2, 3]));
    let mut b = a.clone();
    b.add_col_multiple(1, 0, &Integer::from(-2));
    assert_eq!(b, square([2, -7, 5, -3]));
    b.scale_col_range(0, &Integer::from(0), 1, 1);
    assert_eq!(b.row_range(1, 0, 2), [5, -3]);
    b.scale_col(1, &Integer::from(-1));
    assert_eq!(b, square([2, 7, 5, 3]));
    assert!(b.row_range(0, 2, 2).is_empty());
    assert_eq!(<Integer as Ring>::sub(&p, &r), 2);
    assert_eq!(<Integer as Ring>::neg(&q), -2);
}

/// Signed residues, modulus one, empty intervals and untouched sentinels.
#[test]
fn residue_boundaries() {
    let mut a = square([-7, 12, -10, -1]);
    let m = Integer::from(5);
    a.reduce_mod_col_range(0, &m, 0, 0);
    assert_eq!(a, square([-7, 12, -10, -1]));
    a.reduce_mod_col(1, &m);
    assert_eq!(a, square([-7, 2, -10, 4]));
    a.reduce_mod_row(0, &m);
    assert_eq!(a, square([3, 2, -10, 4]));
    a.reduce_mod(&Integer::from(1));
    assert_eq!(a, square([0; 4]));
}

/// Exercise word-modulus and large-modulus construction, metadata and empty shapes.
#[test]
fn modular_constructor_conventions() {
    let p = 4_294_967_311;
    let a = ModMatrix::from_integer_matrix_mod_p(&square([-1, 0, 8, -9]), p);
    assert_eq!((a.rows(), a.cols(), a.modulus()), (2, 2, p));
    assert_eq!(a[(0, 0)], p - 1);
    assert_eq!(a[(1, 1)], p - 9);
    let b = ModMatrix::from_vec(2, 2, 7, vec![0, 7, 8, 16]);
    assert_eq!((b[(0, 1)], b[(1, 0)], b[(1, 1)]), (0, 1, 2));
    let b = ModMatrix::from_vec(0, 3, 7, vec![]);
    assert_eq!((b.rows(), b.cols(), b.rank()), (0, 3, 0));
}
