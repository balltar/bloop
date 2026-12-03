//! Word-prime echelon forms and pivot indices for certifying nonsingular integer minors.

use std::ops::{Index, IndexMut};

use rug::Integer;

use crate::matrix::Matrix;

/// Dense row-major matrix over `Z/pZ`, with entries stored as `u64`.
///
/// This is for fast rank-profile discovery, not exact arithmetic.
/// The modulus is expected to be a prime fitting in `u64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModMatrix {
    rows: usize,
    cols: usize,
    modulus: u64,
    data: Vec<u64>,
}

impl ModMatrix {
    /// Consume exactly `rows * cols` entries in row-major order; panics on a length mismatch.
    pub fn from_vec(rows: usize, cols: usize, modulus: u64, data: Vec<u64>) -> Self {
        assert!(modulus >= 2);
        assert_eq!(rows * cols, data.len());

        let data = data.into_iter().map(|x| x % modulus).collect();

        Self {
            rows,
            cols,
            modulus,
            data,
        }
    }

    /// Reduce an integer matrix modulo the word-size prime `p`.
    pub fn from_integer_matrix_mod_p(a: &Matrix<Integer>, p: u64) -> Self {
        assert!(p >= 2);

        if let Ok(small) = u32::try_from(p) {
            let data = a.data().iter().map(|x| u64::from(x.mod_u(small))).collect();
            return Self { rows: a.rows(), cols: a.cols(), modulus: p, data };
        }
        let modulus = Integer::from(p);
        let mut data = Vec::with_capacity(a.rows() * a.cols());

        for i in 0..a.rows() {
            for j in 0..a.cols() {
                let r = a[(i, j)].clone().modulo(&modulus);
                data.push(r.to_u64().expect("residue should fit in u64"));
            }
        }

        Self::from_vec(a.rows(), a.cols(), p, data)
    }

    /// Return the row count, including rows of a zero-column matrix.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Return the column count, including columns of a zero-row matrix.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Return the modulus used to represent the entries.
    pub fn modulus(&self) -> u64 {
        self.modulus
    }

    /// Returns the pivot columns in the order found by left-to-right Gaussian
    /// elimination. If `p` is prime, every nonzero pivot is invertible.
    pub fn row_echelon(&mut self) -> Vec<usize> {
        self.row_echelon_info().pivot_cols
    }

    /// Rank over `Z/pZ`, assuming `p` is prime.
    pub fn rank(&self) -> usize {
        let mut tmp = self.clone();
        tmp.row_echelon().len()
    }

    /// Translate a valid row and column to a checked row-major offset.
    fn offset(&self, i: usize, j: usize) -> usize {
        assert!(i < self.rows);
        assert!(j < self.cols);
        i * self.cols + j
    }

    /// Find the first nonzero entry at or below the starting row, returning its row index.
    fn find_nonzero_in_col(&self, col: usize, start_row: usize) -> Option<usize> {
        assert!(col < self.cols);
        assert!(start_row <= self.rows);

        (start_row..self.rows).find(|&i| self[(i, col)] != 0)
    }

    /// Exchange the two rows.
    fn swap_rows(&mut self, r1: usize, r2: usize) {
        if r1 == r2 {
            return;
        }

        for j in 0..self.cols {
            let a = self.offset(r1, j);
            let b = self.offset(r2, j);
            self.data.swap(a, b);
        }
    }

    /// Multiply the specified rows by the supplied coefficient within the specified half-open interval.
    fn scale_row_range(&mut self, row: usize, scalar: u64, start_col: usize, end_col: usize) {
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        for j in start_col..end_col {
            self[(row, j)] = mul_mod_u64(self[(row, j)], scalar, self.modulus);
        }
    }

    /// Add the specified multiple of a source row to the target over the selected column interval, reducing modulo the matrix modulus.
    fn add_row_multiple_range(
        &mut self,
        target: usize,
        source: usize,
        coeff: u64,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(target < self.rows);
        assert!(source < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        if coeff == 0 {
            return;
        }

        for j in start_col..end_col {
            let delta = mul_mod_u64(coeff, self[(source, j)], self.modulus);
            self[(target, j)] = add_mod_u64(self[(target, j)], delta, self.modulus);
        }
    }

    /// Compute row echelon form in-place and return both pivot rows and pivot columns.
    ///
    /// `pivot_rows[k]` is the original row index used for the `k`-th pivot.
    /// `pivot_cols[k]` is the corresponding pivot column.
    ///
    /// This is useful when we need a square nonsingular submatrix of the original
    /// integer matrix: if row `i` and column `j` are paired as pivots modulo `p`,
    /// then the selected pivot rows and pivot columns form a nonsingular minor
    /// modulo `p`, hence a nonsingular integer minor.
    pub fn row_echelon_info(&mut self) -> ModEchelonInfo {
        let mut pivot_row = 0;
        let mut pivot_rows = Vec::new();
        let mut pivot_cols = Vec::new();

        let mut row_perm: Vec<usize> = (0..self.rows).collect();

        for col in 0..self.cols {
            if pivot_row >= self.rows {
                break;
            }

            let Some(pivot) = self.find_nonzero_in_col(col, pivot_row) else {
                continue;
            };

            self.swap_rows(pivot_row, pivot);
            row_perm.swap(pivot_row, pivot);

            let inv = inv_mod_u64(self[(pivot_row, col)], self.modulus)
                .expect("nonzero pivot should be invertible modulo prime");

            self.scale_row_range(pivot_row, inv, col, self.cols);

            for i in (pivot_row + 1)..self.rows {
                let factor = self[(i, col)];
                if factor == 0 {
                    continue;
                }

                let neg_factor = self.modulus - factor;
                self.add_row_multiple_range(i, pivot_row, neg_factor, col, self.cols);
            }

            pivot_rows.push(row_perm[pivot_row]);
            pivot_cols.push(col);

            pivot_row += 1;
        }

        ModEchelonInfo {
            rank: pivot_cols.len(),
            pivot_rows,
            pivot_cols,
        }
    }
}

impl Index<(usize, usize)> for ModMatrix {
    type Output = u64;

    /// Borrow one entry by its zero-based row and column.
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        let k = self.offset(index.0, index.1);
        &self.data[k]
    }
}

impl IndexMut<(usize, usize)> for ModMatrix {
    /// Mutably borrow one entry by its zero-based row and column.
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        let k = self.offset(index.0, index.1);
        &mut self.data[k]
    }
}

/// Find pivot columns proving full row rank modulo `p`.
///
/// If this returns `Some(cols)`, then `cols.len() == a.rows()` and the selected
/// columns form an invertible square block modulo `p`, hence also a nonsingular
/// integer minor.
///
/// If it returns `None`, either the integer matrix is not full row rank or the
/// chosen prime caused rank drop. Try another prime before concluding rank
/// deficiency over `Z`.
pub fn full_row_rank_pivot_cols_mod_p(a: &Matrix<Integer>, p: u64) -> Option<Vec<usize>> {
    assert!(a.rows() <= a.cols());

    let mut m = ModMatrix::from_integer_matrix_mod_p(a, p);
    let pivots = m.row_echelon();

    if pivots.len() == a.rows() {
        Some(pivots)
    } else {
        None
    }
}

/// Find pivot rows proving full column rank modulo `p`.
///
/// Implemented by applying the row-rank pivot-column routine to `a^T`.
pub fn full_col_rank_pivot_rows_mod_p(a: &Matrix<Integer>, p: u64) -> Option<Vec<usize>> {
    assert!(a.cols() <= a.rows());

    let at = a.transpose();
    full_row_rank_pivot_cols_mod_p(&at, p)
}

/// Add two residues modulo the nonzero modulus using widened arithmetic.
fn add_mod_u64(a: u64, b: u64, p: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    (s % (p as u128)) as u64
}

/// Multiply two residues modulo the nonzero modulus using widened arithmetic.
fn mul_mod_u64(a: u64, b: u64, p: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    (prod % (p as u128)) as u64
}

/// Return the inverse residue if the input is a unit modulo the supplied modulus.
fn inv_mod_u64(a: u64, p: u64) -> Option<u64> {
    if a == 0 {
        return None;
    }

    let (g, x, _) = egcd_i128(a as i128, p as i128);

    if g != 1 {
        return None;
    }

    let mut x = x % (p as i128);
    if x < 0 {
        x += p as i128;
    }

    Some(x as u64)
}

/// Compute a gcd and its two signed Bézout coefficients by Euclidean division.
///
/// [Knuth, *The Art of Computer Programming*, vol. 2, §4.5.2, extended Euclidean algorithm](https://www-cs.stanford.edu/~knuth/taocp.html).
fn egcd_i128(a: i128, b: i128) -> (i128, i128, i128) {
    let mut old_r = a;
    let mut r = b;
    let mut old_s = 1i128;
    let mut s = 0i128;
    let mut old_t = 0i128;
    let mut t = 1i128;

    while r != 0 {
        let q = old_r / r;

        let next_r = old_r - q * r;
        old_r = r;
        r = next_r;

        let next_s = old_s - q * s;
        old_s = s;
        s = next_s;

        let next_t = old_t - q * t;
        old_t = t;
        t = next_t;
    }

    (old_r, old_s, old_t)
}

#[derive(Clone, Debug, PartialEq, Eq)]
/// Rank and original pivot indices recorded during elimination modulo a prime.
pub struct ModEchelonInfo {
    /// Number of successful pivots.
    pub rank: usize,
    /// Original pivot row indices after accounting for swaps.
    pub pivot_rows: Vec<usize>,
    /// Pivot column indices in elimination order.
    pub pivot_cols: Vec<usize>,
}

/// Unit tests for modular matrix.
#[cfg(test)]
mod tests {
    use super::*;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        x.into()
    }

    /// Map negative integers to their canonical nonnegative residues.
    #[test]
    fn mod_matrix_from_integer_handles_negative_entries() {
        let a = Matrix::from_vec(2, 3, vec![
            z(-1), z(0), z(8),
            z(14), z(-15), z(3),
        ]);

        let m = ModMatrix::from_integer_matrix_mod_p(&a, 7);

        assert_eq!(m[(0, 0)], 6);
        assert_eq!(m[(0, 1)], 0);
        assert_eq!(m[(0, 2)], 1);
        assert_eq!(m[(1, 0)], 0);
        assert_eq!(m[(1, 1)], 6);
        assert_eq!(m[(1, 2)], 3);
    }

    /// Read the pivot columns in the order selected by elimination.
    #[test]
    fn row_echelon_finds_pivot_columns() {
        let mut m = ModMatrix::from_vec(3, 4, 7, vec![
            0, 2, 1, 3,
            0, 4, 2, 6,
            1, 0, 5, 1,
        ]);

        let pivots = m.row_echelon();

        assert_eq!(pivots, vec![0, 1]);
        assert_eq!(m.rank(), 2);
    }

    /// Certify full row rank of a wide input from a modular column minor.
    #[test]
    fn full_row_rank_pivot_cols_mod_p_wide() {
        let a = Matrix::from_vec(2, 3, vec![
            z(2), z(4), z(6),
            z(3), z(5), z(7),
        ]);

        let pivots = full_row_rank_pivot_cols_mod_p(&a, 101).unwrap();

        assert_eq!(pivots.len(), 2);
        assert_eq!(pivots, vec![0, 1]);
    }

    /// Detect a prime that makes an otherwise nonsingular minor vanish.
    #[test]
    fn full_row_rank_pivot_cols_mod_p_detects_bad_prime_rank_drop() {
        let a = Matrix::from_vec(2, 2, vec![
            z(2), z(0),
            z(0), z(1),
        ]);

        assert_eq!(full_row_rank_pivot_cols_mod_p(&a, 2), None);
        assert_eq!(full_row_rank_pivot_cols_mod_p(&a, 3), Some(vec![0, 1]));
    }

    /// Certify full column rank of a tall input from a modular row minor.
    #[test]
    fn full_col_rank_pivot_rows_mod_p_tall() {
        let a = Matrix::from_vec(3, 2, vec![
            z(2), z(3),
            z(4), z(5),
            z(6), z(7),
        ]);

        let pivots = full_col_rank_pivot_rows_mod_p(&a, 101).unwrap();

        assert_eq!(pivots.len(), 2);
        assert_eq!(pivots, vec![0, 1]);
    }

/// Trace pivot indices back through modular row swaps.
    #[test]
fn row_echelon_info_tracks_original_pivot_rows() {
    let mut m = ModMatrix::from_vec(3, 4, 7, vec![
        0, 0, 1, 2,
        0, 3, 4, 5,
        2, 1, 0, 6,
    ]);

    let info = m.row_echelon_info();

    assert_eq!(info.rank, 3);
    assert_eq!(info.pivot_cols, vec![0, 1, 2]);
    assert_eq!(info.pivot_rows, vec![2, 1, 0]);
}

    /// Record only independent pivots for a deficient input.
    #[test]
    fn row_echelon_info_handles_rank_deficient_matrix() {
        let mut m = ModMatrix::from_vec(3, 4, 7, vec![
            1, 2, 3, 4,
            2, 4, 6, 1,
            0, 1, 0, 1,
        ]);

        let info = m.row_echelon_info();

        assert_eq!(info.rank, 2);
        assert_eq!(info.pivot_cols.len(), 2);
        assert_eq!(info.pivot_rows.len(), 2);
    }
}
