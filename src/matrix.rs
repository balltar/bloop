//! Dense row-major matrices, exact ring operations, and elementary row and column transformations.

// src/matrix.rs

use std::fmt::Debug;
use std::ops::{Index, IndexMut};

/// Exact ring operations used by generic dense matrix arithmetic.
pub trait Ring: Clone + PartialEq + Debug {
    /// Return the additive identity of the coefficient ring.
    fn zero() -> Self;
    /// Return the multiplicative identity of the coefficient ring.
    fn one() -> Self;

    /// Return the sum of the two coefficients.
    fn add(a: &Self, b: &Self) -> Self;
    /// Subtract the second coefficient from the first.
    fn sub(a: &Self, b: &Self) -> Self;
    /// Return the additive inverse of the coefficient.
    fn neg(a: &Self) -> Self;
    /// Return the product of the two coefficients.
    fn mul(a: &Self, b: &Self) -> Self;

    /// Test equality with the additive identity.
    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }
}

// src/rug_impl.rs

use rug::Integer;

impl Ring for Integer {
    /// Return the additive identity of the coefficient ring.
    fn zero() -> Self { Integer::from(0) }
    /// Return the multiplicative identity of the coefficient ring.
    fn one() -> Self { Integer::from(1) }

    /// Return the sum of the two coefficients.
    fn add(a: &Self, b: &Self) -> Self { (a + b).into() }
    /// Subtract the second coefficient from the first.
    fn sub(a: &Self, b: &Self) -> Self { (a - b).into() }
    /// Return the additive inverse of the coefficient.
    fn neg(a: &Self) -> Self { (-a).into() }
    /// Return the product of the two coefficients.
    fn mul(a: &Self, b: &Self) -> Self { (a * b).into() }
}

/// Rectangular matrix with contiguous row-major storage and explicit empty dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>, // row-major: data[i * cols + j]
}

impl<T> Matrix<T> {
    /// Consume exactly `rows * cols` entries in row-major order; panics on a length mismatch.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    /// Return the row count, including rows of a zero-column matrix.
    pub fn rows(&self) -> usize { self.rows }
    /// Return the column count, including columns of a zero-row matrix.
    pub fn cols(&self) -> usize { self.cols }
    /// Borrow the contiguous row-major coefficient buffer.
    pub fn data(&self) -> &[T] { &self.data }
    /// Mutably borrow all coefficients in row-major order without changing the shape.
    pub fn data_mut(&mut self) -> &mut [T] { &mut self.data }

    /// Translate a valid row and column to a checked row-major offset.
    #[inline]
    fn offset(&self, i: usize, j: usize) -> usize {
        assert!(i < self.rows);
        assert!(j < self.cols);
        i * self.cols + j
    }

    /// Borrow the half-open column interval in one row.
    pub fn row_range(&self, row: usize, start_col: usize, end_col: usize) -> &[T] {
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);
        let start = row * self.cols + start_col;
        let end = row * self.cols + end_col;
        &self.data[start..end]
    }

    /// Mutably borrow the half-open column interval in one row.
    pub fn row_range_mut(&mut self, row: usize, start_col: usize, end_col: usize) -> &mut [T] {
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);
        let start = row * self.cols + start_col;
        let end = row * self.cols + end_col;
        &mut self.data[start..end]
    }
}

impl<T: Clone> Matrix<T> {
    /// Split columns into `selected` and its complement.
    ///
    /// Returns `(left, right)` where:
    ///
    /// - `left` contains columns listed in `selected`, in that order;
    /// - `right` contains all other columns, in original order.
    ///
    /// Panics if `selected` contains duplicates or out-of-range indices.
    pub fn split_on_cols(&self, selected: &[usize]) -> (Self, Self) {
        let mut is_selected = vec![false; self.cols];

        for &j in selected {
            assert!(j < self.cols);
            assert!(!is_selected[j], "duplicate selected column");
            is_selected[j] = true;
        }

        let other: Vec<usize> = (0..self.cols)
            .filter(|&j| !is_selected[j])
            .collect();

        (self.select_cols(selected), self.select_cols(&other))
    }

    /// Split rows into `selected` and its complement.
    ///
    /// Returns `(top, bottom)` where:
    ///
    /// - `top` contains rows listed in `selected`, in that order;
    /// - `bottom` contains all other rows, in original order.
    ///
    /// Panics if `selected` contains duplicates or out-of-range indices.
    pub fn split_on_rows(&self, selected: &[usize]) -> (Self, Self) {
        let mut is_selected = vec![false; self.rows];

        for &i in selected {
            assert!(i < self.rows);
            assert!(!is_selected[i], "duplicate selected row");
            is_selected[i] = true;
        }

        let other: Vec<usize> = (0..self.rows)
            .filter(|&i| !is_selected[i])
            .collect();

        (self.select_rows(selected), self.select_rows(&other))
    }

    /// Copy the specified columns in the order supplied.
    pub fn select_cols(&self, cols: &[usize]) -> Self {
        for &j in cols {
            assert!(j < self.cols);
        }

        let mut data = Vec::with_capacity(self.rows * cols.len());

        for i in 0..self.rows {
            for &j in cols {
                data.push(self[(i, j)].clone());
            }
        }

        Self::from_vec(self.rows, cols.len(), data)
    }

    /// Copy the specified rows in the order supplied.
    pub fn select_rows(&self, rows: &[usize]) -> Self {
        for &i in rows {
            assert!(i < self.rows);
        }

        let mut data = Vec::with_capacity(rows.len() * self.cols);

        for &i in rows {
            for j in 0..self.cols {
                data.push(self[(i, j)].clone());
            }
        }

        Self::from_vec(rows.len(), self.cols, data)
    }

    /// Restore selected columns at their distinct original indices and fill the complement from the right block.
    pub fn merge_cols(selected: &[usize], left: &Self, right: &Self) -> Self {
        assert_eq!(left.rows, right.rows);
    
        let rows = left.rows;
        let cols = left.cols + right.cols;
    
        assert_eq!(selected.len(), left.cols);
    
        let mut selected_pos: Vec<Option<usize>> = vec![None; cols];
    
        for (pos, &j) in selected.iter().enumerate() {
            assert!(j < cols);
            assert!(selected_pos[j].is_none(), "duplicate selected column");
            selected_pos[j] = Some(pos);
        }
    
        let mut right_pos_by_col: Vec<Option<usize>> = vec![None; cols];
        let mut pos = 0;
    
        for j in 0..cols {
            if selected_pos[j].is_none() {
                right_pos_by_col[j] = Some(pos);
                pos += 1;
            }
        }
    
        assert_eq!(pos, right.cols);
    
        let mut data = Vec::with_capacity(rows * cols);
    
        for i in 0..rows {
            for j in 0..cols {
                if let Some(left_pos) = selected_pos[j] {
                    data.push(left[(i, left_pos)].clone());
                } else {
                    let right_pos = right_pos_by_col[j].unwrap();
                    data.push(right[(i, right_pos)].clone());
                }
            }
        }
    
        Self::from_vec(rows, cols, data)
    }
    
    /// Restore selected rows at their distinct original indices and fill the complement from the bottom block.
    pub fn merge_rows(selected: &[usize], top: &Self, bottom: &Self) -> Self {
        assert_eq!(top.cols, bottom.cols);
    
        let rows = top.rows + bottom.rows;
        let cols = top.cols;
    
        assert_eq!(selected.len(), top.rows);
    
        let mut selected_pos: Vec<Option<usize>> = vec![None; rows];
    
        for (pos, &i) in selected.iter().enumerate() {
            assert!(i < rows);
            assert!(selected_pos[i].is_none(), "duplicate selected row");
            selected_pos[i] = Some(pos);
        }
    
        let mut bottom_pos_by_row: Vec<Option<usize>> = vec![None; rows];
        let mut pos = 0;
    
        for i in 0..rows {
            if selected_pos[i].is_none() {
                bottom_pos_by_row[i] = Some(pos);
                pos += 1;
            }
        }
    
        assert_eq!(pos, bottom.rows);
    
        let mut data = Vec::with_capacity(rows * cols);
    
        for i in 0..rows {
            if let Some(top_pos) = selected_pos[i] {
                for j in 0..cols {
                    data.push(top[(top_pos, j)].clone());
                }
            } else {
                let bottom_pos = bottom_pos_by_row[i].unwrap();
                for j in 0..cols {
                    data.push(bottom[(bottom_pos, j)].clone());
                }
            }
        }
    
        Self::from_vec(rows, cols, data)
    }

    /// Horizontally concatenate two matrices with the same number of rows.
    ///
    /// Given
    ///
    /// ```text
    /// left  : m × n
    /// right : m × k
    /// ```
    ///
    /// returns
    ///
    /// ```text
    /// [ left | right ] : m × (n+k)
    /// ```
    pub fn hcat(left: &Self, right: &Self) -> Self {
        assert_eq!(left.rows, right.rows);

        let rows = left.rows;
        let cols = left.cols + right.cols;

        let mut data = Vec::with_capacity(rows * cols);

        for i in 0..rows {
            for j in 0..left.cols {
                data.push(left[(i, j)].clone());
            }

            for j in 0..right.cols {
                data.push(right[(i, j)].clone());
            }
        }

        Self::from_vec(rows, cols, data)
    }

    /// Vertically concatenate two matrices with the same number of columns.
    ///
    /// Given
    ///
    /// ```text
    /// top    : m × n
    /// bottom : k × n
    /// ```
    ///
    /// returns
    ///
    /// ```text
    /// [ top    ] : (m+k) × n
    /// [ bottom ]
    /// ```
    pub fn vcat(top: &Self, bottom: &Self) -> Self {
        assert_eq!(top.cols, bottom.cols);

        let rows = top.rows + bottom.rows;
        let cols = top.cols;

        let mut data = Vec::with_capacity(rows * cols);

        for i in 0..top.rows {
            for j in 0..cols {
                data.push(top[(i, j)].clone());
            }
        }

        for i in 0..bottom.rows {
            for j in 0..cols {
                data.push(bottom[(i, j)].clone());
            }
        }

        Self::from_vec(rows, cols, data)
    }
}

impl<T: Ring> Matrix<T> {
    /// Construct a rectangular matrix filled with the additive identity.
    pub fn zero(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::zero(); rows * cols],
        }
    }

    /// Construct the square identity matrix of order `n`.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zero(n, n);
        for i in 0..n {
            m[(i, i)] = T::one();
        }
        m
    }

    /// Multiply compatible matrices, accumulating products in the coefficient ring.
    pub fn mul(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows);

        let mut out = Self::zero(self.rows, rhs.cols);

        for i in 0..self.rows {
            for k in 0..self.cols {
                if self[(i, k)].is_zero() {
                    continue;
                }

                for j in 0..rhs.cols {
                    if rhs[(k, j)].is_zero() {
                        continue;
                    }

                    let prod = T::mul(&self[(i, k)], &rhs[(k, j)]);
                    let next = T::add(&out[(i, j)], &prod);
                    out[(i, j)] = next;
                }
            }
        }

        out
    }

    /// Exchange the two rows.
    pub fn swap_rows(&mut self, r1: usize, r2: usize) {
        self.swap_rows_range(r1, r2, 0, self.cols);
    }

    /// Exchange the two rows within the specified half-open interval.
    pub fn swap_rows_range(
        &mut self,
        r1: usize,
        r2: usize,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(r1 < self.rows && r2 < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        if r1 == r2 {
            return;
        }

        for j in start_col..end_col {
            let a = self.offset(r1, j);
            let b = self.offset(r2, j);
            self.data.swap(a, b);
        }
    }

    /// row_target += coeff * row_source
    pub fn add_row_multiple(
        &mut self,
        target: usize,
        source: usize,
        coeff: &T,
    ) {
        self.add_row_multiple_range(target, source, coeff, 0, self.cols);
    }

    /// row_target[start..end] += coeff * row_source[start..end]
    pub fn add_row_multiple_range(
        &mut self,
        target: usize,
        source: usize,
        coeff: &T,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(target < self.rows && source < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        if coeff.is_zero() {
            return;
        }

        if target == source {
            // row := (1 + coeff) row
            let scale = T::add(&T::one(), coeff);
            self.scale_row_range(target, &scale, start_col, end_col);
            return;
        }

        for j in start_col..end_col {
            let s = self[(source, j)].clone();
            if s.is_zero() {
                continue;
            }

            let delta = T::mul(coeff, &s);
            let next = T::add(&self[(target, j)], &delta);
            self[(target, j)] = next;
        }
    }

    /// Multiply the specified rows by the supplied coefficient.
    pub fn scale_row(&mut self, row: usize, coeff: &T) {
        self.scale_row_range(row, coeff, 0, self.cols);
    }

    /// Multiply the specified rows by the supplied coefficient within the specified half-open interval.
    pub fn scale_row_range(
        &mut self,
        row: usize,
        coeff: &T,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        for j in start_col..end_col {
            let next = T::mul(coeff, &self[(row, j)]);
            self[(row, j)] = next;
        }
    }

    /// Apply `[[a,b],[c,d]]` to rows r1,r2:
    ///
    /// new_r1 = a old_r1 + b old_r2
    /// new_r2 = c old_r1 + d old_r2
    ///
    /// The caller is responsible for knowing whether the 2x2 matrix is unimodular.
    pub fn apply_row_2x2(
        &mut self,
        r1: usize,
        r2: usize,
        a: &T,
        b: &T,
        c: &T,
        d: &T,
    ) {
        self.apply_row_2x2_range(r1, r2, a, b, c, d, 0, self.cols);
    }

    /// Left-multiply the selected rows by the two-by-two block within the half-open interval.
    pub fn apply_row_2x2_range(
        &mut self,
        r1: usize,
        r2: usize,
        a: &T,
        b: &T,
        c: &T,
        d: &T,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(r1 < self.rows && r2 < self.rows);
        assert_ne!(r1, r2);
        assert!(start_col <= end_col && end_col <= self.cols);

        for j in start_col..end_col {
            let x = self[(r1, j)].clone();
            let y = self[(r2, j)].clone();

            let ax = T::mul(a, &x);
            let by = T::mul(b, &y);
            let cx = T::mul(c, &x);
            let dy = T::mul(d, &y);

            self[(r1, j)] = T::add(&ax, &by);
            self[(r2, j)] = T::add(&cx, &dy);
        }
    }

    /// Exchange the two columns.
    pub fn swap_cols(&mut self, c1: usize, c2: usize) {
        self.swap_cols_range(c1, c2, 0, self.rows);
    }
    
    /// Exchange the two columns within the specified half-open interval.
    pub fn swap_cols_range(
        &mut self,
        c1: usize,
        c2: usize,
        start_row: usize,
        end_row: usize,
    ) {
        assert!(c1 < self.cols && c2 < self.cols);
        assert!(start_row <= end_row && end_row <= self.rows);
    
        if c1 == c2 {
            return;
        }
    
        for i in start_row..end_row {
            let a = self.offset(i, c1);
            let b = self.offset(i, c2);
            self.data.swap(a, b);
        }
    }
    
    /// col_target += coeff * col_source
    pub fn add_col_multiple(
        &mut self,
        target: usize,
        source: usize,
        coeff: &T,
    ) {
        self.add_col_multiple_range(target, source, coeff, 0, self.rows);
    }
    
    /// col_target[start_row..end_row] += coeff * col_source[start_row..end_row]
    pub fn add_col_multiple_range(
        &mut self,
        target: usize,
        source: usize,
        coeff: &T,
        start_row: usize,
        end_row: usize,
    ) {
        assert!(target < self.cols && source < self.cols);
        assert!(start_row <= end_row && end_row <= self.rows);
    
        if coeff.is_zero() {
            return;
        }
    
        if target == source {
            let scale = T::add(&T::one(), coeff);
            self.scale_col_range(target, &scale, start_row, end_row);
            return;
        }
    
        for i in start_row..end_row {
            let s = self[(i, source)].clone();
    
            if s.is_zero() {
                continue;
            }
    
            let delta = T::mul(coeff, &s);
            let next = T::add(&self[(i, target)], &delta);
            self[(i, target)] = next;
        }
    }
    
    /// Multiply the specified columns by the supplied coefficient.
    pub fn scale_col(&mut self, col: usize, coeff: &T) {
        self.scale_col_range(col, coeff, 0, self.rows);
    }
    
    /// Multiply the specified columns by the supplied coefficient within the specified half-open interval.
    pub fn scale_col_range(
        &mut self,
        col: usize,
        coeff: &T,
        start_row: usize,
        end_row: usize,
    ) {
        assert!(col < self.cols);
        assert!(start_row <= end_row && end_row <= self.rows);
    
        for i in start_row..end_row {
            let next = T::mul(coeff, &self[(i, col)]);
            self[(i, col)] = next;
        }
    }
    
    /// Apply `[[a,b],[c,d]]` to columns c1,c2:
    ///
    /// new_c1 = a old_c1 + c old_c2
    /// new_c2 = b old_c1 + d old_c2
    ///
    /// This matches right-multiplication by `[[a,b],[c,d]]`.
    pub fn apply_col_2x2(
        &mut self,
        c1: usize,
        c2: usize,
        a: &T,
        b: &T,
        c: &T,
        d: &T,
    ) {
        self.apply_col_2x2_range(c1, c2, a, b, c, d, 0, self.rows);
    }
    
    /// Right-multiply the selected columns by the two-by-two block within the half-open interval.
    pub fn apply_col_2x2_range(
        &mut self,
        c1: usize,
        c2: usize,
        a: &T,
        b: &T,
        c: &T,
        d: &T,
        start_row: usize,
        end_row: usize,
    ) {
        assert!(c1 < self.cols && c2 < self.cols);
        assert_ne!(c1, c2);
        assert!(start_row <= end_row && end_row <= self.rows);
    
        for i in start_row..end_row {
            let x = self[(i, c1)].clone();
            let y = self[(i, c2)].clone();
    
            let ax = T::mul(a, &x);
            let cy = T::mul(c, &y);
            let bx = T::mul(b, &x);
            let dy = T::mul(d, &y);
    
            self[(i, c1)] = T::add(&ax, &cy);
            self[(i, c2)] = T::add(&bx, &dy);
        }
    }

    /// Return a matrix with rows and columns interchanged.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zero(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[(j, i)] = self[(i, j)].clone();
            }
        }
        out
    }

    /// Return the first nonzero column index in the half-open search interval, or None.
    pub fn first_nonzero_in_row(
        &self,
        row: usize,
        start_col: usize,
        end_col: usize,
    ) -> Option<usize> {
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);
    
        (start_col..end_col).find(|&j| !self[(row, j)].is_zero())
    }
    
    /// Return the first nonzero row index in the half-open search interval, or None.
    pub fn first_nonzero_in_col(
        &self,
        col: usize,
        start_row: usize,
        end_row: usize,
    ) -> Option<usize> {
        assert!(col < self.cols);
        assert!(start_row <= end_row && end_row <= self.rows);
    
        (start_row..end_row).find(|&i| !self[(i, col)].is_zero())
    }
    
    /// Return the first nonzero coordinate in row-major order in the half-open rectangle.
    pub fn any_nonzero_in_submatrix(
        &self,
        start_row: usize,
        end_row: usize,
        start_col: usize,
        end_col: usize,
    ) -> Option<(usize, usize)> {
        assert!(start_row <= end_row && end_row <= self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);
    
        for i in start_row..end_row {
            for j in start_col..end_col {
                if !self[(i, j)].is_zero() {
                    return Some((i, j));
                }
            }
        }
    
        None
    }

    /// Test whether every coefficient in the indicated row is zero.
    pub fn row_is_zero(&self, row: usize) -> bool {
        self.first_nonzero_in_row(row, 0, self.cols()).is_none()
    }

    /// Test whether every coefficient in the indicated column is zero.
    pub fn col_is_zero(&self, col: usize) -> bool {
        self.first_nonzero_in_col(col, 0, self.rows()).is_none()
    }
}

impl Matrix<Integer> {
    /// Build an integer matrix from rows, inferring the width. An empty outer iterator
    /// gives 0 × 0. Empty inner rows preserve m × 0. Use explicit dimensions for 0 × n.
    ///
    /// Returns InvalidInput with the one-based row number if lengths differ.
    ///
    /// ```
    /// use zzmat::matrix::Matrix;
    /// let a = Matrix::from_rows([[6, 4], [10, 10]])?;
    /// assert_eq!(a[(1, 0)], 10);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn from_rows<R, T>(rows: impl IntoIterator<Item = R>) -> std::io::Result<Self>
    where R: IntoIterator<Item = T>, T: Into<Integer> {
        let mut data = Vec::new();
        let mut width = None;
        let mut count = 0;
        for row in rows {
            count += 1;
            let start = data.len();
            data.extend(row.into_iter().map(Into::into));
            let found = data.len() - start;
            let expected = *width.get_or_insert(found);
            if found != expected {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,
                    format!("row {count}: expected {expected} entries, found {found}")));
            }
        }
        Ok(Self::from_vec(count, width.unwrap_or(0), data))
    }

    /// Replace entries throughout the matrix by least nonnegative residues modulo the positive modulus.
    pub fn reduce_mod(&mut self, modulus: &Integer) {
        self.reduce_mod_range(modulus, 0, self.rows, 0, self.cols);
    }

    /// Replace entries in the half-open rectangle by least nonnegative residues modulo the positive modulus.
    pub fn reduce_mod_range(
        &mut self,
        modulus: &Integer,
        start_row: usize,
        end_row: usize,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(*modulus > 0);
        assert!(start_row <= end_row && end_row <= self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        for i in start_row..end_row {
            self.reduce_mod_row_range(i, modulus, start_col, end_col);
        }
    }

    /// Replace entries of one row by least nonnegative residues modulo the positive modulus.
    pub fn reduce_mod_row(&mut self, row: usize, modulus: &Integer) {
        self.reduce_mod_row_range(row, modulus, 0, self.cols);
    }

    /// Replace entries in the selected row interval by least nonnegative residues modulo the positive modulus.
    pub fn reduce_mod_row_range(
        &mut self,
        row: usize,
        modulus: &Integer,
        start_col: usize,
        end_col: usize,
    ) {
        assert!(*modulus > 0);
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        for j in start_col..end_col {
            self[(row, j)] = self[(row, j)].clone().modulo(modulus);
        }
    }

    /// Replace entries of one column by least nonnegative residues modulo the positive modulus.
    pub fn reduce_mod_col(&mut self, col: usize, modulus: &Integer) {
        self.reduce_mod_col_range(col, modulus, 0, self.rows);
    }

    /// Replace entries in the selected column interval by least nonnegative residues modulo the positive modulus.
    pub fn reduce_mod_col_range(
        &mut self,
        col: usize,
        modulus: &Integer,
        start_row: usize,
        end_row: usize,
    ) {
        assert!(*modulus > 0);
        assert!(col < self.cols);
        assert!(start_row <= end_row && end_row <= self.rows);

        for i in start_row..end_row {
            self[(i, col)] = self[(i, col)].clone().modulo(modulus);
        }
    }

    /// Return the row index of the first smallest-magnitude nonzero entry in the search interval.
    pub fn min_abs_nonzero_in_col(
        &self,
        col: usize,
        start_row: usize,
        end_row: usize,
    ) -> Option<usize> {
        assert!(col < self.cols);
        assert!(start_row <= end_row && end_row <= self.rows);

        let mut best_row: Option<usize> = None;
        let mut best_abs: Option<Integer> = None;

        for i in start_row..end_row {
            let x = &self[(i, col)];

            if x == &0 {
                continue;
            }

            let ax = x.clone().abs();

            match &best_abs {
                None => {
                    best_row = Some(i);
                    best_abs = Some(ax);
                }
                Some(b) if ax < *b => {
                    best_row = Some(i);
                    best_abs = Some(ax);
                }
                _ => {}
            }
        }

        best_row
    }

    /// Return the column index of the first smallest-magnitude nonzero entry in the search interval.
    pub fn min_abs_nonzero_in_row(
        &self,
        row: usize,
        start_col: usize,
        end_col: usize,
    ) -> Option<usize> {
        assert!(row < self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        let mut best_col: Option<usize> = None;
        let mut best_abs: Option<Integer> = None;

        for j in start_col..end_col {
            let x = &self[(row, j)];

            if x == &0 {
                continue;
            }

            let ax = x.clone().abs();

            match &best_abs {
                None => {
                    best_col = Some(j);
                    best_abs = Some(ax);
                }
                Some(b) if ax < *b => {
                    best_col = Some(j);
                    best_abs = Some(ax);
                }
                _ => {}
            }
        }

        best_col
    }

    /// Return the coordinates of a smallest-magnitude nonzero entry in the specified rectangle, or None.
    pub fn min_abs_nonzero_in_submatrix(
        &self,
        start_row: usize,
        end_row: usize,
        start_col: usize,
        end_col: usize,
    ) -> Option<(usize, usize)> {
        assert!(start_row <= end_row && end_row <= self.rows);
        assert!(start_col <= end_col && end_col <= self.cols);

        let mut best_pos: Option<(usize, usize)> = None;
        let mut best_abs: Option<Integer> = None;

        for i in start_row..end_row {
            for j in start_col..end_col {
                let x = &self[(i, j)];

                if x == &0 {
                    continue;
                }

                let ax = x.clone().abs();

                match &best_abs {
                    None => {
                        best_pos = Some((i, j));
                        best_abs = Some(ax);
                    }
                    Some(b) if ax < *b => {
                        best_pos = Some((i, j));
                        best_abs = Some(ax);
                    }
                    _ => {}
                }
            }
        }

        best_pos
    }
}

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;

    /// Borrow one entry by its zero-based row and column.
    fn index(&self, index: (usize, usize)) -> &Self::Output {
        let k = self.offset(index.0, index.1);
        &self.data[k]
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    /// Mutably borrow one entry by its zero-based row and column.
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        let k = self.offset(index.0, index.1);
        &mut self.data[k]
    }
}

/// Unit tests for matrix.
#[cfg(test)]
mod tests {
    use rug::Integer;
    use crate::matrix::Matrix;

    /// Convert a small signed test coefficient to an arbitrary-precision integer.
    fn z(x: i64) -> Integer {
        Integer::from(x)
    }

    /// Multiply nonscalar matrices and compare the full product with hand-computed coefficients.
    #[test]
    fn matrix_multiplication_nontrivial() {
        let a = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(4), z(5), z(6),
        ]);

        let b = Matrix::from_vec(3, 2, vec![
            z(7),  z(8),
            z(9),  z(10),
            z(11), z(12),
        ]);

        let c = a.mul(&b);

        let expected = Matrix::from_vec(2, 2, vec![
            z(58),  z(64),
            z(139), z(154),
        ]);

        assert_eq!(c, expected);
    }

    /// Swap two rows over a column interval and check the untouched prefix and suffix.
    #[test]
    fn swap_rows_range_only_changes_window() {
        let mut a = Matrix::from_vec(2, 5, vec![
            z(1), z(2), z(3), z(4), z(5),
            z(6), z(7), z(8), z(9), z(10),
        ]);

        a.swap_rows_range(0, 1, 1, 4);

        let expected = Matrix::from_vec(2, 5, vec![
            z(1), z(7), z(8), z(9), z(5),
            z(6), z(2), z(3), z(4), z(10),
        ]);

        assert_eq!(a, expected);
    }

    /// Add a multiple of a row over a column interval and check the surrounding entries.
    #[test]
    fn add_row_multiple_range_only_changes_window() {
        let mut a = Matrix::from_vec(3, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(6), z(7), z(8),
            z(9), z(10), z(11), z(12),
        ]);

        // row 2 += -2 row 0, only columns 1..4
        a.add_row_multiple_range(2, 0, &z(-2), 1, 4);

        let expected = Matrix::from_vec(3, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(6), z(7), z(8),
            z(9), z(6), z(5), z(4),
        ]);

        assert_eq!(a, expected);
    }

    /// Apply a determinant-one row pair to the selected interval.
    #[test]
    fn apply_2x2_unimodular_range() {
        let mut a = Matrix::from_vec(2, 4, vec![
            z(2), z(4), z(6), z(8),
            z(1), z(3), z(5), z(7),
        ]);

        // [[0,1],[-1,2]]
        // new r0 = r1
        // new r1 = -r0 + 2r1
        // only columns 1..4
        a.apply_row_2x2_range(0, 1, &z(0), &z(1), &z(-1), &z(2), 1, 4);

        let expected = Matrix::from_vec(2, 4, vec![
            z(2), z(3), z(5), z(7),
            z(1), z(2), z(4), z(6),
        ]);

        assert_eq!(a, expected);
    }

    /// Scale the requested part of a row and check both endpoints of the interval.
    #[test]
    fn scale_row_range_only_changes_window() {
        let mut a = Matrix::from_vec(2, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(6), z(7), z(8),
        ]);

        a.scale_row_range(1, &z(-3), 1, 3);

        let expected = Matrix::from_vec(2, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(-18), z(-21), z(8),
        ]);

        assert_eq!(a, expected);
    }

    /// Apply a determinant-one column pair using the right-multiplication convention.
    #[test]
    fn apply_2x2_column_unimodular_range() {
        let mut a = Matrix::from_vec(3, 2, vec![
            z(2), z(1),
            z(4), z(3),
            z(6), z(5),
        ]);

        // Right multiply selected columns by [[0, -1], [1, 2]]
        //
        // new c0 = old c1
        // new c1 = -old c0 + 2 old c1
        //
        // only rows 1..3
        a.apply_col_2x2_range(0, 1, &z(0), &z(-1), &z(1), &z(2), 1, 3);

        let expected = Matrix::from_vec(3, 2, vec![
            z(2), z(1),
            z(3), z(2),
            z(5), z(4),
        ]);

        assert_eq!(a, expected);
    }

    /// Reduce a rectangular window and check that the surrounding coefficients survive.
    #[test]
    fn reduce_mod_range_only_changes_window() {
        let mut a = Matrix::from_vec(3, 4, vec![
            z(-1), z( 2), z(17), z(20),
            z(21), z(-8), z( 5), z(31),
            z(14), z(15), z(-3), z( 9),
        ]);

        a.reduce_mod_range(&z(7), 0, 2, 1, 4);

        let expected = Matrix::from_vec(3, 4, vec![
            z(-1), z(2), z(3), z(6),
            z(21), z(6), z(5), z(3),
            z(14), z(15), z(-3), z(9),
        ]);

        assert_eq!(a, expected);
    }

    /// Locate the first nonzero in a restricted row or column search.
    #[test]
    fn first_nonzero_searches_work() {
        let a = Matrix::from_vec(3, 4, vec![
            z(0), z(0), z(5), z(0),
            z(0), z(0), z(0), z(0),
            z(0), z(7), z(0), z(9),
        ]);

        assert_eq!(a.first_nonzero_in_row(0, 0, 4), Some(2));
        assert_eq!(a.first_nonzero_in_row(1, 0, 4), None);
        assert_eq!(a.first_nonzero_in_row(2, 2, 4), Some(3));

        assert_eq!(a.first_nonzero_in_col(1, 0, 3), Some(2));
        assert_eq!(a.first_nonzero_in_col(0, 0, 3), None);

        assert_eq!(a.any_nonzero_in_submatrix(1, 3, 0, 4), Some((2, 1)));
    }

    /// Find a pivot of minimum nonzero absolute value in a column.
    #[test]
    fn min_abs_column_search_works() {
        let a = Matrix::from_vec(4, 3, vec![
            z(0),  z(20), z(0),
            z(0),  z(-7), z(0),
            z(0),  z(13), z(0),
            z(0),  z(-3), z(0),
        ]);

        assert_eq!(a.min_abs_nonzero_in_col(1, 0, 4), Some(3));
        assert_eq!(a.min_abs_nonzero_in_col(1, 0, 3), Some(1));
        assert_eq!(a.min_abs_nonzero_in_col(0, 0, 4), None);
    }

    /// Compare minimum-magnitude searches over one row and over a rectangle.
    #[test]
    fn min_abs_row_and_submatrix_search_work() {
        let a = Matrix::from_vec(3, 4, vec![
            z(0),  z(-8), z(4),  z(0),
            z(12), z(0),  z(-2), z(5),
            z(0),  z(0),  z(9),  z(0),
        ]);

        assert_eq!(a.min_abs_nonzero_in_row(0, 0, 4), Some(2));
        assert_eq!(a.min_abs_nonzero_in_row(1, 0, 4), Some(2));
        assert_eq!(a.min_abs_nonzero_in_row(2, 0, 2), None);

        assert_eq!(a.min_abs_nonzero_in_submatrix(0, 3, 0, 4), Some((1, 2)));
        assert_eq!(a.min_abs_nonzero_in_submatrix(2, 3, 0, 2), None);
    }

    /// Extract columns in requested order and retain the original order in the complement.
    #[test]
    fn split_on_cols_keeps_selected_then_complement() {
        let a = Matrix::from_vec(2, 4, vec![
            z(1), z(2), z(3), z(4),
            z(5), z(6), z(7), z(8),
        ]);

        let (sel, rest) = a.split_on_cols(&[2, 0]);

        let expected_sel = Matrix::from_vec(2, 2, vec![
            z(3), z(1),
            z(7), z(5),
        ]);

        let expected_rest = Matrix::from_vec(2, 2, vec![
            z(2), z(4),
            z(6), z(8),
        ]);

        assert_eq!(sel, expected_sel);
        assert_eq!(rest, expected_rest);
    }

    /// Extract rows in requested order and retain the original order in the complement.
    #[test]
    fn split_on_rows_keeps_selected_then_complement() {
        let a = Matrix::from_vec(4, 2, vec![
            z(1), z(2),
            z(3), z(4),
            z(5), z(6),
            z(7), z(8),
        ]);

        let (sel, rest) = a.split_on_rows(&[3, 1]);

        let expected_sel = Matrix::from_vec(2, 2, vec![
            z(7), z(8),
            z(3), z(4),
        ]);

        let expected_rest = Matrix::from_vec(2, 2, vec![
            z(1), z(2),
            z(5), z(6),
        ]);

        assert_eq!(sel, expected_sel);
        assert_eq!(rest, expected_rest);
    }

    /// Reconstruct the original matrix from a column split with an explicit index list.
    #[test]
    fn merge_cols_inverts_split_on_cols() {
        let a = Matrix::from_vec(2, 5, vec![
            z(1), z(2), z(3), z(4), z(5),
            z(6), z(7), z(8), z(9), z(10),
        ]);

        let selected = vec![3, 1];

        let (left, right) = a.split_on_cols(&selected);
        let merged = Matrix::merge_cols(&selected, &left, &right);

        assert_eq!(merged, a);
    }

    /// Reconstruct the original matrix from a row split with an explicit index list.
    #[test]
    fn merge_rows_inverts_split_on_rows() {
        let a = Matrix::from_vec(5, 2, vec![
            z(1), z(2),
            z(3), z(4),
            z(5), z(6),
            z(7), z(8),
            z(9), z(10),
        ]);

        let selected = vec![4, 1];

        let (top, bottom) = a.split_on_rows(&selected);
        let merged = Matrix::merge_rows(&selected, &top, &bottom);

        assert_eq!(merged, a);
    }

    /// Place two blocks side by side and check the resulting shape and coefficients.
    #[test]
    fn hcat_concatenates_matrices_horizontally() {
        let left = Matrix::from_vec(2, 2, vec![
            z(1), z(2),
            z(4), z(5),
        ]);

        let right = Matrix::from_vec(2, 3, vec![
            z(3), z(10), z(11),
            z(6), z(12), z(13),
        ]);

        let out = Matrix::hcat(&left, &right);

        let expected = Matrix::from_vec(2, 5, vec![
            z(1), z(2), z(3), z(10), z(11),
            z(4), z(5), z(6), z(12), z(13),
        ]);

        assert_eq!(out, expected);
    }

    /// Stack two blocks vertically and check the resulting shape and coefficients.
    #[test]
    fn vcat_concatenates_matrices_vertically() {
        let top = Matrix::from_vec(2, 3, vec![
            z(1), z(2), z(3),
            z(4), z(5), z(6),
        ]);

        let bottom = Matrix::from_vec(2, 3, vec![
            z(7), z(8), z(9),
            z(10), z(11), z(12),
        ]);

        let out = Matrix::vcat(&top, &bottom);

        let expected = Matrix::from_vec(4, 3, vec![
            z(1), z(2), z(3),
            z(4), z(5), z(6),
            z(7), z(8), z(9),
            z(10), z(11), z(12),
        ]);

        assert_eq!(out, expected);
    }

    /// Append a zero-width block while retaining all columns of the left operand.
    #[test]
    fn hcat_works_with_empty_right_block() {
        let left = Matrix::from_vec(2, 2, vec![
            z(1), z(2),
            z(3), z(4),
        ]);

        let right = Matrix::from_vec(2, 0, vec![]);

        assert_eq!(Matrix::hcat(&left, &right), left);
    }

    /// Append a zero-height block while retaining all rows of the top operand.
    #[test]
    fn vcat_works_with_empty_bottom_block() {
        let top = Matrix::from_vec(2, 2, vec![
            z(1), z(2),
            z(3), z(4),
        ]);

        let bottom = Matrix::from_vec(0, 2, vec![]);

        assert_eq!(Matrix::vcat(&top, &bottom), top);
    }

    /// Distinguish zero rows and columns from those containing at least one nonzero.
    #[test]
    fn row_and_col_is_zero_work() {
        let a = Matrix::from_vec(3, 3, vec![
            z(0), z(0), z(0),
            z(0), z(5), z(0),
            z(0), z(0), z(0),
        ]);

        assert!(a.row_is_zero(0));
        assert!(!a.row_is_zero(1));
        assert!(a.row_is_zero(2));

        assert!(a.col_is_zero(0));
        assert!(!a.col_is_zero(1));
        assert!(a.col_is_zero(2));
    }
}
