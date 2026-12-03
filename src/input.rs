//! Text input for one dense arbitrary-precision integer matrix.
//!
//! Plain text has one row per nonblank line. Auto detection recognizes the Matrix Market
//! banner only. FLINT's dimension-prefixed stream always requires an explicit format.
//! See [NIST Matrix Market](https://math.nist.gov/MatrixMarket/formats.html) and
//! [FLINT integer matrix I/O](https://flintlib.org/doc/fmpz_mat/fmpz_mat_print.html).

use crate::matrix::Matrix;
use rug::Integer;
use std::io::{self, BufRead, ErrorKind};

/// Default upper bound on the number of cells in a matrix read from text.
pub const DEFAULT_MAX_CELLS: usize = 4_000_000;

/// Syntax used to interpret one text stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputFormat {
    /// Recognize a Matrix Market banner on the first nonblank line, otherwise use Rows.
    Auto,
    /// Treat each nonblank line as a row of signed decimal integers.
    Rows,
    /// Read a FLINT dimension pair followed by row-major decimal entries.
    Flint,
    /// Read Matrix Market array or coordinate data declared integer general.
    MatrixMarket,
}

/// Attach the physical one-based input line to a syntax or range error.
fn invalid(line: usize, reason: impl std::fmt::Display) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, format!("line {line}: {reason}"))
}

/// Parse a signed base-ten coefficient directly at arbitrary precision.
fn integer(token: &str, line: usize, field: usize) -> io::Result<Integer> {
    let digits = token.strip_prefix(['+', '-']).unwrap_or(token);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(x) = Integer::from_str_radix(token.trim_start_matches('+'), 10) {
            return Ok(x);
        }
    }
    Err(invalid(
        line,
        format!("field {field}: expected a decimal integer, found {token:?}"),
    ))
}

/// Parse a nonnegative machine-sized dimension, record count or one-based index.
fn natural(token: &str, line: usize, name: &str) -> io::Result<usize> {
    if token.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(n) = token.parse() {
            return Ok(n);
        }
    }
    Err(invalid(line, format!("invalid {name}: {token:?}")))
}

/// Check the dimensions before multiplication or dense allocation.
fn cells(rows: usize, cols: usize, limit: usize, line: usize) -> io::Result<usize> {
    let size = rows
        .checked_mul(cols)
        .ok_or_else(|| invalid(line, "matrix dimensions overflow"))?;
    if size > limit {
        return Err(invalid(
            line,
            format!("{rows} × {cols} requires {size} dense entries (limit {limit})"),
        ));
    }
    Ok(size)
}

/// Physical line counter with a reused input buffer.
struct Lines<R> {
    input: R,
    buffer: String,
    line: usize,
}

impl<R: BufRead> Lines<R> {
    /// Advance to a nonblank physical line, optionally skipping Matrix Market comments.
    fn advance(&mut self, comments: bool) -> io::Result<bool> {
        loop {
            self.buffer.clear();
            if self.input.read_line(&mut self.buffer)? == 0 {
                return Ok(false);
            }
            self.line += 1;
            let text = self.buffer.trim();
            if !text.is_empty() && !(comments && text.starts_with('%')) {
                return Ok(true);
            }
        }
    }
}

/// Read one matrix with the default dense entry limit.
///
/// A blank row-mode stream is ambiguous and returns an error. Dimensioned formats can
/// represent empty shapes. Errors retain physical line numbers for malformed records.
///
/// ```
/// use zzmat::input::{read_matrix, InputFormat};
/// let a = read_matrix(&b"6 4\n10 10\n"[..], InputFormat::Auto)?;
/// assert_eq!(a[(1, 0)], 10);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn read_matrix(reader: impl BufRead, format: InputFormat) -> io::Result<Matrix<Integer>> {
    read_matrix_with_limit(reader, format, DEFAULT_MAX_CELLS)
}

/// Read one matrix with a caller-selected dense entry limit (rows × columns).
/// Integer precision is independent of this bound. This limit covers the input buffer of
/// matrix coefficients, not the working storage required by subsequent computations.
pub fn read_matrix_with_limit(
    reader: impl BufRead,
    format: InputFormat,
    limit: usize,
) -> io::Result<Matrix<Integer>> {
    let mut lines = Lines {
        input: reader,
        buffer: String::new(),
        line: 0,
    };
    if !lines.advance(false)? {
        return Err(invalid(
            1,
            "empty input; supply dimensions for an empty matrix",
        ));
    }
    let banner = lines
        .buffer
        .split_whitespace()
        .next()
        .unwrap()
        .eq_ignore_ascii_case("%%MatrixMarket");
    match format {
        InputFormat::Flint => flint(&mut lines, limit),
        InputFormat::MatrixMarket => market(&mut lines, limit),
        InputFormat::Auto if banner => market(&mut lines, limit),
        _ => rows(&mut lines, limit),
    }
}

/// Infer the width from the first row and require matching row lengths thereafter.
fn rows<R: BufRead>(lines: &mut Lines<R>, limit: usize) -> io::Result<Matrix<Integer>> {
    let cols = lines.buffer.split_whitespace().count();
    let mut data = Vec::new();
    let mut count = 0;
    loop {
        count += 1;
        let found = lines.buffer.split_whitespace().count();
        if found != cols {
            return Err(invalid(
                lines.line,
                format!("expected {cols} entries, found {found}"),
            ));
        }
        cells(count, cols, limit, lines.line)?;
        for (j, x) in lines.buffer.split_whitespace().enumerate() {
            data.push(integer(x, lines.line, j + 1)?);
        }
        if !lines.advance(false)? {
            break;
        }
    }
    Ok(Matrix::from_vec(count, cols, data))
}

/// Decode FLINT's whitespace-delimited dimensions and row-major entries, consuming the entire stream.
fn flint<R: BufRead>(lines: &mut Lines<R>, limit: usize) -> io::Result<Matrix<Integer>> {
    let mut dims = Vec::with_capacity(2);
    let mut expected = 0;
    let mut data = Vec::new();
    loop {
        for (i, token) in lines.buffer.split_whitespace().enumerate() {
            if dims.len() < 2 {
                dims.push(natural(token, lines.line, "dimension")?);
                if dims.len() == 2 {
                    expected = cells(dims[0], dims[1], limit, lines.line)?;
                }
            } else {
                if data.len() == expected {
                    return Err(invalid(lines.line, "extra entry after the declared matrix"));
                }
                data.push(integer(token, lines.line, i + 1)?);
            }
        }
        if !lines.advance(false)? {
            break;
        }
    }
    if dims.len() != 2 {
        return Err(invalid(lines.line, "expected two FLINT dimensions"));
    }
    if data.len() != expected {
        return Err(invalid(
            lines.line,
            format!("expected {expected} entries, found {}", data.len()),
        ));
    }
    Ok(Matrix::from_vec(dims[0], dims[1], data))
}

/// Decode Matrix Market's column-oriented dense values or one-based coordinate triples.
/// Repeated coordinates are summed exactly. Only the integer general subset is accepted.
/// See the [format specification](https://math.nist.gov/MatrixMarket/formats.html).
fn market<R: BufRead>(lines: &mut Lines<R>, limit: usize) -> io::Result<Matrix<Integer>> {
    let header = lines.buffer.trim().to_ascii_lowercase();
    let fields: Vec<_> = header.split_whitespace().collect();
    let coordinate = match fields.as_slice() {
        [
            "%%matrixmarket",
            "matrix",
            "coordinate",
            "integer",
            "general",
        ] => true,
        ["%%matrixmarket", "matrix", "array", "integer", "general"] => false,
        _ => {
            return Err(invalid(
                lines.line,
                format!(
                    "unsupported Matrix Market header {:?}; expected matrix coordinate or array, integer general",
                    lines.buffer.trim()
                ),
            ));
        }
    };
    if !lines.advance(true)? {
        return Err(invalid(lines.line, "missing Matrix Market size record"));
    }
    let fields: Vec<_> = lines.buffer.split_whitespace().collect();
    if fields.len() != if coordinate { 3 } else { 2 } {
        return Err(invalid(lines.line, "wrong number of fields in size record"));
    }
    let m = natural(fields[0], lines.line, "row count")?;
    let n = natural(fields[1], lines.line, "column count")?;
    let size = cells(m, n, limit, lines.line)?;
    let expected = if coordinate {
        natural(fields[2], lines.line, "coordinate count")?
    } else {
        size
    };
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| invalid(lines.line, "cannot allocate dense matrix"))?;
    data.resize_with(size, Integer::new);
    let mut count = 0;
    while lines.advance(true)? {
        if count == expected {
            return Err(invalid(
                lines.line,
                "extra record after the declared matrix",
            ));
        }
        let mut fields = lines.buffer.split_whitespace();
        if coordinate {
            let (Some(i), Some(j), Some(x), None) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                return Err(invalid(lines.line, "expected row column value"));
            };
            let i = natural(i, lines.line, "row index")?;
            let j = natural(j, lines.line, "column index")?;
            if !(1..=m).contains(&i) || !(1..=n).contains(&j) {
                return Err(invalid(
                    lines.line,
                    format!("coordinate ({i}, {j}) outside one-based {m} × {n} matrix"),
                ));
            }
            data[(i - 1) * n + j - 1] += integer(x, lines.line, 3)?;
        } else {
            let x = fields.next().unwrap();
            if fields.next().is_some() {
                return Err(invalid(lines.line, "expected one array value per line"));
            }
            data[(count % m) * n + count / m] = integer(x, lines.line, 1)?;
        }
        count += 1;
    }
    if count != expected {
        return Err(invalid(
            lines.line,
            format!("expected {expected} records, found {count}"),
        ));
    }
    Ok(Matrix::from_vec(m, n, data))
}
