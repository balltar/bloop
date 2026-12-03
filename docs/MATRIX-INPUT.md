# Entering integer matrices

From an unpacked crate, run `cargo run --release -- snf tests/fixtures/input-example.mtx`. To install the command locally, use `cargo install --path . --locked --bin zzmat`. The examples below use the installed command.

```sh
printf '6 4\n10 10\n' | zzmat hnf
# 2 8
# 0 10

printf '2 2  6 4 10 10\n' | zzmat snf --format flint
# 2 0
# 0 10

zzmat snf --witness tests/fixtures/input-example.mtx
```

`hnf` prints the compact row HNF (rank × input columns). `snf` prints the Smith diagonal in the original rectangular shape. `snf --witness` prints three labeled matrices in order D, U, V with U A V = D. Several unimodular pairs can produce the same D. For the factor vector alone use the Rust function `smith_invariants`. The library also exposes column HNF and full-rank HNF witness routines.

## Input contract

Read one UTF-8 text file or stream. The default `--format auto` recognizes the Matrix Market banner on the first nonblank line. Every other first line is a row. Thus `2 3` means one row containing 2 and 3. Select `--format flint` for dimension-prefixed data. The filename extension has no effect. Omit the filename or pass `-` for stdin. Use `--` before a filename beginning with a dash.

| Mode | Layout | Dimensions and indexing |
|---|---|---|
| `rows` | One row per nonblank line. Whitespace separates coefficients. | Infer the shape. Every row must have equal width. |
| `flint` | Number of rows, number of columns, then exactly m × n entries across any number of lines. | Row-major. Accepts the machine-readable output of FLINT’s `fmpz_mat_fprint`. |
| `matrix-market`, array | Banner, size line `m n`, then one coefficient per nonblank data line. | **Column-major.** |
| `matrix-market`, coordinate | Banner, size line `m n L`, then exactly L lines of `row column value`. | **One-based.** Unspecified entries are zero. Repeated coordinates are added exactly. |

Both Matrix Market layouts support the `integer general` header. Header words are case-insensitive. Blank lines and full-line `%` comments after the banner are ignored. Unsupported field or symmetry declarations produce a diagnostic. Supply general, explicitly expanded integer data for symmetric matrices. Plain rows and FLINT text allow whitespace and signed decimal integer coefficients. A slash, decimal point, comma or exponent produces an error. No fixed-width integer or floating-point conversion intervenes. [FLINT text I/O](https://flintlib.org/doc/fmpz_mat/fmpz_mat_print.html) · [NIST Matrix Market formats](https://math.nist.gov/MatrixMarket/formats.html)

### One rectangular example in all three formats

The rows are (1, −2, 0) and (4, 5, 0). This example has a trailing zero column that sparse input must preserve.

```text
1 -2 0
4  5 0
```

FLINT text is `2 3  1 -2 0 4 5 0`. The two Matrix Market encodings are:

```text
%%MatrixMarket matrix array integer general
2 3
1
4
-2
5
0
0
```

```text
%%MatrixMarket matrix coordinate integer general
% dimensions followed by the number of stored records
2 3 4
1 1 1
2 1 4
1 2 -2
2 2 5
```

### Empty shapes, errors and memory

An empty plain-text file has no inferable shape and gives an error. FLINT `0 7` and `5 0` encode those respective shapes. A Matrix Market coordinate size line can say `0 7 0`. Normal-form output with a zero dimension uses a Matrix Market array banner and size line, so the default reader can recover the shape. Other single-matrix results are plain rows. Witness output groups three matrices for human inspection.

A malformed file exits unsuccessfully. Diagnostics on stderr give the source and physical line, and bad coefficients also give a one-based field number. For example, a second row with two entries after a first row of three reports `line 2: expected 3 entries, found 2`.

The reader checks rows × columns for overflow and defaults to 4,000,000 dense entries, including implicit zeros. Override with `--max-entries N` or the Rust function `read_matrix_with_limit`. The CLI applies this bound separately to both square Smith witnesses. Exact coefficient bit sizes, algorithm temporaries and total process memory are separate from this entry count. Sparse exchange input is materialized as a dense integer matrix.

## Rust entry points

```rust
use zzmat::{input::{read_matrix, InputFormat}, matrix::Matrix, row_hnf};
let a = Matrix::from_rows([[6, 4], [10, 10]])?;
let b = read_matrix(&b"2 2  6 4 10 10"[..], InputFormat::Flint)?;
assert_eq!(a, b);
assert_eq!(row_hnf(&a), Matrix::from_rows([[2, 8], [0, 10]])?);
# Ok::<(), std::io::Error>(())
```

Pass any `BufRead`, for example `BufReader::new(File::open(path)?)` or a locked stdin handle. The row constructor accepts rows of values convertible to `rug::Integer`, returns an error for uneven widths, interprets zero rows as 0 × 0 and preserves a list of empty rows as m × 0. For a known 0 × n shape use `Matrix::from_vec(0, n, vec![])`.

Run `cargo test --locked --test matrix_input` for the format and CLI regressions. These compare entries at their original indices before any canonicalization, check 200-digit coefficients, preserve empty shapes, and verify actual CLI witnesses against the original input.
