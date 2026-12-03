//! Exact entries, shape, diagnostics and end-to-end contracts for matrix input.
use rug::Integer;
use std::{
    io::{self, Write},
    process::{Command, Output, Stdio},
};
use zzmat::{
    input::{InputFormat::*, read_matrix, read_matrix_with_limit},
    matrix::Matrix,
};

/// Parse a string with automatic dispatch and return a checked dense integer matrix.
fn auto(s: &str) -> Matrix<Integer> {
    read_matrix(s.as_bytes(), Auto).unwrap()
}

/// All four encodings agree at every position, including the trailing zero column.
#[test]
fn orientation_and_indices() {
    let expected = Matrix::from_rows([[1, -2, 0], [4, 5, 0]]).unwrap();
    for actual in [
        auto("\r\n1 -2 0\r\n\t4  +5 0\r\n"),
        read_matrix(&b"2\n3  1 -2 0 4 5 0"[..], Flint).unwrap(),
        auto(
            "%%MatrixMarket matrix array integer general\n% columns first\n2 3\n1\n4\n-2\n5\n0\n0",
        ),
        auto(
            "%%MatrixMarket matrix coordinate integer general\n2 3 5\n2 2 8\n1 1 1\n1 2 -2\n2 1 4\n% duplicate\n2 2 -3\n",
        ),
    ] {
        assert_eq!(actual, expected);
    }
    assert_eq!(auto("2 3"), Matrix::from_rows([[2, 3]]).unwrap());
}

/// Check exact positive and negative coefficients that cannot pass through a machine integer.
#[test]
fn arbitrary_precision() {
    let big = "9".repeat(200);
    let expected = Integer::from_str_radix(&big, 10).unwrap();
    for (fmt, text) in [
        (Rows, format!("+{big} -{big}")),
        (Flint, format!("1 2 {big} -{big}")),
        (
            MatrixMarket,
            format!("%%MatrixMarket matrix array integer general\n1 2\n{big}\n-{big}"),
        ),
    ] {
        let a = read_matrix(text.as_bytes(), fmt).unwrap();
        assert_eq!(a[(0, 0)], expected);
        assert_eq!(a[(0, 1)], -expected.clone());
    }
}

/// Check all zero-dimensional shapes in dimensioned files and row-constructor conventions.
#[test]
fn empty_shapes() {
    for (m, n) in [(0, 0), (0, 7), (5, 0)] {
        for (fmt, text) in [
            (Flint, format!("{m} {n}")),
            (
                Auto,
                format!("%%MatrixMarket matrix array integer general\n{m} {n}"),
            ),
            (
                Auto,
                format!("%%MatrixMarket matrix coordinate integer general\n{m} {n} 0"),
            ),
        ] {
            let a = read_matrix(text.as_bytes(), fmt).unwrap();
            assert_eq!((a.rows(), a.cols()), (m, n));
        }
    }
    assert_eq!(
        Matrix::from_rows(Vec::<Vec<i8>>::new()).unwrap(),
        Matrix::zero(0, 0)
    );
    assert_eq!(
        Matrix::from_rows([Vec::<i8>::new(), vec![]]).unwrap(),
        Matrix::zero(2, 0)
    );
    assert_eq!(
        auto("%%MatrixMarket matrix coordinate integer general\n3 4 0"),
        Matrix::zero(3, 4)
    );
    assert!(
        Matrix::from_rows([vec![1], vec![]])
            .unwrap_err()
            .to_string()
            .contains("row 2")
    );
}

/// Reject malformed data without guessing dimensions, coercing decimals, or dropping extra records.
#[test]
fn invalid_records() {
    for (fmt, text, msg) in [
        (Auto, "\n", "empty input"),
        (Auto, "1 2\n\n3", "line 3: expected 2 entries, found 1"),
        (Auto, "2 -3\n4 3/2", "line 2: field 2"),
        (Rows, "1.0", "decimal integer"),
        (Rows, "+", "decimal integer"),
        (Flint, "-1 4", "dimension"),
        (Flint, "1", "two FLINT dimensions"),
        (Flint, "2 2 1", "expected 4 entries"),
        (Flint, "0 0 7", "extra entry"),
        (MatrixMarket, "1 2", "header"),
        (
            Auto,
            "%%MatrixMarket matrix coordinate real general",
            "real general",
        ),
        (
            Auto,
            "%%MatrixMarket matrix array integer symmetric",
            "integer symmetric",
        ),
        (
            Auto,
            "%%MatrixMarket matrix coordinate integer general\n2 3",
            "size record",
        ),
        (
            Auto,
            "%%MatrixMarket matrix coordinate integer general\n2 3 1\n0 3 7",
            "line 3",
        ),
        (
            Auto,
            "%%MatrixMarket matrix coordinate integer general\n2 3 1\n1 4 7",
            "outside",
        ),
        (
            Auto,
            "%%MatrixMarket matrix coordinate integer general\n2 2 1\n1 2",
            "row column value",
        ),
        (
            Auto,
            "%%MatrixMarket matrix array integer general\n1 2\n4",
            "found 1",
        ),
        (
            Auto,
            "%%MatrixMarket matrix array integer general\n1 2\n4 5",
            "one array value",
        ),
        (
            Auto,
            "%%MatrixMarket matrix array integer general\n1 1\n4\n5",
            "extra record",
        ),
    ] {
        assert!(
            read_matrix(text.as_bytes(), fmt)
                .unwrap_err()
                .to_string()
                .contains(msg),
            "{text}"
        );
    }
}

/// Validate dimension overflow and dense-expansion limits before allocation.
#[test]
fn dense_limit() {
    for (fmt, text) in [
        (Rows, "1 2\n3 4"),
        (Flint, "2 2 0 0 0 0"),
        (
            Auto,
            "%%MatrixMarket matrix coordinate integer general\n2 2 0",
        ),
    ] {
        assert!(
            read_matrix_with_limit(text.as_bytes(), fmt, 3)
                .unwrap_err()
                .to_string()
                .contains("limit 3")
        );
        assert!(read_matrix_with_limit(text.as_bytes(), fmt, 4).is_ok());
    }
    let huge = format!("{} 2", usize::MAX);
    assert!(
        read_matrix(huge.as_bytes(), Flint)
            .unwrap_err()
            .to_string()
            .contains("overflow")
    );
}

/// Run the packaged binary with a pipe and capture stdout, stderr and exit status.
fn cli(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_zzmat"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

/// Verify documented output for stdin, compact shapes, and unit determinants in CLI witnesses.
#[test]
fn cli_examples() {
    let h = cli(&["hnf"], "6 4\n10 10");
    assert!(h.status.success());
    assert_eq!(h.stdout, b"2 8\n0 10\n");
    let s = cli(&["snf", "--format", "flint", "-"], "2 2 6 4 10 10");
    assert!(s.status.success());
    assert_eq!(s.stdout, b"2 0\n0 10\n");
    let w = cli(&["snf", "--witness"], "6 4\n10 10");
    assert!(w.status.success());
    let s = String::from_utf8(w.stdout).unwrap();
    let (d, rest) = s.strip_prefix("D\n").unwrap().split_once("U\n").unwrap();
    let (u, v) = rest.split_once("V\n").unwrap();
    let cert = zzmat::SmithDecomposition {
        d: auto(d),
        u: auto(u),
        v: auto(v),
    };
    assert!(cert.verifies(&auto("6 4\n10 10")));
    assert_eq!(
        cli(&["hnf"], "0 0\n0 0").stdout,
        b"%%MatrixMarket matrix array integer general\n0 2\n"
    );
    assert_eq!(
        cli(&["snf", "--format", "flint"], "4 0").stdout,
        b"%%MatrixMarket matrix array integer general\n4 0\n"
    );
}

/// Confirm real file input and ensure malformed data produces a source diagnostic and no output.
#[test]
fn cli_files_and_errors() -> io::Result<()> {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/input-example.mtx"
    );
    let s = cli(&["snf", file], "");
    assert!(s.status.success());
    assert_eq!(s.stdout, b"2 0\n0 10\n");
    for (args, input, msg) in [
        (vec!["hnf"], "1 2\n3", "stdin: line 2"),
        (vec!["snf", "--format", "no"], "", "expected format"),
        (vec!["hnf", "--witness"], "", "supported by snf"),
        (
            vec![
                "snf",
                "--format",
                "flint",
                "--witness",
                "--max-entries",
                "4",
            ],
            "0 12",
            "witness",
        ),
        (
            vec!["snf", "--", "nonexistent-matrix-for-test"],
            "",
            "nonexistent-matrix-for-test",
        ),
    ] {
        let result = cli(&args, input);
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains(msg));
    }
    assert!(cli(&["--help"], "").status.success());
    Ok(())
}
