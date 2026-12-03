//! Compute integer normal forms from a text file or standard input.
use rug::Integer;
use std::{
    env,
    ffi::OsString,
    fs::File,
    io::{self, BufReader, Write},
    path::PathBuf,
    process::ExitCode,
};
use zzmat::{
    input::{DEFAULT_MAX_CELLS, InputFormat, read_matrix_with_limit},
    matrix::Matrix,
    row_hnf, smith_decomposition, smith_invariants,
};

const HELP: &str = "Usage: zzmat <hnf|snf> [--witness] [--format FORMAT] [--max-entries N] [FILE|-]

hnf          Print the compact row Hermite normal form.
snf          Print the rectangular Smith diagonal in the input shape.
--witness    For snf, print D, U and V satisfying U A V = D.
--format     auto (default), rows, matrix-market or flint.
--max-entries  Maximum dense entries per input or witness matrix (default 4000000).
Omit FILE or use - to read stdin. Use -- before a filename beginning with -.
Auto recognizes the %%MatrixMarket banner; plain lines always mean rows.
Example: printf '6 4\n10 10\n' | zzmat snf";

/// Parsed user choices for one normal-form computation.
struct Options {
    smith: bool,
    witness: bool,
    format: InputFormat,
    limit: usize,
    path: Option<PathBuf>,
}

/// Construct a command-line usage error that is also usable by library I/O callers.
fn usage(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

/// Parse command-line options and allow an explicit end of options for unusual filenames.
fn options(mut args: impl Iterator<Item = OsString>) -> io::Result<Option<Options>> {
    let command = args
        .next()
        .ok_or_else(|| usage("expected hnf or snf (see --help)"))?;
    let smith = match command.to_str() {
        Some("--help" | "-h") => return Ok(None),
        Some("hnf") => false,
        Some("snf") => true,
        _ => return Err(usage("expected hnf or snf (see --help)")),
    };
    let mut opt = Options {
        smith,
        witness: false,
        format: InputFormat::Auto,
        limit: DEFAULT_MAX_CELLS,
        path: None,
    };
    let mut positional = false;
    while let Some(arg) = args.next() {
        if !positional {
            match arg.to_str() {
                Some("--help" | "-h") => return Ok(None),
                Some("--") => {
                    positional = true;
                    continue;
                }
                Some("--witness") => {
                    if !smith {
                        return Err(usage("--witness is supported by snf"));
                    }
                    opt.witness = true;
                    continue;
                }
                Some("--format") => {
                    let value = args.next().ok_or_else(|| usage("missing --format value"))?;
                    opt.format = match value.to_str() {
                        Some("rows") => InputFormat::Rows,
                        Some("flint") => InputFormat::Flint,
                        Some("matrix-market") => InputFormat::MatrixMarket,
                        Some("auto") => InputFormat::Auto,
                        _ => {
                            return Err(usage("expected format auto, rows, flint or matrix-market"));
                        }
                    };
                    continue;
                }
                Some("--max-entries") => {
                    opt.limit = args
                        .next()
                        .and_then(|s| s.to_str()?.parse().ok())
                        .ok_or_else(|| usage("--max-entries needs a nonnegative integer"))?;
                    continue;
                }
                Some(s) if s.starts_with('-') && s != "-" => {
                    return Err(usage(&format!("unknown option {s} (see --help)")));
                }
                _ => {}
            }
        }
        if opt.path.is_some() {
            return Err(usage("expected at most one input file"));
        }
        opt.path = Some(arg.into());
    }
    Ok(Some(opt))
}

/// Print human-readable rows. A Matrix Market size record preserves a zero dimension.
fn write_rows<T: std::fmt::Display>(
    out: &mut impl Write,
    m: usize,
    n: usize,
    entry: impl Fn(usize, usize) -> T,
) -> io::Result<()> {
    if m == 0 || n == 0 {
        return writeln!(out, "%%MatrixMarket matrix array integer general\n{m} {n}");
    }
    for i in 0..m {
        for j in 0..n {
            if j != 0 {
                write!(out, " ")?;
            }
            write!(out, "{}", entry(i, j))?;
        }
        writeln!(out)?;
    }
    Ok(())
}

/// Render an existing dense matrix with signed base-ten coefficients.
fn write_matrix(out: &mut impl Write, a: &Matrix<Integer>) -> io::Result<()> {
    write_rows(out, a.rows(), a.cols(), |i, j| &a[(i, j)])
}

/// Compute and print the requested result, keeping factor-only output free of multiplier work.
fn compute(out: &mut impl Write, a: &Matrix<Integer>, opt: &Options) -> io::Result<()> {
    let (m, n) = (a.rows(), a.cols());
    if opt.witness {
        for dim in [m, n] {
            if dim.checked_mul(dim).map_or(true, |size| size > opt.limit) {
                return Err(usage(&format!(
                    "witness of shape {dim} × {dim} exceeds the dense entry limit {}",
                    opt.limit
                )));
            }
        }
        let s = smith_decomposition(a);
        for (label, mat) in [("D", &s.d), ("U", &s.u), ("V", &s.v)] {
            writeln!(out, "{label}")?;
            write_matrix(out, mat)?;
        }
    } else if opt.smith {
        let factors = if a.data().is_empty() {
            Vec::new()
        } else {
            smith_invariants(a)
        };
        let zero = Integer::new();
        write_rows(out, m, n, |i, j| {
            if i == j {
                factors.get(i).unwrap_or(&zero)
            } else {
                &zero
            }
        })?;
    } else {
        write_matrix(out, &row_hnf(a))?;
    }
    Ok(())
}

/// Read only the selected source and qualify input errors with the file or stdin label.
fn run() -> io::Result<()> {
    let Some(opt) = options(env::args_os().skip(1))? else {
        return writeln!(io::stdout().lock(), "{HELP}");
    };
    let path = opt
        .path
        .as_deref()
        .filter(|p| *p != std::path::Path::new("-"));
    let input = if let Some(p) = path {
        File::open(p).and_then(|f| read_matrix_with_limit(BufReader::new(f), opt.format, opt.limit))
    } else {
        read_matrix_with_limit(io::stdin().lock(), opt.format, opt.limit)
    };
    let a = input.map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "{}: {e}",
                path.map(|p| p.display().to_string())
                    .unwrap_or_else(|| "stdin".into())
            ),
        )
    })?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    compute(&mut out, &a, &opt)?;
    out.flush()
}

/// Return a failing exit code on malformed input and send diagnostics to stderr.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("zzmat: {e}");
            ExitCode::FAILURE
        }
    }
}
