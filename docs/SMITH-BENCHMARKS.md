# Round 3 · Smith normal form against FLINT 3.6.0

The two public routines accept rectangular integer matrices of arbitrary rank. The factor routine returns the positive diagonal as a vector. The decomposition routine returns a rectangular diagonal D and square unimodular matrices satisfying `U A V = D`.

## Why the two paths differ

Round 2 used direct pivot reduction for both tasks. FLINT 3.6.0 has a diagonal shortcut for the form alone. Otherwise it alternates row HNF and transposed row HNF until the matrix is diagonal, then repairs divisibility by pairwise gcd/lcm. Its transform routine carries the row and column multipliers through Hermite steps and realizes the final repairs with extended gcd. See the tagged sources for [form dispatch](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf.c), [diagonal reduction](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf_diagonal.c) and [both transforms](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/snf_transform.c).

| Input or intermediate | Invariant factors | Both transformations |
|---|---|---|
| Rectangular diagonal, including zero | Normalize signs, move zeros to the end and repair divisibility by gcd/lcm | Mirror sign changes and swaps. Realize each pair repair by a Bézout row operation and two column shears |
| Nondiagonal, smaller dimension below four | Direct Smith reduction | Direct Smith reduction |
| Remaining nondiagonal inputs | Divide out scalar content, compute compact row HNF (transpose wide input first), extract unit pivots | For squares of orders 12 through 64, compute row HNF of `[A I]` to obtain `[U₀A U₀]`. Start direct reduction there with witnesses U₀ and I. Other shapes start from A and two identities |
| Residual block after unit extraction | Empty contributes nothing further. One row contributes its gcd. A diagonal uses pair repairs. Otherwise apply direct reduction. Scale every factor back by the content | Carry remaining row operations onto U and column operations onto V |

A unit pivot column of a row HNF is a coordinate vector. Adding multiples of it to other columns clears its pivot row without changing any other row. Deleting that row and column therefore splits off a Smith factor 1, even when a nonunit precedes it. If the input has positive content c, a diagonalization of A/c becomes one of A by scaling the Smith diagonal by c. In the witness path the identity block of the augmented matrix guarantees that the compact HNF retains all input rows, even when A is singular.

The direct kernel searches for a small nonzero pivot, stops searching on a unit and reuses a GMP integer across a Bézout pair update. When the pivot column is already clear, eliminating a divisible pivot-row entry only changes that entry in the working matrix. The full column shear still acts on V. On pilot seeds 101 and 907, augmented HNF helped dense squares but added overhead on small rectangles. The size gate is a heuristic. The comparison below measures squares through order 16.

## Held-out comparison

Times are median microseconds over six inputs per family and seven measured calls per input. Signed dense square entries have nominal widths of 4, 24, 4 and 8 bits in increasing dimension. Dense rectangles use 12 bits. The rank-five control is a product through dimension five. The scaled control multiplies the dense 12 × 12 input by six. Diagonal controls allow negative entries and interior zeros. The scrambled chain starts with three copies each of 1, 2, 12 and 24, then undergoes integral row and column shears.

| Family | Shape | Factors R2 | Factors R3 | Factors FLINT | Witness R2 | Witness R3 | Witness FLINT |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | 6 × 6 | 9.34 | 3.33 | 3.35 | 19.66 | 8.42 | 8.37 |
| dense | 8 × 8 | 32.66 | 20.78 | 40.27 | 69.00 | 49.35 | 43.82 |
| dense | 12 × 12 | 67.12 | 21.73 | 22.43 | 147.18 | 67.67 | 50.27 |
| dense | 16 × 16 | 252.66 | 86.12 | 94.53 | 690.59 | 247.46 | 234.91 |
| dense | 12 × 8 | 42.74 | 15.52 | 17.07 | 96.23 | 56.03 | 44.15 |
| dense | 8 × 12 | 46.13 | 21.53 | 30.33 | 97.44 | 56.75 | 64.14 |
| deficient | 12 × 14 | 80.82 | 29.75 | 93.66 | 147.29 | 61.65 | 415.12 |
| scaled | 12 × 12 | 65.43 | 27.32 | 23.27 | 147.72 | 68.52 | 51.08 |
| diagonal | 12 × 12 | 28.73 | 6.14 | 1.48 | 75.87 | 25.70 | 8.61 |
| mixed-chain | 12 × 12 | 101.64 | 45.68 | 25.64 | 235.21 | 103.29 | 51.41 |

## Reproduce

From the unpacked crate on LP64 Linux, use Python with python-flint 0.9.0. The pre-optimization Smith module is bundled under benchmarks/reference. These commands build both versions without editing the current source.

```sh
python -m pip install python-flint==0.9.0
work=$(mktemp -d)
mkdir "$work/round2"
cp -R src examples README.md Cargo.toml.orig Cargo.lock "$work/round2/"
mv "$work/round2/Cargo.toml.orig" "$work/round2/Cargo.toml"
cp benchmarks/reference/smith-round2.rs "$work/round2/src/smith.rs"
cargo build --release --locked --example bench_smith --manifest-path "$work/round2/Cargo.toml" --target-dir "$work/old-target"
cargo build --release --locked --example bench_smith --target-dir "$work/new-target"
python benchmarks/smith_compare.py "$work/old-target/release/examples/bench_smith" "$work/new-target/release/examples/bench_smith" my-smith.csv --seeds 47 193 487 659 1151 1607 --trials 7
```

The runner uses one FLINT thread, shuffles mode and implementation order per input, and discards one warm-up per method. The Rust worker times allocation and production of the returned objects. The FLINT timer covers the ctypes crossing and native call with preallocated output matrices. The factor APIs produce a vector in Rust and a full rectangular diagonal in FLINT. Generation, decoding, process startup, verification and destruction of results are outside the timers. Small differences near a microsecond should be treated cautiously.

Every result is checked against a separately computed python-flint diagonal. Each witness call also passes an exact product check and two determinant checks. The [raw timing file](../benchmarks/smith-heldout.csv) records family, dimensions, rank, actual coefficient width, seed, mode, implementation, trial and nanoseconds. The sweep contains 60 matrices and 2,520 timed calls on an AMD EPYC 9V74 host with rustc 1.85.1. The existing 2,151-matrix HNF regression corpus is separate.
