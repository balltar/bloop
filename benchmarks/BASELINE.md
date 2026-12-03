# Row HNF baseline · 27 November 2026

**Prioritize the multi-RHS solve for wide matrices.** At 16 × 32, the Cramer/Bareiss solve accounts for about 94% of the general driver's wall time at both entry sizes. Even the Pernet–Stein driver spends 92–93% there. One factorization shared by all right-hand sides is a measurable next experiment for both drivers. The solve includes all replacement-column determinants and their allocations.

**Keep a separate square benchmark.** At 24 × 24 and 32 bits, general spends 64% in the shrinking-modulus square kernel. The general solver still computes a determinant on a zero-column RHS; skipping that call is a small isolated experiment. For small square and tall full-rank inputs, also try stopping the rank search as soon as the observed rank reaches min(m,n). That gives an exact stopping certificate; deficient inputs need their existing fallback.

**Performance target.** FLINT was faster in every measured family. Compare future versions on exactly these inputs and inspect the end-to-end median as well as the stage improved. Two seeds per family do not establish a universal crossover. No tuning or algorithm changes were made in this baseline.

## Timing results

Milliseconds per form-only call. Each cell is the median of ten samples (two input seeds × five timed calls). The fastest Rust driver varies with shape. Rank-deficient inputs are dense products; their actual maximum entry lengths are 6 and 34 bits. Other families attain the nominal length.

| Shape | Rank | Nominal bits | General | Pernet–Stein | FLINT |
|---|---:|---:|---:|---:|---:|
| 8 × 8 | 8 | 4 | 0.212 | 0.232 | 0.004 |
| 8 × 8 | 8 | 32 | 0.273 | 0.220 | 0.063 |
| 16 × 16 | 16 | 4 | 1.275 | 3.313 | 0.040 |
| 16 × 16 | 16 | 32 | 2.046 | 4.675 | 0.147 |
| 24 × 24 | 24 | 4 | 3.942 | 18.005 | 0.162 |
| 24 × 24 | 24 | 32 | 7.973 | 31.321 | 0.556 |
| 24 × 12 | 12 | 4 | 1.179 | 1.437 | 0.028 |
| 24 × 12 | 12 | 32 | 1.386 | 1.679 | 0.075 |
| 12 × 24 | 12 | 4 | 7.852 | 6.283 | 0.037 |
| 12 × 24 | 12 | 32 | 10.756 | 8.309 | 1.416 |
| 16 × 32 | 16 | 4 | 33.407 | 25.873 | 0.113 |
| 16 × 32 | 16 | 32 | 46.599 | 37.299 | 3.324 |
| 20 × 24 | 8 | 4 | 3.207 | 1.879 | 0.035 |
| 20 × 24 | 8 | 32 | 3.883 | 2.207 | 0.755 |

## Stage attribution

Percent of profiled wall time, median over two seeds × three calls. Counters cover disjoint regions on these paths. Core determinants include the two-minor Bézout construction in Pernet–Stein. Solve includes nested determinants. Kernel is the cofactor null-vector calculation used for column correction. Other includes matrix assembly, correction arithmetic, validation inside the driver, and timer overhead. Allocation time is charged to the enclosing region. Rounded medians need not sum to 100.

| Shape / rank | Bits | Driver | Rank search | Core determinants | Square HNF | Solve | Kernel | Insertion | Other |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 × 8 / 8 | 4 | general | 56 | 5 | 30 | 5 | 0 | 0 | 3 |
| 8 × 8 / 8 | 4 | ps | 2 | 9 | 20 | 28 | 18 | 12 | 11 |
| 8 × 8 / 8 | 32 | general | 51 | 5 | 36 | 5 | 0 | 0 | 2 |
| 8 × 8 / 8 | 32 | ps | 3 | 8 | 11 | 34 | 15 | 14 | 12 |
| 16 × 16 / 16 | 4 | general | 44 | 8 | 38 | 8 | 0 | 0 | 3 |
| 16 × 16 / 16 | 4 | ps | 1 | 6 | 4 | 44 | 36 | 3 | 4 |
| 16 × 16 / 16 | 32 | general | 29 | 8 | 51 | 8 | 0 | 0 | 2 |
| 16 × 16 / 16 | 32 | ps | 1 | 6 | 7 | 47 | 33 | 2 | 3 |
| 24 × 24 / 24 | 4 | general | 35 | 9 | 44 | 10 | 0 | 0 | 2 |
| 24 × 24 / 24 | 4 | ps | 1 | 4 | 7 | 46 | 40 | 1 | 1 |
| 24 × 24 / 24 | 32 | general | 18 | 8 | 64 | 8 | 0 | 0 | 1 |
| 24 × 24 / 24 | 32 | ps | 0 | 4 | 4 | 50 | 39 | 1 | 1 |
| 24 × 12 / 12 | 4 | general | 48 | 4 | 17 | 3 | 0 | 24 | 3 |
| 24 × 12 / 12 | 4 | ps | 3 | 5 | 7 | 29 | 21 | 26 | 5 |
| 24 × 12 / 12 | 32 | general | 44 | 4 | 25 | 4 | 0 | 18 | 3 |
| 24 × 12 / 12 | 32 | ps | 2 | 6 | 10 | 34 | 23 | 20 | 5 |
| 12 × 24 / 12 | 4 | general | 8 | 1 | 3 | 87 | 0 | 0 | 1 |
| 12 × 24 / 12 | 4 | ps | 1 | 1 | 1 | 86 | 5 | 2 | 3 |
| 12 × 24 / 12 | 32 | general | 6 | 1 | 4 | 88 | 0 | 0 | 1 |
| 12 × 24 / 12 | 32 | ps | 0 | 1 | 2 | 87 | 5 | 2 | 3 |
| 16 × 32 / 16 | 4 | general | 4 | 0 | 2 | 94 | 0 | 0 | 0 |
| 16 × 32 / 16 | 4 | ps | 0 | 1 | 1 | 92 | 4 | 1 | 1 |
| 16 × 32 / 16 | 32 | general | 3 | 0 | 2 | 94 | 0 | 0 | 1 |
| 16 × 32 / 16 | 32 | ps | 0 | 1 | 0 | 93 | 4 | 1 | 1 |
| 20 × 24 / 8 | 4 | general | 30 | 0 | 2 | 51 | 0 | 14 | 3 |
| 20 × 24 / 8 | 4 | ps | 3 | 1 | 2 | 57 | 2 | 29 | 6 |
| 20 × 24 / 8 | 32 | general | 28 | 0 | 3 | 54 | 0 | 12 | 3 |
| 20 × 24 / 8 | 32 | ps | 3 | 1 | 2 | 57 | 2 | 27 | 6 |

## Reproduce

From the crate root, with Cargo and Python 3 available:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install python-flint==0.9.0
python benchmarks/baseline.py my-baseline.csv
```

The script builds the release worker twice. The default build measures total time with no stage instrumentation. The separate bench-profile build measures stages. FLINT 3.6.0 is called through python-flint's fmpz_mat.hnf() on an already constructed integer matrix; this includes Python binding and output allocation overhead. Rust times the native public call including output allocation. Both stop the clock before comparison and output destruction. Parsing, matrix generation, reference construction, and removal of FLINT's zero-row padding are outside the timers. All timed Rust outputs and warm-ups were checked against the compact reference. Each algorithm/build gets one warm-up per matrix. The five methods run serially in a seeded shuffled order. There was no CPU pinning or isolation.

Host CPU reported AMD EPYC 9V74, Linux x86-64, Rust 1.85.1, default Cargo release settings, Rug 1.30.0, GMP 6.3.0 on both sides, python-flint 0.9.0, FLINT internal thread count one. Seeds 101 and 907. Full-rank inputs use independent uniform signed entries; their rank is checked before timing. For deficient inputs, multiply two seeded dense factors and verify exact rank. The archived baseline.csv contains all 420 uninstrumented and 168 profiled observations in nanoseconds. Compare distributions at fixed seed before drawing conclusions about small differences. This sweep covers dense matrices through 24 rows and 32 columns; sparse, much larger, and witness workloads need separate measurements.
