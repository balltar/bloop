# Why the rank-eight comparison changed with entry size

We paired 20 × 8 and 8 × 24 factors and timed the canonical row HNF of their 20 × 24 product. The previous release beat FLINT on 32-bit generators and lost on 4-bit generators. The labels describe the factor entries. On the four diagnostic seeds the product entries actually occupied 5–6 and 34 bits respectively.

## Following FLINT and our arithmetic

We traced the installed FLINT 3.6.0 shared library. All four low-bit products entered classical HNF. All four high-bit products entered Pernet–Stein. This agrees with the tagged dispatcher: for 20 rows the cutoff is 30 at 5–8 bits and 5 at 33–64 bits. Rank eight precludes the full-column-rank minors shortcut on these 24-column inputs. FLINT's choice suggested investigating word arithmetic. Our implementation keeps the incremental insertion algorithm. [Dispatcher](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf.c) · [Classical HNF](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_classical.c) · [Pernet–Stein](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c)

The table follows the old exact insertion loop. Peak bits counts the largest stored coordinate after a below-pivot shear, Bézout update or above-pivot reduction. The three counts are coordinate updates in those respective loops. One Bézout update writes a pair of coordinates. Products inside GMP can be wider than the stored result.

| Seed | Generator bits | Peak bits | Shears | Bézout pairs | Above-pivot reductions |
|---:|---:|---:|---:|---:|---:|
| 101 | 4 | 48 | 1890 | 273 | 1361 |
| 907 | 4 | 60 | 1884 | 261 | 1141 |
| 1723 | 4 | 50 | 1961 | 228 | 1195 |
| 3761 | 4 | 36 | 1902 | 266 | 1582 |
| 101 | 32 | 495 | 1983 | 233 | 1058 |
| 907 | 32 | 472 | 2002 | 215 | 1136 |
| 1723 | 32 | 503 | 2023 | 254 | 1463 |
| 3761 | 32 | 473 | 1961 | 218 | 1055 |

The loop counts were comparable. Representation cost differed. In the four low-bit cases the old call made 905–981 intercepted malloc calls and 393–431 realloc calls. The new call made 155–159 and 3 respectively. These counts cover the timed Rust call, including its output. They exclude input parsing and result comparison. They measure glibc malloc and realloc only. The timing runs used ordinary binaries without the allocation tracer. [Per-input trace](../benchmarks/crossover-trace.csv)

## Evolving the implementation

1. **Keep generators in signed 64-bit words.** On the small-entry insertion branch, clear divisible pivots by shears, use a determinant-one Bézout pair for other shared pivots, and reduce above changed pivots in order. Widen intermediates and check every narrowing conversion. The four low-bit rank-eight tuning matrices fit. Higher-rank low-bit inputs sometimes overflowed and paid to repeat the whole computation.
2. **Try signed 128-bit rows after a 64-bit overflow.** Both widths use the same insertion logic with separate checked arithmetic. Using 128-bit arithmetic from the outset slowed the rank-eight tuning case. Starting at 64 bits preserved the common-case gain. Overflow in an individual intermediate is sufficient reason to abandon a speculative update, even if the final coordinate might fit.
3. **Recover work when both widths run out.** The 128-bit pass saves a canonical basis after every four completed generators, and immediately before each of the last four generators. It reuses the snapshot buffers. If generator k overflows after a snapshot at s, the arbitrary-precision routine receives HNF(rows before s) and *all* original rows starting at s. Those generators span exactly the input lattice. No partially updated row enters a retry. If no snapshot exists the general caller can use the original input. On 16 × 32 low-bit inputs the denser late snapshots helped avoid repeating costly late eliminations.
4. **Retain arbitrary precision for large entries.** A Bézout pair needs both original coordinates until its second output is ready. A scratch GMP integer now receives the first output and swaps storage with the old coordinate. The 32-bit rank-eight inputs saw fewer allocations and modest timing movement.

The dispatch change applies within the existing 64 × 64 tuned range where the driver has selected insertion and every entry occupies at most eight bits. Tiny Euclidean elimination and the certified square projection branch still get first choice. The same compact basis and exact fallback contracts apply at every rank.

## Whole-call measurements

Eight fresh seeds per family, one warm-up followed by fifteen calls per seed, on one host and one FLINT thread. Each Rust call had to equal the compact FLINT reference. The table pools 120 calls per cell. Timings include dispatch, conversion, form construction and fallback. FLINT timing includes the Python binding. The 40 × 40 projection family is a control. Small differences there should be interpreted as run-to-run variation.

| Matrix | Rank | Generator bits | Previous default, µs | New default, µs | FLINT, µs |
|---|---:|---:|---:|---:|---:|
| 20 × 24 | 8 | 4 | 60.68 | 13.75 | 29.03 |
| 20 × 24 | 8 | 32 | 101.90 | 99.66 | 773.30 |
| 24 × 24 | 12 | 4 | 98.48 | 48.50 | 66.76 |
| 24 × 24 | 12 | 32 | 230.85 | 222.56 | 1580.66 |
| 24 × 12 | 12 | 4 | 28.60 | 17.94 | 23.43 |
| 24 × 12 | 12 | 32 | 63.62 | 64.50 | 67.87 |
| 16 × 32 | 16 | 4 | 141.81 | 108.70 | 100.71 |
| 16 × 32 | 16 | 32 | 451.30 | 433.06 | 3481.69 |
| 8 × 8 | 8 | 4 | 10.09 | 3.37 | 3.57 |
| 8 × 8 | 8 | 32 | 19.49 | 18.25 | 57.30 |
| 40 × 40 | 40 | 4 | 478.86 | 482.56 | 2184.51 |
| 40 × 40 | 40 | 32 | 1521.93 | 1527.12 | 3854.19 |

The low-bit rank-eight family moved from behind FLINT to ahead. The low-bit rank-twelve square and full-rank tall controls also crossed over. The wide low-bit control improved and FLINT retained the lead. The 32-bit and projection controls provide context for how narrowly the new dispatch rule applies.

## Reproduce the comparison

Build the immediately preceding archive and this archive into separate target directories. Use python-flint 0.9.0 linked to FLINT 3.6.0. The optional allocation/dispatch tracer requires Linux with glibc, a C compiler and the shared FLINT library. [Raw timing samples](../benchmarks/crossover-heldout.csv) · [Benchmark driver](../benchmarks/insertion_crossover.py)

```sh
(cd "$OLD_CRATE" && cargo build --release --locked --example baseline_worker --target-dir /tmp/zz-before)
cargo build --release --locked --example baseline_worker --target-dir /tmp/zz-after
before=/tmp/zz-before/release/examples/baseline_worker
after=/tmp/zz-after/release/examples/baseline_worker
python benchmarks/insertion_crossover.py "$before" "$after" my-crossover.csv \
  --seeds 103001 110017 120011 130021 140009 150011 160009 170003 --repeats 15
python benchmarks/crossover_trace.py "$before" "$after" my-trace.csv
```
