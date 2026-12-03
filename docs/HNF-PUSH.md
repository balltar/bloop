# Bringing the projection and insertion kernels into the general HNF driver

The previous crate computed the general row HNF with a rank search and a shrinking-modulus square core. Its experimental square backend solved four random right-hand sides with Bareiss elimination, intersected their congruence kernels, and certified the result by lattice index. Doubling a dense matrix forced this four-probe backend to fall back as soon as the dimension exceeded four. We used the following experiments to decide which work belongs on the default path.

## Changes and their invariants

1. **Factor out the positive content.** If all entries share c, then HNF(A) = c HNF(A/c). Multiplication by positive c preserves every echelon and residue inequality and commutes with the unimodular row transformation. A gcd scan exits at one and powers of two use shifts. This applies to common odd factors too.
2. **Pay once for the determinant and the solver.** We first retained the Bareiss multipliers and row permutation. Replaying a solve then touches only the requested RHS columns. Next we built a word-prime alternative. For each good prime p it saves the LU factors, computes the signed determinant residue, and uses the same factors to compute adj(A)b mod p for later probes. Hadamard's bound applies both to A and to each matrix formed by replacing one column by b. A product of good primes greater than twice that bound gives unique signed integer reconstruction. The calculation happens on the primitive input. An excluded size, large entry or three unusable primes switches to exact Bareiss. An exact singular factorization sends the general caller to insertion.
3. **Keep divisions out of the modular inner loop.** Our primes lie between 2²⁵ and 2²⁶. For n ≤ 64, accumulating at most n products before reduction fits in an unsigned 64-bit word. A precomputed reciprocal gives the quotient to within one for the reductions that remain. Factors are shared between probes and CRT coefficients are precomputed. The modular solver draws nonnegative probe entries of up to 16 bits. Correctness is independent of the probe distribution.
4. **Shrink the congruence as the index grows.** Suppose the current lattice has index I in the ambient integer lattice. It contains the target lattice of index d = |det A|. Its quotient by the target has order d/I, so d/I annihilates every remaining character there. Each entry of H adj(A)b is therefore divisible by I. Divide the weights and modulus by I before constructing the next kernel. Triangular composition uses row additions and only reduces columns with a nonunit diagonal. An index of d proves equality. The probe budget is 12 on the default path. Exhaustion calls the deterministic modular kernel with d.
5. **Make insertion cheap enough to use first.** Maintain pivot positions and the basis rows directly. A divisible pivot clears the incoming entry with one shear and leaves the stored pivot row intact. Only a changed or new pivot can require canonicalizing the existing rows. Resume that pass at the earliest such pivot. Stop after acquiring the whole ambient lattice. This avoids two matrix copies per generator, repeated pivot searches, and much of the bigint allocation.
6. **Choose using structure.** At up to 64 rows and columns with at most 40-bit entries, tiny matrices (at most 6 by 6, at most 8 bits) first try checked word Euclidean elimination. Overflow retries from the original matrix. Squares of order at least 16 use projection if the binary nullity after removing common powers of two is below four (orders 16–31) or ten (32–64). Other matrices in this size range use insertion. The screening fact is exact: nullity modulo two lower-bounds the number of cyclic characters needed. The cutoffs are empirical. Outside this range the general rank-profile and insertion algorithm remains available. Column HNF transposes in the tuned range. Timing tables measure row HNF only.

## Where the ideas came from

Pauderis and Storjohann studied projection size and split initialization cost from extra right-hand sides in a lifting-based implementation. FLINT 3.6.0 supplies precomputed fraction-free solves and proved modular determinants. FLINT's classical HNF uses Euclidean row operations and its minors kernel specializes divisible pivots. Our modular factors, CRT probing code, content normalization and bounded dispatch were implemented in Rust and tuned against this crate's measurements. The benchmark links FLINT only in the independent Python oracle. [Projection paper](https://cs.uwaterloo.ca/~astorjoh/issac80-pauderis.pdf) · [FLINT fraction-free solve](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/solve_fflu_precomp.c) · [FLINT modular determinant](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/det_modular_given_divisor.c) · [FLINT minors kernel](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_minors.c)

## Reproduce

Use python-flint 0.9.0 with FLINT 3.6.0, one FLINT thread. Build the previous and current archives' workers separately with the commands below, substituting their absolute directories. Each executable reads an input and a FLINT reference, runs a warm-up, times whole calls with parsing and validation outside the timer, and asserts equality after every call. The FLINT column includes its Python binding. The Rust general timings include dispatch and any fallback. The separate projection timer excludes caller-side RNG initialization. Default thread-local probe state is reused after warm-up. These are single-host warm timings.

```sh
(cd "$OLD_CRATE" && cargo build --release --locked --example baseline_worker --target-dir /tmp/zzmat-old)
cargo build --release --locked --example baseline_worker --target-dir /tmp/zzmat-new
old=/tmp/zzmat-old/release/examples/baseline_worker
new=/tmp/zzmat-new/release/examples/baseline_worker
python benchmarks/hnf_push.py "$old" "$new" widths.csv --widths
python benchmarks/hnf_push.py "$old" "$new" holdout.csv --seeds 12907 24533 41413 57347
python benchmarks/hnf_push.py "$old" "$new" boundary.csv --seeds 9887 73133 --boundary --trials 3
cargo build --release --locked --example baseline_worker --features bench-profile --target-dir /tmp/zzmat-profile
python benchmarks/projection_stages.py /tmp/zzmat-profile/release/examples/baseline_worker stages.csv
```

[Width sweep](../benchmarks/push-widths.csv) · [Held-out samples](../benchmarks/push-holdout.csv) · [Boundary sizes](../benchmarks/push-boundary.csv) · [Factor and RHS counters](../benchmarks/push-stages.csv)

## Held-out whole-call medians

Four new seeds and five timed calls after a warm-up give 20 samples per cell. “Six parities” constructs six independent column relations modulo two on top of any relations in the starting matrix. The starting bit size is recorded before doubling or column mixing. The 20 × 24 products have rank eight, the general 24 × 24 products have rank twelve, and all other general controls have full rank. Times are milliseconds.

| Input | Shape | Bits | Previous default | Previous projection | New default | FLINT 3.6.0 |
|---|---|---:|---:|---:|---:|---:|
| dense | 8 × 8 | 4 | 0.048 | 0.040 | 0.010 | 0.004 |
| doubled | 8 × 8 | 4 | 0.049 | 0.087 | 0.011 | 0.004 |
| dense | 16 × 16 | 4 | 0.326 | 0.161 | 0.058 | 0.039 |
| doubled | 16 × 16 | 4 | 0.328 | 0.437 | 0.077 | 0.041 |
| six-parities | 16 × 16 | 4 | 0.328 | 0.426 | 0.067 | 0.043 |
| dense | 24 × 24 | 4 | 1.032 | 0.581 | 0.104 | 0.167 |
| doubled | 24 × 24 | 4 | 1.146 | 1.370 | 0.136 | 0.163 |
| dense | 40 × 40 | 4 | 5.881 | 2.008 | 0.468 | 1.895 |
| doubled | 40 × 40 | 4 | 6.145 | 6.799 | 0.587 | 2.759 |
| six-parities | 40 × 40 | 4 | 5.947 | 6.430 | 1.179 | 2.136 |
| general | 24 × 12 | 4 | 0.476 | — | 0.034 | 0.030 |
| general | 16 × 32 | 4 | 0.719 | — | 0.170 | 0.119 |
| general | 20 × 24 | 4 | 1.607 | — | 0.071 | 0.032 |
| general | 24 × 24 | 4 | 2.266 | — | 0.095 | 0.076 |
| dense | 8 × 8 | 32 | 0.075 | 0.055 | 0.018 | 0.067 |
| doubled | 8 × 8 | 32 | 0.078 | 0.141 | 0.020 | 0.021 |
| dense | 16 × 16 | 32 | 0.757 | 0.311 | 0.170 | 0.155 |
| doubled | 16 × 16 | 32 | 0.779 | 0.990 | 0.159 | 0.144 |
| six-parities | 16 × 16 | 32 | 0.839 | 0.971 | 0.160 | 0.142 |
| dense | 24 × 24 | 32 | 3.969 | 0.945 | 0.375 | 0.552 |
| doubled | 24 × 24 | 32 | 3.975 | 4.430 | 0.401 | 0.550 |
| dense | 40 × 40 | 32 | 49.606 | 5.434 | 1.366 | 3.707 |
| doubled | 40 × 40 | 32 | 50.294 | 52.740 | 1.480 | 4.068 |
| six-parities | 40 × 40 | 32 | 50.682 | 51.538 | 3.002 | 3.866 |
| general | 24 × 12 | 32 | 0.602 | — | 0.068 | 0.073 |
| general | 16 × 32 | 32 | 1.472 | — | 0.470 | 3.474 |
| general | 20 × 24 | 32 | 1.761 | — | 0.116 | 0.773 |
| general | 24 × 24 | 32 | 2.773 | — | 0.247 | 1.658 |

In the separate boundary sweep, dense 64 × 64 at 32 bits took 6.266 ms, compared with 603.196 ms previously and 20.322 ms for FLINT. This boundary measurement used two input seeds and three measured calls per seed.

## How wide should a probe block be?

These are instrumented medians on the original two seeds for 40 × 40 dense inputs. The RHS column includes generation, triangular solves and reconstruction for all requested blocks. The factor column includes determinant reconstruction. Whole-call times also include congruence intersection and any fallback. Timings in the table above use the plain binary.

| Bits | Width | Factor, ms | RHS, ms | Whole call, ms |
|---:|---:|---:|---:|---:|
| 4 | 1 | 0.231 | 0.046 | 0.496 |
| 4 | 2 | 0.240 | 0.048 | 0.516 |
| 4 | 4 | 0.235 | 0.090 | 0.477 |
| 4 | 8 | 0.284 | 0.177 | 0.802 |
| 32 | 1 | 1.045 | 0.239 | 1.537 |
| 32 | 2 | 1.150 | 0.274 | 1.804 |
| 32 | 4 | 1.073 | 0.538 | 1.769 |
| 32 | 8 | 1.118 | 1.091 | 2.392 |

Narrow blocks save speculative RHS work. Widths one and two are close on the 40 × 40, 32-bit plain sweep. Width four wins on its 4-bit counterpart. The dispatcher starts with one column and reuses the factors for up to twelve probes. A wider optimum on a particular family remains possible. FLINT retains an advantage on several small and low-bit inputs. The thresholds above are supported by these measured families and are not claimed to minimize runtime for all integer inputs.
