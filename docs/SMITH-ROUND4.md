# Round 4 · Where a scrambled Smith diagonal costs time

A matrix with invariant factors 1, 2, 12 and 24 (three copies each) is easy to write down. After integral row and column shears, those factors are hidden. Round 3 recovered them by computing a compact HNF, discarding unit pivots and reducing the rest. That worked especially well on deficient inputs. On the scrambled squares, a substantial nonunit block survived.

## From the integer determinant to local factors

For a nonsingular square integer matrix, the product of the invariant factors is the absolute determinant. At a prime p, reduction modulo p detects exactly how many factors are prime to p. The same idea works recursively over a prime power. The local-to-global approach follows Dumas, Saunders and Villard, *On Efficient Sparse Integer Matrix Smith Normal Form Computations* (2001). This implementation obtains the prime support from an exact determinant on small dense matrices. [Paper](https://ljk.imag.fr/membres/Jean-Guillaume.Dumas/Publications/valence.pdf)

1. For nondiagonal squares of order 8 through 16, a binary nullity of at least floor(n/2) on the primitive input triggers the attempt. Compute the absolute determinant by checked fraction-free Bareiss elimination. A zero determinant or arithmetic overflow returns control to the general Hermite path.
2. Divide the determinant by the primes up to 31. Continue locally only if the entire determinant factors over those primes and each prime power fits in a 32-bit unsigned integer.
3. For each exact prime power p^e in the determinant, work modulo p^e. If an entry in the active block is a unit, move it to the leading position. Multiplying a target row by that pivot and subtracting a multiple of the pivot row clears the pivot column by invertible operations. Column shears can then clear the pivot row without changing the residual block.
4. If the active block has no unit, every entry is divisible by p. Divide the active block and the modulus by p. Each remaining invariant factor receives one power of p. When precision is exhausted, the determinant valuation bounds the exponent of every individual factor by e.
5. Multiply the local powers coordinate by coordinate in increasing valuation order, check their product against the exact determinant and restore any original common content. For diag(2,6,30), the contributions are (2,2,2), (1,3,3) and (1,1,5). Their coordinatewise product recovers (2,6,30).

## The explicit decomposition

The witness algorithm retains integral row and column operations throughout. For selected medium squares with large binary nullity it inserts rows of the augmented matrix [A I] in increasing order of their total coefficient bit lengths. Reordering a whole augmented row preserves the left multiplier. In the resulting upper echelon block, a pivot that divides entries to its right can clear them by column shears. The corresponding columns of V receive the same updates. If a later pivot fails the divisibility test, ordinary Smith reduction continues from the partially cleared matrix.

For small rectangles with both dimensions between two and six, checked word Euclidean reduction can produce either result directly. For a small diagonal matrix the witness routine can also use this kernel. A failed checked operation abandons the private copy. Larger intermediates go through the arbitrary-precision implementation. The factor-only diagonal routine first compacts the nonzero absolute entries into a vector, tries checked gcd/lcm exchanges, and repeats the exchanges with arbitrary precision if necessary.

Pilot experiments used seeds 101, 907 and 193. An extra classical HNF pass, a broad speculative word kernel, nearest-projection row shortening and reordering the pivot columns all added overhead or gave inconsistent gains. The fresh inputs below were reserved until after the dispatch choices.

## Paired benchmark

Each cell is a median in microseconds across eight fresh seeds with seven timed calls per seed, after one discarded warm-up. All methods receive identical inputs. Witness timings include both multipliers. The native FLINT output matrices are preallocated, its timer includes the ctypes crossing, and the Rust APIs allocate their outputs. Verification runs after timing. The host was an AMD EPYC 9V74 with Rust 1.85.1, python-flint 0.9.0 and FLINT 3.6.0. See the [Round 3 methodology](SMITH-BENCHMARKS.md) and [all 3,360 samples](../benchmarks/smith-round4-heldout.csv).

| Family | Shape | Factors R3 | Factors R4 | Factors FLINT | Witness R3 | Witness R4 | Witness FLINT |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | 6 × 6 | 3.21 | 1.00 | 3.35 | 6.89 | 5.85 | 8.26 |
| dense | 8 × 8 | 21.01 | 21.03 | 40.11 | 52.03 | 45.11 | 45.12 |
| dense | 12 × 12 | 21.54 | 21.48 | 22.78 | 67.11 | 66.63 | 50.49 |
| dense | 16 × 16 | 80.34 | 80.23 | 90.98 | 250.68 | 253.03 | 211.68 |
| dense | 12 × 8 | 17.27 | 18.16 | 16.79 | 58.76 | 58.00 | 44.48 |
| dense | 8 × 12 | 21.43 | 21.65 | 31.70 | 50.12 | 48.11 | 65.22 |
| deficient | 12 × 14 | 28.58 | 28.86 | 89.53 | 65.16 | 61.82 | 409.02 |
| scaled | 12 × 12 | 29.62 | 29.95 | 23.22 | 71.70 | 68.67 | 53.39 |
| diagonal | 12 × 12 | 6.31 | 0.91 | 1.50 | 29.41 | 21.16 | 9.86 |
| mixed-chain | 12 × 12 | 43.15 | 15.42 | 24.87 | 97.00 | 85.55 | 49.46 |

The largest remaining gap on the target family is constructing the two integral multipliers. The local computation already wins on the diagonal alone. The sweep ends at order 16, so it cannot establish a crossover for large matrices.

To reproduce, follow the two-build commands in the Round 3 chapter using `benchmarks/reference/smith-round3.rs` as the baseline source. The current crate provides the new executable. Run the same comparison script with `--seeds 71 229 419 733 1237 1867 2203 2741 --trials 7`. Use a fresh output filename.

## What the tests establish

- Every production library function body ran in the all-features test suite. Generic instantiations are aggregated by source location. The count excludes benchmarks, test helpers, and trait declarations without bodies. Rust documentation covers modules and functions in the library, binaries, examples and tests, including private functions and methods.
- Isolated tests compare pair updates to explicit scalar formulas, exercise signed modular residues and half-open ranges, force checked overflow, and verify partial triangular clearing before fallback. Exhaustive tests on 625 two-by-two matrices compare local factors, checked Euclidean output and determinant against independent two-by-two formulas. Larger scrambled known-factor tests exercise composition across kernels.
- The HNF corpus still compares 2,151 matrices against FLINT. The separate SNF timing runner validates every result and independently checks both unimodular determinants and the full product for each witness.
- `SmithDecomposition::verifies(&original)` checks dimensions, diagonality, signs, divisibility, trailing zeros, both determinants and the product. A single-bit corruption test damages a kernel coordinate of U so the product still equals D. The determinant check catches it. Verification needs a trusted original input and detects an invalid decomposition. A change to another valid pair of multipliers can legitimately pass.

For a repeatable documentation and execution audit, run from the crate root:

```sh
python -m pip install tree-sitter==0.27.0 tree-sitter-rust==0.24.2
python tools/audit_rust.py
RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc --all-features --document-private-items --no-deps
cargo test --all-features
# With cargo-llvm-cov installed, export source-based coverage from the same tree.
cargo llvm-cov --all-features --lib --tests --json --output-path coverage.json
python tools/audit_rust.py --coverage-json coverage.json
```

A passing execution audit means that each production function was reached. The arithmetic identities, boundary cases and independent certificates provide the stronger checks of its results. Some orchestration and fallback paths are exercised through their callers.
