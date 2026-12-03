# A certified Las Vegas experiment for square row HNF

Given a nonsingular integer matrix A, recover a basis of its row lattice L by imposing one scalar congruence at a time. Call `projection_hnf::row_hnf_projection(&a, &mut rng, width)` with positive width. It returns the HNF, number of probes examined, and whether the deterministic fallback ran. The general driver still handles arbitrary shapes and ranks. This experiment returns the normal form only.

The measurements below record the first implementation. The [current implementation and benchmarks](HNF-PUSH.md) cover content removal, retained modular factors, adaptive probes and default dispatch.

## Why a projection reveals part of the row lattice

Put d = |det A|. For a random integer column b, solve Aw = db. Every row of A annihilates w modulo d. Start with H = I. At every stage impose the new constraint on rows yH by forming the kernel basis T for y(Hw) ≡ 0 mod d. Replace H by TH and reduce above its pivots. The new lattice still contains L. Update its index by multiplying by det T. As soon as the index reaches d, the containment must be equality. This proves correctness for every choice of probes.

For A = diag(2,6), d = 12. Choosing b first as the first unit vector gives w = (6,0) transposed. The constraint says that the first coordinate must be even. Choosing the second unit vector next gives w = (0,2) transposed and requires the second coordinate to be divisible by six. The index grows from 1 to 2 to 12. Repeating the first probe instead gives index gain one, which the algorithm detects.

## Constructing one congruence kernel

Write u = Hw and set g_n = d. Scan backwards with g_j = gcd(u_j, g_{j+1}) and retain the Bézout coefficient s_j satisfying s_j u_j ≡ g_j mod g_{j+1}. The pivot in column j is p_j = g_{j+1}/g_j. Starting row i with diagonal p_i leaves a residual r = p_i u_i divisible by g_{i+1}. For each subsequent column j choose the least nonnegative residue of −(r/g_j)s_j modulo p_j, then add that entry times u_j to r. This makes r divisible by g_{j+1}. At the end every constructed row annihilates u modulo d. The diagonal product telescopes to d/g_0, the size of the image of the character. Hence the rows span the full kernel. The residue choices give its HNF directly.

The first implementation drew a block of unsigned 64-bit probe entries and uses the existing shared Bareiss solve to obtain d and all numerator columns together. It stops intersecting upon certification. If the block runs out, it reuses d in the deterministic modular square kernel. Even a trial that certifies after one probe pays for the full block solve.

## Original measurements

To repeat this historical run using the original crate version, run `python benchmarks/projection.py my-projection.csv` from the crate root with python-flint 0.9.0 and FLINT 3.6.0 installed. Each cell is the median whole-call time in milliseconds across two input matrices and five measured calls per matrix after one warm-up. Each method receives the same matrices. The benchmark advances a seeded random state between calls, uses four probes per block, and times probe generation, solving, certification and fallback. Seeding, decoding and output checks occur outside the Rust timer. FLINT timing includes the Python binding call. Method order is shuffled reproducibly per input. Bits describes the generator before optional doubling. See the [raw observations](../benchmarks/projection.csv) and [benchmark environment](../benchmarks/BASELINE.md).

| Family | Dimension | Bits | General | Projection | FLINT | Fallbacks / 10 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 8 | 4 | 0.048 | 0.027 | 0.004 | 0 |
| dense | 8 | 32 | 0.078 | 0.044 | 0.063 | 0 |
| dense | 16 | 4 | 0.325 | 0.173 | 0.039 | 0 |
| dense | 16 | 32 | 0.794 | 0.341 | 0.126 | 1 |
| dense | 24 | 4 | 1.131 | 0.514 | 0.165 | 3 |
| dense | 24 | 32 | 4.128 | 0.971 | 0.541 | 1 |
| dense | 40 | 4 | 5.780 | 1.758 | 2.067 | 1 |
| dense | 40 | 32 | 50.316 | 5.538 | 3.690 | 1 |
| twice-dense | 8 | 4 | 0.048 | 0.085 | 0.004 | 10 |
| twice-dense | 8 | 32 | 0.088 | 0.131 | 0.020 | 10 |
| twice-dense | 16 | 4 | 0.321 | 0.423 | 0.038 | 10 |
| twice-dense | 16 | 32 | 0.795 | 0.999 | 0.126 | 10 |
| twice-dense | 24 | 4 | 1.045 | 1.243 | 0.160 | 10 |
| twice-dense | 24 | 32 | 4.182 | 4.529 | 0.508 | 10 |
| twice-dense | 40 | 4 | 5.971 | 6.384 | 2.535 | 10 |
| twice-dense | 40 | 32 | 51.092 | 52.259 | 3.731 | 10 |

On these dense inputs 73 of 80 trials certified. Doubling every entry gives a useful structural control. The quotient maps onto (Z/2)^n. Its 2-primary part requires at least n generators, whereas four cyclic characters can detect at most four independent binary directions. With n > 4, certification from four characters is impossible. All 80 such trials paid for fallback. These two-seed timings justify keeping the backend independently selectable. A cheap next experiment is to screen rank modulo two before the solve. A nullity greater than the probe budget proves in advance that the block cannot certify. An independent-seed sweep should measure the cost of the screen as well as the avoided fallbacks.

## Relation to research algorithms

[Birmpilis, Labahn and Storjohann](https://arxiv.org/abs/2209.10685) give a Las Vegas cubic algorithm for nonsingular square HNF with multiplier. [Labahn and Storjohann](https://arxiv.org/abs/2605.07784) compute a Hermite basis for a lattice of relations. This crate experiment uses an elementary character intersection with an exact index certificate and a fraction-free solve. The timings above measure this implementation. They do not benchmark either paper's full algorithm or establish its asymptotic complexity.
