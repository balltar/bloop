# How zzmat arrived at its HNF algorithms

Read this alongside the [current dispatch diagram](../README.md#how-row-hnf-runs). The diagram tells you what executes today. This history records what question each version answered, which observation prompted a change, and what evidence would justify the next one.

## Begin with a proof you can run

Selecting a nonsingular square block B turns a rectangular row problem into a square one. Suppose the selected rows, with columns temporarily reordered, are [B | F], and the square HNF is K = U B. What becomes of the other columns? Solve B X = F and compute K X. Since K X = U F, the answer is integral even when X is rational. This lets the form-only path extend the basis without materializing U.

Our first solver made that proof executable using Cramer's rule. For B of size n × n and F of size n × k it computed one denominator determinant and nk replacement-column determinants. This was easy to inspect, used integer arithmetic throughout, and gave each answer entry an independent formula. At that point we had a definition of the right output and an oracle for future solvers.

## Establish what counts as the same answer

Inserting (1,1) after the basis row (0,2) once returned the identity. Both Rust drivers used the same insertion helper and could agree on that answer. The determinant of the input has absolute value two: the claimed answer had changed the lattice. The fix inserts an earlier pivot before applying suffix-only Bézout operations. Two further cases showed how modular probes could hide a leading entry or miss every nonzero entry. Exact insertion now supplies a fallback. That work preceded speed tuning because a fast path can silently return a plausible HNF of a different lattice.

The [FLINT integration test](../tests/flint_corpus.rs) stores independent canonical answers for 2,151 matrices. Ordinary cargo test checks general row HNF, column HNF and insertion against them. For performance runs we also compare every computed Rust result with FLINT on that very input, outside the timed region.

## Measure the whole operation before choosing a kernel

The [first release benchmark](../benchmarks/BASELINE.md) used 28 dense matrices, two seeds per family, with separate instrumented and uninstrumented builds. Wide inputs made the cost of Cramer's formula visible. A 16 × 32 full-row-rank input leaves 16 right-hand sides for a 16 × 16 core. Computing its missing columns called for 257 determinants. The common-denominator solve consumed roughly 94% of general HNF time. On a 24 × 24 full-rank input there are no missing columns in that path. For its 32-bit family, square modular HNF consumed 64%. We chose the shared solve first because both Rust drivers paid for repeated determinants on wide inputs.

## 27 November 2026 · Eliminate once across the entire right-hand side

**Contract.** Input B is a nonsingular integer n × n matrix; F is an integer n × k matrix. Output d = |det B| and integer N of size n × k satisfy B N = d F. Existing callers depend on the positive determinant convention, including for a zero-width F.

**Change.** The implementation in [solve.rs](../src/solve.rs) applies Bareiss elimination once to [B | F]. At a pivot p, a trailing entry becomes (p aᵢⱼ − aᵢₖ aₖⱼ)/q, where q is the preceding pivot (initially one). The minor identity behind Bareiss elimination gives exact division. A pivot swap moves the attached RHS entries too. The transformed system is T X = G. Its final pivot determines d up to sign. Back-substitute in T N = d G: Cramer's rule guarantees the divisions are exact because d X is integral. The determinant and solve share the elimination kernel. This revision also uses GMP exact division and a multiply-subtract update in that kernel, so the before/after timings cover those changes together.

**By hand.** Take B with rows (2,1), (1,2) and F with rows (1,4), (0,5). Eliminating the first column sends the second augmented row to (0,3 | −1,6). Here d = 3. Back-substitution gives N with rows (2,3), (−1,6). Multiplication recovers 3F. The same pivot sequence served both columns. The old calculation needed five determinants for this two-column example.

**Verification.** A solver regression forces a pivot swap after the first elimination step, checks a negative determinant, compares every numerator against its signed Cramer determinant and checks B N = d F. Another covers empty systems and empty RHS blocks. The default corpus and both profiled and plain release tests exercise the HNF callers.

**End-to-end result.** Representative medians in milliseconds; ten plain calls per cell over two seeds. FLINT is the control from the second run. Full raw samples: [before](../benchmarks/baseline.csv) and [after](../benchmarks/shared-solve.csv).

| Shape, rank, actual maximum bits | General before → after | Pernet–Stein before → after | FLINT |
|---|---:|---:|---:|
| 16 × 32, rank 16, 32 bits | 46.599 → 3.008 | 37.299 → 3.074 | 3.246 |
| 24 × 24, rank 24, 32 bits | 7.973 → 7.765 | 31.321 → 13.219 | 0.546 |
| 24 × 12, rank 12, 32 bits | 1.386 → 1.499 | 1.679 → 1.129 | 0.080 |
| 20 × 24, rank 8, 34 bits | 3.883 → 1.841 | 2.207 → 0.980 | 0.769 |

The wide general path improved 15.5×. Its solve share fell from 94% to 16%. The tall general path measured slightly slower, and the square general path moved little. Two inputs per family and separate timing sessions limit conclusions about small differences, including the narrow margin against FLINT on wide 32-bit input. The benchmark measures dense form-only calls on one host.

**What the result suggests next.** On the same wide 32-bit family the general driver now spends 41% in modular profile search and 32% in the square HNF. Test ending the prime scan as soon as the observed rank equals the dimension upper bound, then rerun the entire sweep. The Pernet–Stein square 32-bit profile points elsewhere: cofactor kernel construction now takes 73%. These are proposed experiments. Keep this entry and the original CSVs when recording their outcomes.

## Recording the next refinement

Append a dated entry here when a change lands. Include the motivating input or counterexample, the old algorithm and its cost, the invariant the replacement preserves, and a worked case or regression test. Keep each benchmark run under its own filename and link both measurements. Record a workload that benefited, a control that did little or regressed, and the next question the data raises. Use the [benchmark instructions](../benchmarks/BASELINE.md#reproduce) to run the same experiment.

## 27 November 2026 · Stop probing when full rank is certified

**Observation.** After sharing the fraction-free solve, modular profile discovery accounted for about two fifths of the general driver's time on the wide 32-bit family. The row driver was reducing the transpose and searching for independent columns over all 24 primes, even when the first prime had already proved full rank.

**Change and invariant.** For an m × n input, rank over a prime field is at most rational rank, which is at most min(m,n). Once a prime attains that upper bound the inequalities are equalities. The previous algorithm kept the first basis on ties, so all subsequent iterations would return exactly the same indices. Row and column discovery now use the same stopping rule. If a prime hides a pivot, the scan continues. For example, diag(101,1) has rank one modulo 101 and rank two modulo 103. The existing exact fallback and insertion handle incomplete modular profiles.

**Measurement.** We reran the previous implementation immediately before editing, then reran the same 28 matrices after the change. Run `python benchmarks/compare.py benchmarks/rank-before.csv benchmarks/rank-after.csv` to print all families, including the independent FLINT and Pernet–Stein controls. The CSVs include raw samples. Each displayed time is the median of ten uninstrumented calls.

| Shape, rank, actual bits | General before → after (ms) | FLINT after (ms) | Rank-search share before → after |
|---|---:|---:|---:|
| 16 × 32, 16, 32 | 2.927 → 1.866 | 3.278 | 42% → 7% |
| 24 × 12, 12, 32 | 1.530 → 0.950 | 0.072 | — |
| 24 × 24, 24, 32 | 7.724 → 6.642 | 0.545 | 19% → 3% |
| 20 × 24, 8, 34 | 1.968 → 1.802 | 0.743 | 58% → 58% |

The rank-eight control cannot reach its dimension bound of 20. Its measured timing difference does not demonstrate a saving from early exit. The benchmark uses two seeds per family and separate before/after runs on a shared host. The wide 32-bit family is a competitive result; other shapes and bit sizes give different rankings.

**Next experiment.** In the general driver the modular square-HNF kernel now takes 80% on 24 × 24, 32-bit inputs and 51% on 16 × 32, 32-bit inputs. Time its Bézout calculation, two-row update and centered modular reduction separately. The generic two-row loop clones both input entries and forms four bigint products at each column. Try a scratch-reusing multiply-add kernel if those operations dominate. Keep this sweep as the control before changing dispatch thresholds.

## 27 November 2026 · Pay for centered reduction only when an entry needs it

**Measure inside the square kernel.** For the general driver, 24 × 24 and 32-bit entries, the initial profile put about 40% of square time in centered reduction after a two-row update, 21% in the update itself and 3% in its Bézout calculation. The remainder includes pivot normalization, reduction above pivots, and profiling overhead. The three new CSV columns are subdivisions of the inclusive square counter. Adding them to that counter would double-count time.

**What changed.** At a pivot with modulus R, set h = floor(R/2). The canonical interval is (h − R, h]. The old path cloned the input, reduced it and recomputed h for each entry. Both orientations now compute the endpoints once per pivot, keep entries already in that interval, and reduce the others in place. For R = 6 this keeps +3 and sends −3 to +3; for R = 5 it keeps both −2 and +2. The same integer representative reaches the following elimination step. A regression test compares signed inputs at and beyond these boundaries, including R = 1.

**Outcome.** On the 24 × 24, 32-bit general path, median instrumented centered reduction fell from 2.059 to 0.747 ms; inclusive square time fell from 5.267 to 3.745 ms. Plain whole-call medians on the same family were 6.451 → 5.308 ms, with FLINT at 0.542 ms in the after run. The 16 × 32, 32-bit general path measured 1.977 → 1.571 ms (FLINT 3.373 ms), whereas 8 × 8 at 32 bits moved only from 0.142 to 0.136 ms. These are two seeds per family in separate timing sessions. The unmodified FLINT control itself varied between sessions. Column HNF shares the centered reduction implementation; only row HNF was timed. [Before](../benchmarks/square-before.csv) · [After](../benchmarks/square-after.csv)

**Next experiment.** In the 24 × 24 profile the two-row update now costs about 1.0 ms. Try scratch-reusing GMP multiply-adds there, then time the whole general driver again.

**Research alternative for a nonsingular square core.** Our core uses exact Bézout updates and shrinking-modulus elimination. Our general driver uses deterministic prime probes and exact insertion. Birmpilis–Labahn–Storjohann give a Las Vegas cubic HNF algorithm for nonsingular integer matrices. Labahn–Storjohann's 2026 preprint computes a Hermite basis for a lattice of relations and specializes to square HNF near matrix multiplication cost in bit complexity. Its Smith massager represents lattice membership by column congruences. A successful run certifies its answer; a failed randomized attempt can be retried. These are candidates for a separate square-core backend, and this timing sweep contains no run of either research algorithm. [Cubic HNF paper](https://arxiv.org/abs/2209.10685) · [Relation-lattice preprint](https://arxiv.org/abs/2605.07784)

## Read FLINT's dispatch before changing another row operation

On a 24 × 24 input with 32-bit entries, FLINT 3.6.0 dispatches to Pernet–Stein. When its modular rank probe finds full column rank, its size cutoff selects the minors kernel. A 24 × 24 matrix with 4-bit entries goes through classical elimination. In the minors kernel, when the gcd equals the absolute pivot, FLINT clears the target by a single row subtraction. [Dispatch](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf.c) · [Pernet–Stein](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_pernet_stein.c) · [Minors](https://github.com/flintlib/flint/blob/v3.6.0/src/fmpz_mat/hnf_minors.c)

We adopted the same algebraic shortcut inside our shrinking-modulus row kernel. When the pivot divides the target, subtract the exact multiple and reduce only the changed row. The pivot row needs no rewrite. We also skip column reconstruction's rational solve when the chosen minor already contains every column. In the paired baseline sweep, whole-call 32-bit medians moved from 5.502 to 4.314 ms at 24 × 24, 0.798 to 0.610 ms at 24 × 12, and 1.561 to 1.397 ms at 16 × 32. The rank-eight control stayed near 1.69 ms. These numbers measure both changes together. [Before](../benchmarks/row-update-before.csv) · [After](../benchmarks/row-update-after.csv)

The remaining square gap motivated building a second backend with a different cost profile. The [projection experiment](PROJECTION-HNF.md) explains the index certificate, a hand example, the raw timings, and a family where every trial falls back.

## 27 November 2026 · Reuse modular factors and select a kernel by shape

The doubled-input failure first suggested a parity screen. The scalar identity gave a better answer: divide out positive content, solve on the primitive matrix, and scale back. Retained Bareiss factors made incremental probes possible. Replacing large arithmetic with word-prime LU and exact signed CRT reconstruction then cut the dominant square cost. Generator insertion also changed character once it retained the existing basis and canonicalized only the affected suffix, making it the faster first choice for rectangular inputs in the tuned range.

On four fresh seeds the 40 × 40, 32-bit dense default moved from 49.606 to 1.366 ms (FLINT 3.707 ms), and doubling those inputs cost 1.480 ms with the new default. The 20 × 24 rank-eight product moved from 1.761 to 0.116 ms (FLINT 0.773 ms). At 4 bits on the latter family FLINT still led, 0.032 to 0.071 ms. See [the derivation, dispatch, stage breakdown and complete results](HNF-PUSH.md).

## 27 November 2026 · Why the rank-eight timing reversed at low bit sizes

The FLINT 3.6.0 dispatcher chose classical elimination on our low-bit generator products and Pernet–Stein on the high-bit products. Our insertion kernel used arbitrary-precision allocation on both. On four tuning inputs its largest stored updates were 36–60 bits for the former and 472–503 for the latter. A checked native insertion path, with an exact restart from a completed prefix when necessary, turned the low-bit rank-eight result from 60.68 µs into 13.75 µs on eight fresh seeds. FLINT took 29.03 µs. Reusing a temporary reduced allocations on the high-bit path, where elapsed times changed much less. The [complete chapter](INSERTION-CROSSOVER.md) includes the FLINT trace, arithmetic invariants, rejected variants, all measured controls and reproduction commands.

## Round 3 · Smith reduction with and without a change of basis

Round 2 mirrored each elementary operation to produce both basis changes. Once we timed the two APIs separately, two different opportunities emerged. With only factors requested, one compact HNF often exposed unit columns whose rows and columns could be discarded. With both changes of basis requested, preserving those operations was essential. We reduced their cost by reusing integer storage and skipping work on known zeros. Carrying the identity through a preliminary HNF helped medium dense squares in the pilot. Applying that step to small rectangles added overhead. The [Round 3 chapter](SMITH-BENCHMARKS.md) records the dispatch, fresh-seed controls and remaining gaps.

## Round 4 · Why scrambling the same diagonal changed the cost

The diagonal control paid for copying a whole matrix to normalize a short vector. Checked word gcd/lcm repairs removed that cost. The scrambled chain needed a different idea. Reordering columns and running unrestricted word elimination gave inconsistent pilot results. Once binary rank exposed a large even part, a small exact determinant let us recover the factors locally at each prime. On eight fresh inputs this reduced factor time from 43.15 to 15.42 µs, with FLINT at 24.87 µs. Local factors alone do not give integral changes of basis. Sorting augmented rows before insertion and clearing divisible triangular rows reduced witness time from 97.00 to 85.55 µs, with FLINT at 49.46 µs. The [final chapter](SMITH-ROUND4.md) gives the argument, limits, full controls and verification procedure.
