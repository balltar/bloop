"""Regenerate hnf.txt with python-flint 0.9.0 (FLINT 3.6.0)."""
import itertools
from pathlib import Path
import random

from flint import __FLINT_VERSION__, fmpz_mat


def matrices():
    """Yield reproducible input matrices for each shape, coefficient size and seed."""
    for m, n in [(2, 2), (3, 2), (2, 3)]:
        for entries in itertools.product(range(-1, 2), repeat=m * n):
            yield fmpz_mat(m, n, entries)

    rng = random.Random(101)
    for m in range(8):
        for n in range(8):
            for r in range(min(m, n) + 1):
                for scale in (1, 101, 2**160 - 1):
                    u = fmpz_mat(m, r, [rng.randint(-5, 5) for _ in range(m * r)])
                    v = fmpz_mat(r, n, [rng.randint(-5, 5) for _ in range(r * n)])
                    yield scale * (u * v)


def compact_row_hnf(a):
    """Compute FLINT row HNF and drop its trailing zero rows while preserving the ambient column count."""
    rows = [row for row in a.hnf().tolist() if any(row)]
    return fmpz_mat(len(rows), a.ncols(), [x for row in rows for x in row])


def encode(a):
    """Serialize dimensions and row-major coefficients for the Rust worker or fixture decoder."""
    return " ".join(map(str, [a.nrows(), a.ncols(), *a.entries()]))


if __name__ == "__main__":
    assert __FLINT_VERSION__ == "3.6.0"
    with Path(__file__).with_name("hnf.txt").open("w", encoding="ascii", newline="\n") as fixture:
        for a in matrices():
            h = compact_row_hnf(a)
            k = compact_row_hnf(a.transpose()).transpose()
            print(encode(a), encode(h), encode(k), sep=" | ", file=fixture)
