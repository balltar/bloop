"""Run from the crate root using python-flint 0.9.0. Write individual samples."""
import argparse
import csv
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

import flint
from flint import fmpz_mat


def encode(a):
    """Serialize dimensions and row-major coefficients for the Rust worker or fixture decoder."""
    return " ".join(map(str, [a.nrows(), a.ncols(), *a.entries()]))


def generate(m, n, r, bits, seed):
    """Generate a seeded dense matrix or a product through an inner dimension r."""
    rng = random.Random(seed)
    def dense(rows, cols, b):
        """Draw a dense block with signed entries of up to b bits."""
        maximum = (1 << b) - 1
        return fmpz_mat(rows, cols, [rng.randint(-maximum, maximum) for _ in range(rows * cols)])
    if r == min(m, n):
        return dense(m, n, bits)
    return dense(m, r, bits // 2) * dense(r, n, bits - bits // 2)


def workers(directory):
    """Build plain and instrumented workers and retain a separate executable for each."""
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target")).resolve()
    result = {}
    for profile in (False, True):
        cmd = ["cargo", "build", "--release", "--locked", "--example", "baseline_worker"]
        if profile:
            cmd += ["--features", "bench-profile"]
        subprocess.run(cmd, check=True)
        result[profile] = directory / ("profile" if profile else "plain")
        shutil.copy2(target / "release/examples/baseline_worker", result[profile])
    return result


def run(path):
    """Run from the crate root using python-flint 0.9.0. Write individual samples."""
    assert flint.__FLINT_VERSION__ == "3.6.0"
    flint.ctx.threads = 1
    stages = ["profile", "determinants", "square", "solve", "kernel", "insertion", "bezout", "row_pair", "center"]
    shapes = [(8, 8, 8), (16, 16, 16), (24, 24, 24), (24, 12, 12),
              (12, 24, 12), (16, 32, 16), (20, 24, 8)]
    with tempfile.TemporaryDirectory() as temp, path.open("w", newline="") as f:
        binaries = workers(Path(temp))
        writer = csv.writer(f)
        writer.writerow(["m","n","rank","nominal_bits","actual_bits","seed","method","run","ns",*stages])
        for m,n,r in shapes:
            for bits in (4,32):
                for seed in (101,907):
                    a = generate(m,n,r,bits,seed)
                    assert a.rank() == r
                    actual = max(abs(int(x)).bit_length() for x in a.entries())
                    prefix = [m,n,r,bits,actual,seed]
                    ref = a.hnf()
                    rows = [row for row in ref.tolist() if any(row)]
                    expected = fmpz_mat(r,n,[x for row in rows for x in row])
                    data = encode(a) + "\n" + encode(expected)
                    methods = ["flint","general","ps","general-profile","ps-profile"]
                    random.Random(seed+m+n+bits).shuffle(methods)
                    for method in methods:
                        if method == "flint":
                            for i in range(6):
                                start = perf_counter_ns()
                                out = a.hnf()
                                elapsed = perf_counter_ns() - start
                                assert out == ref
                                del out
                                if i:
                                    writer.writerow([*prefix,method,i,elapsed,*([""]*len(stages))])
                        else:
                            profile = method.endswith("-profile")
                            cmd = [binaries[profile],method.split("-")[0],"3" if profile else "5"]
                            result = subprocess.run(cmd,input=data,text=True,capture_output=True,timeout=300)
                            if result.returncode:
                                raise RuntimeError((prefix,method,result.stderr))
                            for i,line in enumerate(result.stdout.splitlines(),1):
                                writer.writerow([*prefix,method,i,*line.split(","),*(() if profile else [""]*len(stages))])
                    f.flush()
                    print("checked",prefix,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
