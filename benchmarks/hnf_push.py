"""Compare old/new release workers on identical FLINT-checked matrices."""
import argparse
import csv
import random
import subprocess
from time import perf_counter_ns

import flint
from baseline import encode, generate


def matrices(seeds, boundary=False):
    """Yield reproducible input matrices for each shape, coefficient size and seed."""
    for seed in seeds:
        for bits in (4, 32):
            for n in ((4, 64) if boundary else (8, 16, 24, 40)):
                a = generate(n, n, n, bits, seed)
                yield "dense", bits, seed, a
                yield "doubled", bits, seed, 2 * a
                if n in (16, 40, 64):
                    # Distinct columns become equal in pairs mod 2, even
                    # though the content of the whole matrix is usually one.
                    b = flint.fmpz_mat(a)
                    for i in range(n):
                        for j in range(1, 12, 2):
                            b[i,j] = 2*a[i,j] + a[i,j-1]
                    yield "six-parities", bits, seed, b
            if boundary: continue
            for m,n,r in ((24,12,12),(16,32,16),(20,24,8),(24,24,12)):
                yield "general", bits, seed, generate(m,n,r,bits,seed)


def run(args):
    """Compare old/new release workers on identical FLINT-checked matrices."""
    assert flint.__FLINT_VERSION__ == "3.6.0"
    flint.ctx.threads = 1
    with open(args.csv, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("family m n bits seed method trial ns probes fallback".split())
        for family,bits,seed,a in matrices(args.seeds,args.boundary):
            ref = a.hnf()
            rows = [row for row in ref.tolist() if any(row)]
            data = encode(a) + "\n" + encode(flint.fmpz_mat(len(rows),a.ncols(),sum(rows,[])))
            methods = ["old","new","flint"]
            if family != "general": methods.append("old-projection")
            if args.widths and family != "general":
                methods += ["batch1","batch2","batch4","batch8"]
            random.Random(seed+a.nrows()+bits).shuffle(methods)
            for method in methods:
                prefix = [family,a.nrows(),a.ncols(),bits,seed,method]
                if method == "flint":
                    for i in range(args.trials+1):
                        start = perf_counter_ns()
                        h = a.hnf()
                        elapsed = perf_counter_ns()-start
                        assert h == ref
                        del h
                        if i: writer.writerow(prefix+[i,elapsed,"",""])
                else:
                    cmd = [args.old if method.startswith("old") else args.new,
                           "projection" if method.startswith("batch") or method=="old-projection" else "general",
                           str(args.trials), str(415+seed)]
                    if method.startswith("batch"): cmd.append(method[5:])
                    output = subprocess.check_output(cmd,input=data,text=True)
                    for i,line in enumerate(output.splitlines(),1):
                        fields = line.split(",")
                        writer.writerow(prefix+[i]+fields+[""]*(3-len(fields)))
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old","new","csv"): parser.add_argument(name)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101,907])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--widths", action="store_true")
    run(parser.parse_args())
