"""Time Smith factors and both basis changes against native FLINT 3.6.0 on LP64 Linux."""
import argparse
import csv
import ctypes as C
import random
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns

import flint
from baseline import encode, generate


class Mat(C.Structure):
    """FLINT 3.6.0 fmpz_mat_struct as declared in src/fmpz_types.h."""
    _fields_ = [("entries", C.POINTER(C.c_long)), ("rows", C.c_long),
                ("cols", C.c_long), ("stride", C.c_long)]


def native_library():
    """Bind the exact native library loaded by python-flint."""
    if flint.__FLINT_VERSION__ != "3.6.0" or C.sizeof(C.c_long) != 8:
        raise RuntimeError("requires FLINT 3.6.0 on LP64 Linux")
    path = next(line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                if "/libflint" in line)
    lib = C.CDLL(path)
    p, z, word = C.POINTER(Mat), C.POINTER(C.c_long), C.c_long
    for name, args, result in [
        ("fmpz_mat_init", [p,word,word], None), ("fmpz_mat_clear", [p], None),
        ("fmpz_mat_entry", [p,word,word], z), ("fmpz_set_str", [z,C.c_char_p,C.c_int], C.c_int),
        ("fmpz_mat_snf", [p,p], None), ("fmpz_mat_snf_transform", [p,p,p,p], None),
        ("fmpz_mat_equal", [p,p], C.c_int), ("fmpz_mat_mul", [p,p,p], None),
        ("fmpz_mat_det", [z,p], None), ("fmpz_is_pm1", [z], C.c_int), ("fmpz_clear", [z], None)]:
        f = getattr(lib, name)
        f.argtypes, f.restype = args, result
    return lib


@contextmanager
def matrix(lib, m, n, values=None):
    """Own one native matrix for the duration of a benchmark or verification step."""
    x = Mat()
    lib.fmpz_mat_init(x,m,n)
    try:
        if values is not None:
            for i in range(m):
                for j in range(n):
                    if lib.fmpz_set_str(lib.fmpz_mat_entry(x,i,j), str(values[i,j]).encode(),10):
                        raise ValueError("invalid integer")
        yield x
    finally:
        lib.fmpz_mat_clear(x)


def native_times(lib, a, ref, mode, trials):
    """Time the native call alone, then verify its diagonal and both requested witnesses."""
    m,n = a.nrows(),a.ncols()
    with matrix(lib,m,n,a) as x, matrix(lib,m,n,ref) as expected:
        for run in range(trials+1):
            with ExitStack() as stack:
                d = stack.enter_context(matrix(lib,m,n))
                if mode == "witness":
                    u = stack.enter_context(matrix(lib,m,m))
                    v = stack.enter_context(matrix(lib,n,n))
                    fn, args = lib.fmpz_mat_snf_transform, (d,u,v,x)
                else:
                    fn, args = lib.fmpz_mat_snf, (d,x)
                start = perf_counter_ns()
                fn(*args)
                ns = perf_counter_ns()-start
                assert lib.fmpz_mat_equal(d,expected)
                if mode == "witness":
                    with matrix(lib,m,n) as tmp, matrix(lib,m,n) as product:
                        lib.fmpz_mat_mul(tmp,u,x)
                        lib.fmpz_mat_mul(product,tmp,v)
                        assert lib.fmpz_mat_equal(product,d)
                    det = C.c_long(0)
                    try:
                        for w in (u,v):
                            lib.fmpz_mat_det(C.byref(det),w)
                            assert lib.fmpz_is_pm1(C.byref(det))
                    finally:
                        lib.fmpz_clear(C.byref(det))
                if run:
                    yield ns


def inputs(seed):
    """Generate dense, deficient, scaled, diagonal and scrambled-chain controls."""
    for m,n,r,b in [(6,6,6,4),(8,8,8,24),(12,12,12,4),(16,16,16,8),
                    (12,8,8,12),(8,12,8,12),(12,14,5,12)]:
        yield "dense" if r==min(m,n) else "deficient", generate(m,n,r,b,seed)
    yield "scaled", 6*generate(12,12,12,4,seed)
    rng = random.Random(seed)
    d = flint.fmpz_mat(12,12)
    for i in range(12):
        d[i,i] = rng.choice([-1,1])*rng.choice([0,6,10,15,35,77])
    yield "diagonal", d
    d = flint.fmpz_mat(12,12)
    for i in range(12):
        d[i,i] = 2**(i//3)*3**(i//6)
    for _ in range(48):
        i,j = rng.sample(range(12),2)
        for k in range(12):
            d[i,k] += 2*d[j,k]
        i,j = rng.sample(range(12),2)
        for k in range(12):
            d[k,i] -= d[k,j]
    yield "mixed-chain", d


def run(args):
    """Shuffle method order and save every measured sample after exact checks."""
    if not __debug__:
        raise RuntimeError("benchmark validation requires Python assertions")
    flint.ctx.threads = 1
    lib = native_library()
    with open(args.csv, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("family m n rank max_bits seed mode impl trial ns".split())
        for seed in args.seeds:
            for family,a in inputs(seed):
                ref = a.snf()
                ds = [int(ref[i,i]) for i in range(min(a.nrows(),a.ncols())) if ref[i,i]]
                data = encode(a)+"\n"+" ".join(map(str,ds))
                modes = [(m,i) for m in ("factors","witness") for i in ("before","after","flint")]
                random.Random(seed+a.ncols()).shuffle(modes)
                bits = max(abs(int(x)).bit_length() for x in a.entries())
                for mode,impl in modes:
                    if impl == "flint":
                        times = list(native_times(lib,a,ref,mode,args.trials))
                    else:
                        exe = args.old if impl=="before" else args.new
                        times = list(map(int,subprocess.check_output([exe,mode,str(args.trials)],
                                         input=data,text=True,timeout=90).split()))
                    assert len(times)==args.trials
                    for i,t in enumerate(times,1):
                        writer.writerow([family,a.nrows(),a.ncols(),len(ds),bits,seed,mode,impl,i,t])
                out.flush()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old","new","csv"):
        parser.add_argument(arg)
    parser.add_argument("--seeds",type=int,nargs="+",default=[47,193,487,659,1151,1607])
    parser.add_argument("--trials",type=int,default=7)
    run(parser.parse_args())
