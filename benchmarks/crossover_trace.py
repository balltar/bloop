"""Record top-level FLINT dispatch and glibc malloc/realloc calls on Linux."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import flint
from baseline import encode, generate


def run(old, new, output):
    """Record top-level FLINT dispatch and glibc malloc/realloc calls on Linux."""
    assert flint.__FLINT_VERSION__ == "3.6.0"
    directory = Path(__file__).resolve().parent
    maps = Path("/proc/self/maps").read_text().splitlines()
    library = next(line.split()[-1] for line in maps if "/libflint" in line)
    with tempfile.TemporaryDirectory() as tmp, open(output,"w",newline="") as f:
        tracer = str(Path(tmp)/"trace.so")
        subprocess.run(["cc","-O2","-shared","-fPIC",directory/"crossover_trace.c",
                        "-ldl","-o",tracer],check=True)
        env = dict(os.environ, LD_PRELOAD=tracer, ZZ_FLINT_SO=library)
        writer = csv.writer(f)
        writer.writerow("seed bits actual_bits flint_entry method malloc realloc".split())
        for seed in (101,907,1723,3761):
            for bits in (4,32):
                a = generate(20,24,8,bits,seed)
                trace = subprocess.run([sys.executable,"-c",
                    f"from baseline import generate; generate(20,24,8,{bits},{seed}).hnf()"],
                    cwd=directory,env=env,text=True,capture_output=True,check=True)
                entry = trace.stderr.splitlines()[0]
                assert entry in ("classical","pernet_stein")
                rows = [row for row in a.hnf().tolist() if any(row)]
                data = encode(a)+"\n"+encode(flint.fmpz_mat(len(rows),24,sum(rows,[])))
                for name,exe in [("old",old),("new",new)]:
                    sample = subprocess.run([exe,"general","0"],env=dict(env,ZZ_COUNT="1"),
                        input=data,text=True,capture_output=True,check=True)
                    marks,allocations,resizes = map(int,sample.stderr.strip().split(","))
                    assert marks==2
                    writer.writerow([seed,bits,max(abs(int(x)).bit_length() for x in a.entries()),
                                     entry,name,allocations,resizes])


if __name__=="__main__":
    run(*sys.argv[1:])
