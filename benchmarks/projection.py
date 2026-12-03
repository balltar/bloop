"""Compare complete square HNF calls. See docs/PROJECTION-HNF.md."""
import csv
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns

import flint
from baseline import encode, generate


def run(output):
    """Compare complete square HNF calls. See docs/PROJECTION-HNF.md."""
    assert flint.__FLINT_VERSION__ == "3.6.0"
    flint.ctx.threads = 1
    subprocess.run(["cargo","build","--locked","--release","--example","baseline_worker"],check=True)
    exe = Path(os.getenv("CARGO_TARGET_DIR","target")).resolve() / "release/examples/baseline_worker"
    with open(output,"w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["family","n","bits","input_seed","method","run","ns","probes","fallback"])
        for family in ("dense","twice-dense"):
            for n in (8, 16, 24, 40):
                for bits in (4,32):
                    for seed in (101,907):
                        a = generate(n,n,n,bits,seed)
                        if family == "twice-dense":
                            a *= 2
                        expected = a.hnf()
                        assert expected[n-1,n-1] > 0
                        data = encode(a) + "\n" + encode(expected)
                        methods = ["flint","general","projection"]
                        random.Random(seed+n+bits).shuffle(methods)
                        for method in methods:
                            prefix = [family,n,bits,seed,method]
                            if method == "flint":
                                for i in range(6):
                                    start = perf_counter_ns()
                                    result = a.hnf()
                                    elapsed = perf_counter_ns()-start
                                    assert result == expected
                                    del result
                                    if i: writer.writerow(prefix+[i,elapsed,"",""])
                            else:
                                res=subprocess.run([exe,method,"5",str(seed+415)],input=data,
                                                   capture_output=True,text=True,check=True)
                                for i,line in enumerate(res.stdout.splitlines(),1):
                                    fields=line.split(",")
                                    writer.writerow(prefix+[i]+fields+[""]*(3-len(fields)))
                        f.flush()


if __name__ == "__main__":
    run(sys.argv[1])
