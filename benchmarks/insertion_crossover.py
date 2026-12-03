"""Compare release row-HNF workers and the single-thread FLINT oracle."""
import argparse
import csv
import random
import subprocess
from time import perf_counter_ns

from baseline import encode, generate
import flint


def run(old, new, output, seeds, repeats):
    """Compare release row-HNF workers and the single-thread FLINT oracle."""
    assert flint.__FLINT_VERSION__ == "3.6.0"
    flint.ctx.threads = 1
    with open(output,"w",newline="") as file:
        out=csv.writer(file)
        out.writerow("m n rank generator_bits actual_bits seed method run ns".split())
        for seed in seeds:
            for m,n,r in [(20,24,8),(24,24,12),(24,12,12),(16,32,16),(8,8,8),(40,40,40)]:
                for bits in (4,32):
                    a=generate(m,n,r,bits,seed)
                    expected=a.hnf()
                    rows=[row for row in expected.tolist() if any(row)]
                    assert len(rows)==r
                    data=encode(a)+"\n"+encode(flint.fmpz_mat(r,n,sum(rows,[])))
                    actual=max(abs(int(x)).bit_length() for x in a.entries())
                    methods=["old","new","flint"]
                    random.Random(seed+r+bits).shuffle(methods)
                    for method in methods:
                        if method=="flint":
                            samples=[]
                            for i in range(repeats+1):
                                start=perf_counter_ns()
                                h=a.hnf()
                                elapsed=perf_counter_ns()-start
                                assert h==expected
                                if i: samples.append(elapsed)
                                del h
                        else:
                            cmd=[old if method=="old" else new,"general",str(repeats)]
                            samples=list(map(int,subprocess.check_output(cmd,input=data,text=True).splitlines()))
                        assert len(samples)==repeats
                        out.writerows((m,n,r,bits,actual,seed,method,i,t) for i,t in enumerate(samples,1))
                    file.flush()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("old","new","output"): parser.add_argument(arg)
    parser.add_argument("--seeds",nargs="+",type=int,default=[101,907,1723,3761])
    parser.add_argument("--repeats",type=int,default=11)
    run(**vars(parser.parse_args()))
