"""Time the independent factorization and RHS stages on a bench-profile worker."""
import csv
import subprocess
import sys

from baseline import encode, generate


def run(worker, output):
    """Time the independent factorization and RHS stages on a bench-profile worker."""
    with open(output,"w",newline="") as f:
        w = csv.writer(f)
        w.writerow("n bits seed width run ns factor_ns rhs_ns probes fallback".split())
        for n in (16,24,40):
            for bits in (4,32):
                for seed in (101,907):
                    a = generate(n,n,n,bits,seed)
                    data = encode(a)+"\n"+encode(a.hnf())
                    for width in (1,2,4,8):
                        cmd = [worker,"projection","5",str(415+seed),str(width)]
                        for i,line in enumerate(subprocess.check_output(cmd,input=data,text=True).splitlines(),1):
                            ns,rank,factor,square,rhs,kernel,insert,bezout,pair,center,used,fallback = line.split(",")
                            w.writerow([n,bits,seed,width,i,ns,factor,rhs,used,fallback])


if __name__ == "__main__":
    run(*sys.argv[1:])
