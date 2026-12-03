"""Compare matching baseline CSVs. Print per-family medians in milliseconds."""
import argparse
import csv
from collections import defaultdict
from statistics import median


def samples(path):
    """Read uniquely keyed timing samples and convert nanoseconds to milliseconds."""
    with open(path, newline="") as source:
        rows = list(csv.DictReader(source))
    values = {}
    for row in rows:
        key = tuple(row[k] for k in ("m", "n", "rank", "actual_bits", "nominal_bits",
                                     "method", "seed", "run"))
        if key in values:
            raise ValueError(f"Duplicate timing sample: {key}")
        values[key] = int(row["ns"]) / 1e6
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    before, after = samples(args.before), samples(args.after)
    if before.keys() != after.keys():
        parser.error("inputs, methods, seeds and repetition numbers must match")
    groups = defaultdict(list)
    for key in before:
        if not key[5].endswith("-profile"):
            groups[key[:6]].append(key)
    print("shape rank actual_bits nominal_bits method before_ms after_ms speedup")
    for (m, n, r, bits, nominal, method), keys in groups.items():
        old = median(before[k] for k in keys)
        new = median(after[k] for k in keys)
        print(f"{m}x{n} {r} {bits} {nominal} {method} {old:.3f} {new:.3f} {old/new:.2f}")
