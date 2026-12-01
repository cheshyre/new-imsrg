#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
"""Are the rows a lower .snt threshold adds physics or round-off?

  added_pattern.py --v2-old D --v2-new D --v3-old D --v3-new D
      [--label TEXT] [--md OUT.md] [--jobs N]

Each NEW directory holds the same operators as its OLD directory written
with a lower threshold (every OLD file an exact subset, snt_superset.py). The
rows NEW adds are compared between the two variants v2 and v3 of the same
Hamiltonian (same operators, flows that differ at the few-percent level).
GPU farms are deterministic, so run-to-run noise cannot be measured; instead:

* an element added in v2 (raw key: file, part, integer columns) is looked up
  in v3's NEW file: absent (below the threshold in v3), present with the
  same sign, present with the opposite sign; for present ones the ratio
  |v3 / v2| (median of |log10|); and the same from v3 to v2. Small physical
  elements agree in sign and roughly in size between v2 and v3; round-off of
  exact zeros does not;
* "zero by symmetry" files: operators that vanish identically, i.e. q = 0
  files whose OLD version has no row at all (every L > 0 multipole at
  q = 0), and the two-body part of FM0n/FM0p at q = 0 (the particle-number
  operators, conserved by the flow, have no two-body part); any added row
  there is round-off.

Output: markdown tables per kind (scalar, tensor, TCM), part and |value| bin.
"""

import argparse
import math
import multiprocessing
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snt_superset as ss  # noqa: E402

FM0_Q0 = re.compile(r"_FM0[pn]_0\.snt$")
Q0 = re.compile(r"_F[A-Za-z]+[0-9][pn]_0(_2b)?\.snt$")


def added_rows(old_path, new_path):
    """[(part, ints, value)] of the rows NEW adds to OLD; plus OLD row count."""
    _, _, o1, o2 = ss.read_rows(old_path)
    _, _, n1, n2 = ss.read_rows(new_path)
    out = []
    for ip, (o, n) in enumerate(((o1, n1), (o2, n2))):
        ok, added, _ = ss.match_part(o, n)
        if not ok:
            raise ValueError("%s is not a subset of %s" % (old_path, new_path))
        out += [(ip, r[:-1], float(r[-1])) for r in added]
    return out, len(o1) + len(o2)


def row_map(path):
    """{(part, ints): value} of a .snt file."""
    _, _, r1, r2 = ss.read_rows(path)
    m = {}
    for ip, rows in enumerate((r1, r2)):
        for r in rows:
            m[(ip, r[:-1])] = float(r[-1])
    return m


def analyse(task):
    """One file name: added rows of both variants and their cross lookup."""
    name, d = task
    res = {"name": name, "kind": None, "cross": {}, "zero": None}
    add2, nold2 = added_rows(os.path.join(d["v2o"], name),
                             os.path.join(d["v2n"], name))
    add3, nold3 = added_rows(os.path.join(d["v3o"], name),
                             os.path.join(d["v3n"], name))
    _, _, _, rows2 = ss.read_rows(os.path.join(d["v2n"], name))
    res["kind"] = ss.kind_of(name, rows2[:50])
    m2 = row_map(os.path.join(d["v2n"], name))
    m3 = row_map(os.path.join(d["v3n"], name))
    for var, add, other in (("v2", add2, m3), ("v3", add3, m2)):
        recs = []
        for ip, ints, v in add:
            w = other.get((ip, ints))
            recs.append((ip, abs(v), None if w is None else w / v))
        res["cross"][var] = recs
    zero = {}
    for var, add, nold in (("v2", add2, nold2), ("v3", add3, nold3)):
        if Q0.search(name) and nold == 0:
            zero[var] = [abs(v) for _, _, v in add]
        elif FM0_Q0.search(name):
            zero[var] = [abs(v) for ip, _, v in add if ip == 1]
    res["zero"] = zero or None
    return res


def fmt(x):
    return "%.1e" % x if x else "0"


def render(results, label):
    """Markdown tables."""
    L = ["# Added rows: v2 vs v3 pattern" + (" (" + label + ")" if label
                                             else ""), ""]
    L += ["Per added element of one variant, the same key in the other "
          "variant's file: absent / same sign / opposite sign; for present "
          "ones the median |log10(other/this)|.", "",
          "| from | kind | part | bin | added | absent in other | same sign | "
          "opposite sign | median abs log10 ratio |",
          "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for var in ("v2", "v3"):
        for kd in ss.KINDS:
            for ip, p in enumerate(ss.PARTS):
                for b, lab in enumerate(ss.BIN_LABELS):
                    recs = [x for r in results if r["kind"] == kd
                            for x in r["cross"][var]
                            if x[0] == ip and ss.bin_index(x[1]) == b]
                    if not recs:
                        continue
                    pres = [x[2] for x in recs if x[2] is not None]
                    same = sum(1 for q in pres if q > 0)
                    med = (statistics.median(abs(math.log10(abs(q)))
                                             for q in pres) if pres else 0.0)
                    L.append("| %s | %s | %s | %s | %d | %d | %d | %d | %.2f |"
                             % (var, kd, p, lab, len(recs),
                                len(recs) - len(pres), same,
                                len(pres) - same, med))
    L += ["", "## Files that vanish by symmetry", "",
          "q = 0 files without any row in OLD (L > 0 at q = 0) and the "
          "two-body part of FM0n/FM0p at q = 0. Any added row is round-off "
          "of an exact zero.", "",
          "| variant | files | files with added rows | added rows | "
          "max abs value |", "|---|---:|---:|---:|---:|"]
    for var in ("v2", "v3"):
        zs = [r["zero"][var] for r in results
              if r["zero"] and var in r["zero"]]
        allv = [v for z in zs for v in z]
        L.append("| %s | %d | %d | %d | %s |" % (
            var, len(zs), sum(1 for z in zs if z), len(allv),
            fmt(max(allv)) if allv else "0"))
    return "\n".join(L) + "\n"


def run(argv=None):
    """Run; return the exit status (0, or 2 on unusable inputs)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("v2-old", "v2-new", "v3-old", "v3-new"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--md")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 32))
    a = ap.parse_args(argv)
    d = {"v2o": a.v2_old, "v2n": a.v2_new, "v3o": a.v3_old, "v3n": a.v3_new}
    for p in d.values():
        if not os.path.isdir(p):
            print("error: no directory %s" % p, file=sys.stderr)
            return 2
    names = sorted(n for n in os.listdir(a.v2_new) if n.endswith(".snt")
                   and all(os.path.isfile(os.path.join(p, n))
                           for p in d.values()))
    tasks = [(n, d) for n in names]
    if a.jobs > 1 and len(tasks) > 1:
        with multiprocessing.Pool(min(a.jobs, len(tasks))) as pool:
            results = pool.map(analyse, tasks, chunksize=8)
    else:
        results = [analyse(t) for t in tasks]
    md = render(results, a.label)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(md)
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(run())
