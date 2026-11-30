#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
"""Split a writer difference into dropped elements and rounding.

  writer_effect.py --devel D --other D [--full D] [--top N]

DEVEL and OTHER are farm directories (flat, as compare_farm.scan_flat reads
them) of the same operators written by two .snt writers (e.g. the devel and
the fork writer on the same Omegas). For every element (orbit-label keys,
compare_farm.parse_snt, no canonicalization) |other - devel| is attributed to
* "only other": the key is absent in DEVEL (the devel writer dropped it);
* "only devel": absent in OTHER (the other writer dropped it);
* "both": present in both (number format / rounding).
With --full (the same operators written with output.snt_cutoff = "absolute"),
"only other" elements are also looked up there (value of the complete file).
Prints the maximum per class and the top-N elements overall.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_farm as cf  # noqa: E402


def main(argv=None):
    """Run; return the exit status."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--devel", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--full")
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args(argv)
    dops, dtcm = cf.scan_flat(a.devel)
    oops, otcm = cf.scan_flat(a.other)
    fops = cf.scan_flat(a.full)[0] if a.full else {}
    best = {"only other": (0.0, None), "only devel": (0.0, None),
            "both": (0.0, None)}
    rows = []
    for key in sorted(set(dops) & set(oops)):
        d, o = cf.parse_snt(dops[key]), cf.parse_snt(oops[key])
        f = cf.parse_snt(fops[key]) if key in fops else None
        for part, dd, oo, ff in (("1b", d.one, o.one, f.one if f else None),
                                 ("2b", d.two, o.two, f.two if f else None)):
            for k in set(dd) | set(oo):
                dv, ov = dd.get(k), oo.get(k)
                cls = ("both" if dv is not None and ov is not None else
                       "only other" if dv is None else "only devel")
                diff = abs((ov or 0.0) - (dv or 0.0))
                full = ff.get(k) if (ff is not None and dv is None) else None
                rows.append((diff, cls, key, part, k, dv, ov, full))
                if diff > best[cls][0]:
                    best[cls] = (diff, (key, part, k))
    for cls, (v, where) in best.items():
        print(f"{cls:11s} max |diff| {v:.3e} at {where}")
    print(f"pairs compared: {len(set(dops) & set(oops))}")
    for r in sorted(rows, key=lambda r: r[0], reverse=True)[:a.top]:
        print("%.3e %-10s %s %s %s devel=%s other=%s full=%s" % r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
