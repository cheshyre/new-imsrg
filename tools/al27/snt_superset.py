#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
"""Check that NEW .snt files are a superset of OLD .snt files.

  snt_superset.py --old OLD --new NEW [--v1 V1] [--md OUT.md] [--tsv OUT.tsv]
                  [--label TEXT] [--jobs N] [--top K]

OLD and NEW are two directories with the same file names (or two files).
Every `.snt` in OLD is checked, exactly and without tolerance, against the
file of the same name in NEW:

  1. NEW exists; the `! Zero body term:` line and the model-space block (the
     lines from `! model space` up to the first count line) are identical.
  2. Data rows are (part, integer columns, value token) with part 1b (after
     the first count line `n 0 hw`) or 2b (after the second). The OLD row
     sequence of each part must be an ordered subsequence of the NEW one,
     compared as exact strings. An unmatched OLD row is a FAIL; a row with the
     same integers but another token is reported as a changed value.
  3. NEW rows that match no OLD row are the added rows.

With --v1 (directory or file; v1 names have no `_` before the operator) the
elements present in v1 but absent from OLD are classified as recovered (present
in NEW) or still missing, using compare_farm.parse_snt (orbit-label keys).

Exit status: 0 if every file is OK, 1 if any FAIL or a NEW file is missing,
2 on unusable inputs.
"""

import argparse
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_farm as cf  # noqa: E402

PARTS = ("1b", "2b")
KINDS = ("scalar", "tensor", "TCM")
SMALL_V1 = 1.0e-7
# Edges of the |value| bins of the added rows (the last bin is open).
BIN_EDGES = (1.0e-14, 1.0e-12, 1.0e-10, 1.0e-9)
BIN_LABELS = ("< 1e-14", "[1e-14, 1e-12)", "[1e-12, 1e-10)", "[1e-10, 1e-9)",
              ">= 1e-9")


def bin_index(x):
    """Index of |x| in BIN_LABELS."""
    for i, e in enumerate(BIN_EDGES):
        if x < e:
            return i
    return len(BIN_EDGES)


def kind_of(name, rows2):
    """Kind of a file: TCM, tensor (>5 integer columns or `_2b.snt`), scalar."""
    if cf.TCM_RE.search(name):
        return "TCM"
    if name.endswith("_2b.snt") or any(len(r) - 1 > 5 for r in rows2):
        return "tensor"
    return "scalar"


def read_rows(path):
    """Return (zero line, model block, rows1, rows2) of a .snt file.

    Rows are tuples of the whitespace-split tokens (last = value token).
    """
    zero, model = None, []
    rows = ([], [])
    in_model, ncount = False, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("! Zero body term:") and zero is None:
                zero = line.rstrip("\n")
            if line.startswith("! model space"):
                in_model = True
            tok = line.split()
            if (not line.startswith("!") and len(tok) == 3 and tok[1] == "0"):
                ncount += 1
                in_model = False
                continue
            if in_model:
                model.append(line.rstrip("\n"))
                continue
            if not tok or line.startswith("!"):
                continue
            if ncount == 1:
                rows[0].append(tuple(tok))
            elif ncount >= 2:
                rows[1].append(tuple(tok))
    return zero, model, rows[0], rows[1]


def match_part(old, new):
    """Greedy ordered-subsequence match of old in new.

    Returns (ok, added_rows, problems).
    """
    i, n = 0, len(old)
    added = []
    for row in new:
        if i < n and row == old[i]:
            i += 1
        else:
            added.append(row)
    if i == n:
        return True, added, []
    problems = []
    newset = set(new)
    byints = {}
    for r in new:
        byints.setdefault(r[:-1], r[-1])
    for r in old:
        if r in newset:
            continue
        if r[:-1] in byints:
            problems.append("changed value old=%s new=%s (row %s)"
                            % (r[-1], byints[r[:-1]], " ".join(r[:-1])))
        else:
            problems.append("missing row %s" % " ".join(r))
        if len(problems) >= 3:
            break
    if not problems:
        problems.append("order violated at old row %d: %s" %
                        (i, " ".join(old[i])))
    return False, added, problems


def v1_recovery(old_path, new_path, v1_path):
    """Return per part [v1_only, recovered, still, max_rec, max_still, n_big]."""
    o, nw, v = (cf.parse_snt(p) for p in (old_path, new_path, v1_path))
    out = []
    for a, b, c in ((o.one, nw.one, v.one), (o.two, nw.two, v.two)):
        st = [0, 0, 0, 0.0, 0.0, 0]
        for k, val in c.items():
            if k in a:
                continue
            st[0] += 1
            if k in b:
                st[1] += 1
                st[3] = max(st[3], abs(val))
            else:
                st[2] += 1
                st[4] = max(st[4], abs(val))
                if abs(val) >= SMALL_V1:
                    st[5] += 1
        out.append(st)
    return out


def check_file(task):
    """Check one file; task = (name, old_path, new_path, v1_path or None)."""
    name, old_path, new_path, v1_path = task
    res = {"name": name, "kind": "scalar", "status": "OK", "problems": [],
           "n": [0, 0, 0, 0], "added": [0, 0], "max_added": [None, None],
           "bins": [[0] * len(BIN_LABELS), [0] * len(BIN_LABELS)],
           "v1": None, "v1_note": ""}
    if not os.path.isfile(new_path):
        res["status"] = "FAIL"
        res["problems"].append("NEW file missing")
        return res
    try:
        oz, om, o1, o2 = read_rows(old_path)
        nz, nm, n1, n2 = read_rows(new_path)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        res["status"] = "FAIL"
        res["problems"].append("unreadable: %s" % e)
        return res
    res["kind"] = kind_of(name, o2[:50] + n2[:50])
    res["n"] = [len(o1), len(n1), len(o2), len(n2)]
    if oz != nz:
        res["problems"].append("zero-body line differs: %r vs %r" % (oz, nz))
    if om != nm:
        res["problems"].append("model-space block differs")
    for ip, (o, nw) in enumerate(((o1, n1), (o2, n2))):
        ok, added, probs = match_part(o, nw)
        if not ok:
            res["problems"] += ["%s: %s" % (PARTS[ip], p) for p in probs]
            continue
        res["added"][ip] = len(added)
        for r in added:
            res["bins"][ip][bin_index(abs(float(r[-1])))] += 1
        if added:
            best = max(added, key=lambda r: abs(float(r[-1])))
            res["max_added"][ip] = (abs(float(best[-1])), " ".join(best))
    if res["problems"]:
        res["status"] = "FAIL"
    if v1_path:
        try:
            res["v1"] = v1_recovery(old_path, new_path, v1_path)
        except (OSError, ValueError) as e:
            res["v1_note"] = "v1 unreadable: %s" % e
    return res


def list_snt(path):
    """Return {name: path} of the .snt files of a directory or a file."""
    if os.path.isfile(path):
        return {os.path.basename(path): path}
    return {n: os.path.join(path, n) for n in sorted(os.listdir(path))
            if n.endswith(".snt")}


def pair_v1(old_files, v1):
    """Map each OLD name to its v1 file path (or None)."""
    if os.path.isfile(v1):
        return {n: v1 for n in old_files}
    ops, tcm = cf.scan_flat(v1)
    out = {}
    for n in old_files:
        m = cf.OP_RE.search(n)
        if m:
            out[n] = ops.get(
                (f"F{m.group(1)}{m.group(2)}{m.group(3)}", int(m.group(4))))
        elif cf.TCM_RE.search(n):
            out[n] = tcm[0] if tcm else None
        else:
            out[n] = None
    return out


def fmt(x):
    return "%.3e" % x


def render(results, extra, label, top, have_v1):
    """Return the markdown report."""
    L = ["# snt superset check" + (": " + label if label else ""), ""]
    nfail = [r for r in results if r["status"] != "OK"]
    L += ["Files checked: %d, FAIL: %d, extra NEW files: %d" %
          (len(results), len(nfail), len(extra)), ""]
    L += ["| kind | part | files | files with added | added rows | "
          "largest added abs value | file | row |",
          "|---|---|---|---|---|---|---|---|"]
    for kd in KINDS:
        rs = [r for r in results if r["kind"] == kd]
        for ip, p in enumerate(PARTS):
            wa = [r for r in rs if r["added"][ip]]
            tot = sum(r["added"][ip] for r in rs)
            if wa:
                b = max(wa, key=lambda r: r["max_added"][ip][0])
                v, row = b["max_added"][ip]
                big = "%s | %s | `%s`" % (fmt(v), b["name"], row)
            else:
                big = "- | - | -"
            L.append("| %s | %s | %d | %d | %d | %s |" %
                     (kd, p, len(rs), len(wa), tot, big))
    L += ["", "## Added rows by |value|", "",
          "| kind | part | " + " | ".join(BIN_LABELS) + " |",
          "|---|---|" + "---:|" * len(BIN_LABELS)]
    for kd in KINDS:
        rs = [r for r in results if r["kind"] == kd]
        for ip, p in enumerate(PARTS):
            cnt = [sum(r["bins"][ip][b] for r in rs)
                   for b in range(len(BIN_LABELS))]
            L.append("| %s | %s | %s |" %
                     (kd, p, " | ".join(str(c) for c in cnt)))
    L += ["", "## FAIL list", ""]
    if not nfail:
        L.append("none")
    for r in nfail:
        L.append("* %s: %s" % (r["name"], "; ".join(r["problems"])))
    if extra:
        L += ["", "## Extra NEW files", ""] + ["* " + n for n in extra]
    L += ["", "## Top %d files by largest added value" % top, "",
          "| file | kind | part | largest added abs value | row |",
          "|---|---|---|---|---|"]
    cand = []
    for r in results:
        for ip in (0, 1):
            if r["max_added"][ip]:
                cand.append((r["max_added"][ip][0], r["name"], r["kind"],
                             PARTS[ip], r["max_added"][ip][1]))
    for v, n, k, p, row in sorted(cand, reverse=True)[:top]:
        L.append("| %s | %s | %s | %s | `%s` |" % (n, k, p, fmt(v), row))
    if have_v1:
        L += ["", "## v1 recovery", "",
              "| kind | part | files paired | v1-only before | recovered | "
              "still missing | max abs v1 recovered | "
              "max abs v1 still missing | still missing with abs v1 >= 1e-7 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for kd in KINDS:
            rs = [r for r in results if r["kind"] == kd and r["v1"]]
            for ip, p in enumerate(PARTS):
                st = [r["v1"][ip] for r in rs]
                L.append("| %s | %s | %d | %d | %d | %d | %s | %s | %d |" % (
                    kd, p, len(rs), sum(s[0] for s in st),
                    sum(s[1] for s in st), sum(s[2] for s in st),
                    fmt(max([s[3] for s in st] + [0.0])),
                    fmt(max([s[4] for s in st] + [0.0])),
                    sum(s[5] for s in st)))
        unp = [r["name"] for r in results if not r["v1"]]
        if unp:
            L += ["", "Files without a v1 partner: %d (e.g. %s)" %
                  (len(unp), ", ".join(unp[:3]))]
    return "\n".join(L) + "\n"


def tsv_lines(results):
    """Return the per-file TSV lines."""
    L = ["name\tkind\tstatus\tn1_old\tn1_new\tn2_old\tn2_new\tmax_added_1b\t"
         "max_added_2b\tv1_only\trecovered\tstill_missing\t"
         "max_v1_still_missing"]
    for r in results:
        ma = [fmt(m[0]) if m else "" for m in r["max_added"]]
        v = r["v1"]
        if v:
            v1c = [str(v[0][0] + v[1][0]), str(v[0][1] + v[1][1]),
                   str(v[0][2] + v[1][2]), fmt(max(v[0][4], v[1][4]))]
        else:
            v1c = [""] * 4
        L.append("\t".join([r["name"], r["kind"], r["status"]] +
                           [str(x) for x in r["n"]] + ma + v1c))
    return L


def run(argv=None):
    """Run the check; return the exit status (0 OK, 1 FAIL, 2 bad inputs)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--v1")
    ap.add_argument("--md")
    ap.add_argument("--tsv")
    ap.add_argument("--label", default="")
    ap.add_argument("--jobs", type=int,
                    default=min(os.cpu_count() or 1, 32))
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)
    for p in (a.old, a.new) + ((a.v1,) if a.v1 else ()):
        if not os.path.exists(p):
            print("error: no such path: %s" % p, file=sys.stderr)
            return 2
    if os.path.isfile(a.old) != os.path.isfile(a.new):
        print("error: --old and --new must both be files or directories",
              file=sys.stderr)
        return 2
    old_files = list_snt(a.old)
    if not old_files:
        print("error: no .snt files in OLD", file=sys.stderr)
        return 2
    if os.path.isfile(a.old):
        new_files = {n: a.new for n in old_files}
        extra = []
    else:
        new_files = list_snt(a.new)
        extra = sorted(set(new_files) - set(old_files))
    v1map = pair_v1(old_files, a.v1) if a.v1 else {}
    tasks = [(n, p, new_files.get(n, os.path.join(a.new, n)), v1map.get(n))
             for n, p in old_files.items()]
    if a.jobs > 1 and len(tasks) > 1:
        with multiprocessing.Pool(min(a.jobs, len(tasks))) as pool:
            results = pool.map(check_file, tasks, chunksize=1)
    else:
        results = [check_file(t) for t in tasks]
    md = render(results, extra, a.label, a.top, bool(a.v1))
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(md)
    else:
        sys.stdout.write(md)
    if a.tsv:
        with open(a.tsv, "w", encoding="utf-8") as f:
            f.write("\n".join(tsv_lines(results)) + "\n")
    return 1 if any(r["status"] != "OK" for r in results) else 0


if __name__ == "__main__":
    sys.exit(run())
