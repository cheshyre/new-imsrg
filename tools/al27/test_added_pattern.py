# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
"""Tests of added_pattern.py with synthetic tiny files."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import added_pattern as ap  # noqa: E402
from test_compare_farm import ONE, TWO, write_snt  # noqa: E402


def dirs(tmp_path):
    out = {}
    for k in ("v2o", "v2n", "v3o", "v3n"):
        out[k] = tmp_path / k
        out[k].mkdir()
    return out


def args(d):
    return ["--v2-old", str(d["v2o"]), "--v2-new", str(d["v2n"]),
            "--v3-old", str(d["v3o"]), "--v3-new", str(d["v3n"]),
            "--jobs", "1"]


def test_pattern_and_zero_files(tmp_path, capsys):
    d = dirs(tmp_path)
    name = "H_FM2p_15.snt"
    for k in ("v2o", "v3o"):
        write_snt(d[k] / name, ONE, TWO)
    # v2 adds three 2b rows: one also in v3 (same sign), one absent in v3,
    # one with the opposite sign in v3; v3 adds the common one only.
    a, b, c = (1, 2, 3, 4, 0), (2, 3, 2, 3, 1), (3, 4, 3, 4, 2)
    write_snt(d["v2n"] / name, ONE,
              TWO + [(a, 2.0e-11), (b, 3.0e-13), (c, 5.0e-11)])
    write_snt(d["v3n"] / name, ONE,
              TWO + [(a, 2.1e-11), (c, -4.0e-11)])
    # q = 0, L > 0: empty in OLD, a round-off row in NEW (v2 only).
    zname = "H_FM2p_0.snt"
    for k in ("v2o", "v3o", "v3n"):
        write_snt(d[k] / zname, [], [])
    write_snt(d["v2n"] / zname, [], [((1, 1, 1, 1, 0), 3.0e-15)])
    # FM0p at q = 0: a two-body row added in v3 only.
    fname = "H_FM0p_0.snt"
    for k in ("v2o", "v2n", "v3o"):
        write_snt(d[k] / fname, ONE, [])
    write_snt(d["v3n"] / fname, ONE, [((1, 1, 1, 1, 0), 7.0e-15)])
    assert ap.run(args(d)) == 0
    out = capsys.readouterr().out
    assert "| v2 | scalar | 2b | [1e-12, 1e-10) | 2 | 0 | 1 | 1 |" in out
    assert "| v2 | scalar | 2b | [1e-14, 1e-12) | 1 | 1 | 0 | 0 |" in out
    assert "| v2 | scalar | 2b | < 1e-14 | 1 | 1 | 0 | 0 |" in out
    assert "| v3 | scalar | 2b | [1e-12, 1e-10) | 2 | 0 | 1 | 1 |" in out
    assert "| v2 | 2 | 1 | 1 | 3.0e-15 |" in out
    assert "| v3 | 2 | 1 | 1 | 7.0e-15 |" in out


def test_not_a_subset_raises(tmp_path):
    d = dirs(tmp_path)
    name = "H_FM2p_15.snt"
    write_snt(d["v2o"] / name, ONE, TWO)
    write_snt(d["v2n"] / name, ONE, TWO[:1])
    write_snt(d["v3o"] / name, ONE, TWO)
    write_snt(d["v3n"] / name, ONE, TWO)
    try:
        ap.run(args(d))
    except ValueError as e:
        assert "not a subset" in str(e)
    else:
        raise AssertionError("expected ValueError")
