# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
"""Tests of snt_superset.py with synthetic tiny files."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snt_superset as ss  # noqa: E402
from test_compare_farm import ONE, TENSOR_TWO, TWO, write_snt  # noqa: E402

OLD_NAME = "stem_FM2p_15.snt"


def mk(tmp_path, old, new, name=OLD_NAME, **kw):
    (tmp_path / "old").mkdir(exist_ok=True)
    (tmp_path / "new").mkdir(exist_ok=True)
    write_snt(tmp_path / "old" / name, *old)
    if new is not None:
        write_snt(tmp_path / "new" / name, *new, **kw)
    return str(tmp_path / "old"), str(tmp_path / "new")


def run(old, new, *extra):
    return ss.run(["--old", old, "--new", new, "--jobs", "1", *extra])


def check(old, new, name=OLD_NAME):
    return ss.check_file((name, old + "/" + name, new + "/" + name, None))


def test_superset_scalar_ok(tmp_path, capsys):
    new1 = [ONE[0], ((1, 3), 1.0e-6), ONE[1]]
    new2 = [TWO[0], ((1, 2, 1, 2, 0), 5.0e-5), TWO[1], TWO[2]]
    old, new = mk(tmp_path, (ONE, TWO), (new1, new2))
    assert run(old, new) == 0
    out = capsys.readouterr().out
    assert "| scalar | 1b | 1 | 1 | 1 |" in out
    assert "| scalar | 2b | 1 | 1 | 1 | 5.000e-05" in out


def test_superset_tensor_ok(tmp_path, capsys):
    n2 = [TENSOR_TWO[0], ((1, 1, 1, 1, 0, 1), 2.0e-4), TENSOR_TWO[1]]
    old, new = mk(tmp_path, (ONE, TENSOR_TWO), (ONE, n2),
                  name="stem_FDelta1n_0_2b.snt")
    assert run(old, new) == 0
    assert "| tensor | 2b | 1 | 1 | 1 | 2.000e-04" in capsys.readouterr().out


def test_changed_value_fails(tmp_path):
    bad = [(TWO[0][0], 1.0e-2 + 1.0e-8)] + TWO[1:]
    old, new = mk(tmp_path, (ONE, TWO), (ONE, bad))
    assert run(old, new) == 1
    r = check(old, new)
    assert r["status"] == "FAIL"
    assert any("changed value old=1.000000e-02 new=1.000001e-02" in p
               for p in r["problems"])


def test_missing_row_fails(tmp_path):
    old, new = mk(tmp_path, (ONE, TWO), (ONE, TWO[:2]))
    assert run(old, new) == 1
    assert any("missing row" in p for p in check(old, new)["problems"])


def test_reordered_fails(tmp_path):
    old, new = mk(tmp_path, (ONE, TWO), (ONE, [TWO[1], TWO[0], TWO[2]]))
    assert run(old, new) == 1


def test_zero_body_fails(tmp_path):
    old, new = mk(tmp_path, (ONE, TWO), (ONE, TWO), zero=2.5)
    assert run(old, new) == 1
    assert any("zero-body" in p for p in check(old, new)["problems"])


def test_new_missing_exit1(tmp_path):
    old, new = mk(tmp_path, (ONE, TWO), None)
    assert run(old, new) == 1


def test_extra_new_listed(tmp_path, capsys):
    old, new = mk(tmp_path, (ONE, TWO), (ONE, TWO))
    write_snt(tmp_path / "new" / "other.snt", ONE, TWO)
    assert run(old, new) == 0
    assert "other.snt" in capsys.readouterr().out


def test_unusable_inputs(tmp_path):
    assert run(str(tmp_path / "nope"), str(tmp_path)) == 2


def test_v1_recovery(tmp_path, capsys):
    v1d = tmp_path / "v1"
    v1d.mkdir()
    # v1 has two extra 2b elements and one extra 1b element
    v1_two = TWO + [((1, 2, 1, 2, 0), 5.0e-5), ((1, 3, 1, 3, 2), 2.0e-8)]
    v1_one = ONE + [((1, 3), 1.0e-6)]
    write_snt(v1d / "stemFM2p_15.snt", v1_one, v1_two)
    write_snt(v1d / "stemTCM.snt", ONE, TWO)
    new2 = TWO + [((1, 2, 1, 2, 0), 5.0e-5)]
    old, new = mk(tmp_path, (ONE, TWO), (v1_one, new2))
    write_snt(tmp_path / "old" / "stem_TCM.snt", ONE, TWO)
    write_snt(tmp_path / "new" / "stem_TCM.snt", ONE, TWO)
    tsv = tmp_path / "o.tsv"
    assert run(old, new, "--v1", str(v1d), "--tsv", str(tsv)) == 0
    out = capsys.readouterr().out
    assert "| scalar | 2b | 1 | 2 | 1 | 1 | 5.000e-05 | 2.000e-08 | 0 |" in out
    assert "| scalar | 1b | 1 | 1 | 1 | 0 |" in out
    assert "| TCM | 2b | 1 | 0 | 0 | 0 |" in out
    lines = tsv.read_text().splitlines()
    row = [x for x in lines if x.startswith(OLD_NAME)][0].split("\t")
    assert row[9:13] == ["3", "2", "1", "2.000e-08"]


def test_file_mode(tmp_path):
    old, new = mk(tmp_path, (ONE, TWO), (ONE, TWO))
    assert run(old + "/" + OLD_NAME, new + "/" + OLD_NAME) == 0


def test_added_bins(tmp_path, capsys):
    new1 = [ONE[0], ((1, 3), 5.0e-13), ONE[1]]
    new2 = [TWO[0], ((1, 2, 1, 2, 0), 2.0e-11), TWO[1],
            ((2, 3, 2, 3, 1), 3.0e-10), TWO[2], ((3, 4, 3, 4, 1), 2.0e-6)]
    old, new = mk(tmp_path, (ONE, TWO), (new1, new2))
    r = check(old, new)
    assert r["bins"][0] == [0, 1, 0, 0, 0]
    assert r["bins"][1] == [0, 0, 1, 1, 1]
    assert run(old, new) == 0
    out = capsys.readouterr().out
    assert "| scalar | 1b | 0 | 1 | 0 | 0 | 0 |" in out
    assert "| scalar | 2b | 0 | 0 | 1 | 1 | 1 |" in out
