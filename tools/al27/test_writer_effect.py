# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
"""Tests of writer_effect.py with synthetic tiny files."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import writer_effect as we  # noqa: E402
from test_compare_farm import ONE, TWO, write_snt  # noqa: E402


def mkdirs(tmp_path, *names):
    out = []
    for n in names:
        d = tmp_path / n
        d.mkdir()
        out.append(d)
    return out


def best_lines(text):
    return {ln.split(" max ")[0].strip(): ln for ln in text.splitlines()
            if " max |diff| " in ln}


def test_classes(tmp_path, capsys):
    devel, other, full = mkdirs(tmp_path, "devel", "other", "full")
    # devel dropped the 4e-3 element; other rounds the 0.5 one-body element
    # and dropped the -3e-3 element.
    write_snt(devel / "H_FM0p_0.snt", ONE, TWO[:2])
    write_snt(other / "HFM0p_0.snt", [((1, 1), 0.5000004), ONE[1]],
              [TWO[0], TWO[2]])
    write_snt(full / "H_FM0p_0.snt", ONE, TWO)
    assert we.main(["--devel", str(devel), "--other", str(other),
                    "--full", str(full)]) == 0
    b = best_lines(capsys.readouterr().out)
    assert "4.000e-03" in b["only other"]
    assert "3.000e-03" in b["only devel"]
    assert "4.000e-07" in b["both"]


def test_identical(tmp_path, capsys):
    devel, other = mkdirs(tmp_path, "devel", "other")
    write_snt(devel / "H_FM0p_0.snt", ONE, TWO)
    write_snt(other / "H_FM0p_0.snt", ONE, TWO)
    assert we.main(["--devel", str(devel), "--other", str(other)]) == 0
    b = best_lines(capsys.readouterr().out)
    assert all("0.000e+00" in ln for ln in b.values())
