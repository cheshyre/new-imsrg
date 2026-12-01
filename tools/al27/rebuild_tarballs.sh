#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
#
# Rebuilds the per-variant tarballs $IMSRG_WORK/runs/al27/al27_<v>.tar.zst
# (whole runs/al27/<v> tree) after new results were added (Lead F,
# 2026-11-30: v2/v3 farm-native-full; 2026-12-01: farm-native-e14). Each old
# tarball is renamed al27_<v>.$PRE_SUFFIX.tar.zst first (default pre-full)
# and deleted only after `zstd -t` of the new one passes and the new one
# holds EXPECT_SNT (default 4830 = 2 x 2415) .snt files in directories named
# $CHECK_DIR (default farm-native-full). The sha256 file is rewritten for v1,
# v2, v3; tarballs not rebuilt must keep their checksum.
#
# usage (batch job, one node):
#   sbatch -A nph123 -N 1 -t 00:30:00 -J al27-tarballs-full \
#     -o $IMSRG_WORK/runs/al27/tarballs-%j.out tools/al27/rebuild_tarballs.sh v2 v3
set -euo pipefail
(( $# >= 1 )) || { echo "usage: rebuild_tarballs.sh VARIANT..." >&2; exit 2; }
EXPECT_SNT=${EXPECT_SNT:-4830}
PRE_SUFFIX=${PRE_SUFFIX:-pre-full}
CHECK_DIR=${CHECK_DIR:-farm-native-full}
cd "${IMSRG_WORK:?}/runs/al27"
cp al27_tarballs.sha256 al27_tarballs.sha256.before
for v in "$@"; do
  echo "$v start $(date -Is)"
  [[ -f al27_$v.$PRE_SUFFIX.tar.zst ]] \
    || mv "al27_$v.tar.zst" "al27_$v.$PRE_SUFFIX.tar.zst"
  tar --use-compress-program="zstd -T32 -3" -cf "al27_$v.tar.zst" "$v"
  zstd -t "al27_$v.tar.zst"
  n=$(zstd -dc "al27_$v.tar.zst" | tar -t | grep -c "$CHECK_DIR/.*\.snt\$" \
      || true)
  echo "$v: $CHECK_DIR .snt files in the tarball: $n"
  if [[ $n != "$EXPECT_SNT" ]]; then
    echo "$v: expected $EXPECT_SNT; keeping al27_$v.$PRE_SUFFIX.tar.zst" >&2
    exit 1
  fi
  rm "al27_$v.$PRE_SUFFIX.tar.zst"
  echo "$v end $(date -Is) $(stat -c %s "al27_$v.tar.zst") bytes"
done
sha256sum al27_v1.tar.zst al27_v2.tar.zst al27_v3.tar.zst \
  > al27_tarballs.sha256.new
for t in al27_v1.tar.zst al27_v2.tar.zst al27_v3.tar.zst; do
  case " $* " in *" ${t:5:2} "*) continue ;; esac
  a=$(awk -v t="$t" '$2 == t {print $1}' al27_tarballs.sha256.before)
  b=$(awk -v t="$t" '$2 == t {print $1}' al27_tarballs.sha256.new)
  [[ $a == "$b" ]] || { echo "$t changed although not rebuilt" >&2; exit 1; }
done
mv al27_tarballs.sha256.new al27_tarballs.sha256
rm al27_tarballs.sha256.before
cat al27_tarballs.sha256
