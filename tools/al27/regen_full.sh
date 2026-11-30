#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 The imsrg authors
#
# Lead F (2026-11-30): acceptance checks and report sources for the complete
# v2/v3 .snt files (`farm-native-full`, written with output.snt_cutoff =
# "absolute"). Run on a compute node (reads ~2 GB per comparison):
#   source tools/lib/frontier_env.sh; imsrg_compute tools/al27/regen_full.sh \
#     [check|diff|domrel|all] [v2|v3|both]
# Outputs (never inside the run trees of v1/v2/v3):
#   $IMSRG_WORK/runs/al27/snt-full-check/superset-<v>-<H>.{md,tsv}
#     snt_superset.py farm-native (old) vs farm-native-full (new), with v1
#   $IMSRG_WORK/runs/al27/variants-md-full/<v>-<ref>-<H>.md
#     diff_variants.py (v2 vs v1: ref = v1 farm-native; v3 vs v2: both full)
#   $IMSRG_WORK/runs/al27/variants-md-full/domrel[1b]-<v>-<ref>-<H>.md
#     dominant_rel.py --part all (and 1b)
set -uo pipefail
what=${1:-all}
which=${2:-both}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${IMSRG_DEPS_PREFIX:?}/venv/bin/python
R=${IMSRG_WORK:?}/runs/al27
CK=$R/snt-full-check
MD=$R/variants-md-full
JOBS=${JOBS:-32}
mkdir -p "$CK" "$MD"
case $which in
  both) vs=(v2 v3) ;;
  v2|v3) vs=("$which") ;;
  *) echo "variant must be v2, v3 or both" >&2; exit 2 ;;
esac
status=0
for v in "${vs[@]}"; do
  for H in N2LOsat DN2LOGO; do
    new=$R/$v/$H/farm-native-full
    if [[ $what == check || $what == all ]]; then
      "$PY" "$REPO/tools/al27/snt_superset.py" --old "$R/$v/$H/farm-native" \
        --new "$new" --v1 "$R/v1/$H/farm-native" --label "$v $H" \
        --jobs "$JOBS" --top 20 --md "$CK/superset-$v-$H.md" \
        --tsv "$CK/superset-$v-$H.tsv"
      st=$?
      echo "check $v $H exit $st"
      (( st == 0 )) || status=1
    fi
    if [[ $v == v2 ]]; then
      ref=v1; rflow=$R/v1/$H; rfarm=$R/v1/$H/farm-native
    else
      ref=v2; rflow=$R/v2/$H; rfarm=$R/v2/$H/farm-native-full
    fi
    if [[ $what == diff || $what == all ]]; then
      "$PY" "$REPO/tools/al27/diff_variants.py" --ref-flow "$rflow" \
        --ref-farm "$rfarm" --test-flow "$R/$v/$H" --test-farm "$new" \
        --label "$v vs $ref, $H" --jobs "$JOBS" --md "$MD/$v-$ref-$H.md" \
        || status=1
      echo "diff $v vs $ref $H done"
    fi
    if [[ $what == domrel || $what == all ]]; then
      for part in all 1b; do
        tag=domrel; [[ $part == 1b ]] && tag=domrel1b
        "$PY" "$REPO/tools/al27/dominant_rel.py" --ref-farm "$rfarm" \
          --test-farm "$new" --part "$part" --jobs "$JOBS" \
          --md "$MD/$tag-$v-$ref-$H.md" || status=1
      done
      echo "domrel $v vs $ref $H done"
    fi
  done
done
exit $status
