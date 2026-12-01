# Hand-off: Lead F, v2/v3 .snt files with the 1e-14 threshold (2026-12-01, D79)

Branch: feature/al27-snt-e14 (hub), from origin/feature/snt-cutoff-default 186d778 + develop 9474698
(merge ae88dd6; D79 row conflict resolved as the union). Node chain: imsrg-f. Brief: orchestrator,
2026-12-01 (owner decision D79: `output.snt_cutoff` defaults to `"absolute"`, new key
`output.snt_cutoff_threshold`, default 1e-14; the tensor two-body devel 1e-9 rule is lowered to the
threshold too). Budget <= 90 node-hours. Previous task: design/handoffs/al27-snt-complete.md.

Runs (never in git): `$IMSRG_WORK/runs/al27/{v2,v3}/<H>/farm-native-e14/` (new),
`farm-native` and `farm-native-full` untouched. Logs: `runs/al27/snt-e14-logs/`.

## Decisions
* Farms set `output.snt_cutoff=absolute output.snt_cutoff_threshold=1e-14` explicitly (EXTRA_SETS),
  although they are the new defaults (the flows' resolved configs predate both keys).
* Acceptance: `snt_superset.py --old farm-native-full --new farm-native-e14` (exact subset), 0 failed.
* Fixed the stale `output.snt_cutoff` key description ("absolute = also keep every element >=
  snt_cutoff_threshold"; 2a3d81e).

## Tasks
- [x] branch, merge develop, push
- [x] frontier-hip build (batch job 6048300, 33 s; code = develop 2342b2a + key description fix); develop 2342b2a merged (2f1db19)
- [x] work lists farm-native-e14/work.txt (TCM first)
- [x] v2 farm 6048466 (30 nodes, 0:45), v3 farm 6048467 (80 nodes, 1:20), submitted 12:16, running since 13:43 (queue); config validated; post job 6048472 (afterok both: check, pattern, diff, domrel, tarballs *.pre-e14)
- [x] analysis tools (05948f7): snt_superset.py bins, added_pattern.py, regen_full.sh OLD_TAG/NEW_TAG
- [x] v2 9.8 nh (19:33), v3 53.5 nh (40:09), 0 failed; post job 6048472 (5:21): checks 0 FAIL in 9660
      files (runs/al27/snt-e14-check/superset-*.md/.tsv)
- [x] added-element analysis (runs/al27/snt-e14-check/pattern-<H>.md): 1805 rows (v2 312 / 584, v3
      311 / 598), all in [1e-12, 1e-9), none in TCM; no round-off of exact zeros (22 symmetry-zero
      files per variant: no row; bin counts scale with bin width; every added element present in
      the other variant with a different size and either sign = shifted zero crossings)
- [x] regen (runs/al27/variants-md-e14), al27-variants.md (4.1/5.3 spliced, 5.1 count, section 1),
      decomposition note, tarballs (v2 a5ac25e2..., v3 64ecf9c5...; *.pre-e14 deleted after zstd -t),
      weekend addendum, al27-jobs.md (63.4 nh)
- [x] CI PASS frontier-cpu at 935e993 (log runs/al27/snt-e14-logs/ci-frontier-cpu.log)
