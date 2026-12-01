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
- [ ] frontier-hip build (batch job 6048300, imsrg-f not up before ~12:48)
- [x] work lists farm-native-e14/work.txt (TCM first)
- [ ] v2 farm (30 nodes), v3 farm (80 nodes)
- [ ] added-element analysis: size bins [1e-14,1e-12), [1e-12,1e-10), [1e-10,1e-9); round-off of
      exact zeros? (q = 0 L > 0 files, FM0 q = 0 two-body, v2 vs v3 patterns)
- [ ] regen (regen_full.sh with OLD/NEW dirs), al27-variants.md, tarballs (*.pre-e14), addendum,
      al27-jobs.md, CI
