# Hand-off: Lead F, complete v2/v3 .snt files (2026-11-30)

Branch: feature/al27-snt-complete (hub), base develop ca12a1c. Node chain: imsrg-f
(`IMSRG_SLURM_JOBNAME=imsrg-f`). Brief: orchestrator, 2026-11-30 14:10 EST.
Runs (never in git): `$IMSRG_WORK/runs/al27/snt-check/` (step 2),
`$IMSRG_WORK/runs/al27/{v2,v3}/<H>/farm-native-full/` (step 3). Jobs: design/benchmarks/al27-jobs.md,
section "Lead F (complete v2/v3 .snt)". Budget <= 90 node-hours.

## Problem
v2/v3 farms used the imsrg-devel writer: relative cuts against full emax-10 norms (scalar 1b/2b:
1e-7 x norm; tensor 1b: 1e-7 x integer tensor norm; tensor 2b: 1e-9 absolute), so elements up to
~7e-3 (TCM 2b), 2.3e-4 (scalar 2b), 3.5e-3 (tensor 1b) are missing compared with v1 (fork writer).

## Decisions
* `output.snt_cutoff = "devel"` (default) | `"absolute"`; absolute drops an element iff the devel
  rule drops it AND |v| < 1e-9, so an absolute file is a SUPERSET of the devel file (rows and
  value text identical, same order; the devel relative cut lies below 1e-9 only for norms < 1e-2,
  e.g. high-q operators). Number format and stream-state quirks unchanged. The tensor quirk (2b
  rows inherit the 1b row format) does not matter in practice: the 20 v3 tensor files with no 1b
  row (L >= 2 at q = 0) also have no 2b row.
* `"absolute"` with the fork writer (`run.compat = imsrg_fork_79e9330`) is a config error (v1
  output unchanged); NuShellX writers ignore the key; output table, so in no hash.
* farm_sweep.sh: `OUT_<i>` (output directory per spec), `EXTRA_SETS` (extra `--set`), `LOGDIR`;
  every step also sets `output.flow_file` and `checkpoint.directory` into its output directory.
* Check tool tools/al27/snt_superset.py: OLD rows must be an ordered subsequence of NEW rows with
  identical value tokens; reports added rows and the v1-only elements recovered / still missing.
* Step 2 runs 8 items per spec on one node each (3 nodes): the brief's 6 items plus spare items
  across families/L/q (free: the node time is set by TCM).

## Tasks
- [x] 1. writer option (feature/al27-snt-cutoff 83b0de8, merged 794fa6d; V-64; CI PASS on its branch); CI of the merged branch running (log runs/al27/snt-check/logs/ci-frontier-cpu-edc0bb5.log)
- [x] check tool snt_superset.py (feature/al27-snt-superset e70644b, merged edc0bb5; 11 tests; OLD = NEW trial on v2 N2LOsat: 0 FAIL, 2.8 s with 32 jobs)
- [x] farm_sweep.sh OUT_<i>/EXTRA_SETS/LOGDIR (dry-run checked)
- [x] frontier-hip build of this branch at edc0bb5 (build/frontier-hip; config with the key validates)
- [ ] 2. check job 6041776 (submitted 14:45) (snt-check/{v2/N2LOsat,v3/N2LOsat,v3/DN2LOGO}, work lists there) + interim report
- [ ] 3. v2 farm (30 nodes, TCM first) and v3 farm (80 nodes) into farm-native-full; acceptance
- [ ] 4. reports, tarballs, addendum, jobs table

## Launch commands
Step 2 (after the hip build):
```
C=$IMSRG_WORK/runs/al27/snt-check; R=$IMSRG_WORK/runs/al27
BACKEND=hip NODES_1=1 NODES_2=1 NODES_3=1 WALLTIME=00:40:00 JOB_NAME=al27-snt-check \
  EXTRA_SETS=output.snt_cutoff=absolute LOGDIR=$C/logs \
  OUT_1=$C/v2/N2LOsat OUT_2=$C/v3/N2LOsat OUT_3=$C/v3/DN2LOGO tools/al27/farm_sweep.sh \
  $R/v2/N2LOsat:N2LOsat_omegas.toml:check:$C/v2/N2LOsat/work.txt \
  $R/v3/N2LOsat:N2LOsat_omegas.toml:check:$C/v3/N2LOsat/work.txt \
  $R/v3/DN2LOGO:DN2LOGO_omegas.toml:check:$C/v3/DN2LOGO/work.txt
```
