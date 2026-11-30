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
- [x] 2. check job 6041776 (3 nodes, 14:38, 24 items, 0 failed); CI PASS frontier-cpu at edc0bb5.
  `snt_superset.py` (runs/al27/snt-check/superset-*.md/.tsv): (a) 0 FAIL: every row of the 24 old
  files present with byte-identical text, same order, same header/zero-body line. (b) added rows:
  TCM 2b 16 / 18 / 12 (v2 N2LOsat / v3 N2LOsat / v3 DN2LOGO), largest 1.06e-3 / 1.03e-3 / 8.4e-4;
  tensor 1b: v2 N2LOsat FSigmap3n_75 2 rows (max 4.0e-7), v3 DN2LOGO FDelta1p_105 2 rows (max
  1.1e-6); scalar 2b: v3 N2LOsat FM0p_405 1 row (1.03e-7), v3 DN2LOGO FPhipp0p_120 2 rows (max
  3.4e-8); the 16 spare items: nothing added. (c) every element present in v1 but missing before
  is present now (only exact zeros of the fork's FM0p_0 2b, |v1| <= 6e-17, stay absent). Apart
  from TCM the missing elements are small IN v2/v3: the quoted sizes were v1 values. FDelta1p (4,5)
  (DN2LOGO) crosses zero near q = 105-110 in v2 and v3 (v2: 2.7e-5 at 105, v3 1.1e-6), while v1 has
  3.5e-3 (odd rank, fork bugs); FM0p_405 nn element (4 5 4 5 J=4): v1 -1.009e-4, v2 -1.012e-4,
  v3 +1.03e-7 (zero crossing shifted; at q = 150 v3 = ODE IMSRG(2) to 0.1 %: 1.8010e-3 vs
  1.8028e-3, v2 1.9404e-3). (snt-check/{v2/N2LOsat,v3/N2LOsat,v3/DN2LOGO}, work lists there) + interim report
- [x] 3. submitted 15:03: v2 6041893 (30 nodes, walltime 0:45), v3 6041894 (80 nodes, 1:20); logs runs/al27/snt-full-logs; work lists farm-native-full/work.txt (TCM first). v2 done (19:36, 0 failed, superset check 0 FAIL: runs/al27/snt-full-check/superset-v2-*.md; v1-only still missing: tensor 2b 28 / 22 elements, |v1| <= 1.3e-5, and 2 tensor 1b (N2LOsat, |v1| <= 1.1e-7): single q points where the v2 value crosses zero (< 1e-9), e.g. N2LOsat FSigmap3n q = 15 / 30 / 45: -9.6e-7 / absent / +1.3e-5). v2 farm (30 nodes, TCM first) and v3 farm (80 nodes) into farm-native-full; acceptance
- [x] 4. reports, tarballs, addendum, jobs table
  - [x] v2 vs v1 tables spliced (6100c08); dominant_rel identical on old and new v2 files
  - [x] v2 tarball (job 6042200, sha256 0862c870...)
  - [x] v3 farm done (40:09, 0 failed); superset check 0 FAIL (login-node run, runs/al27/snt-full-check/login/; 4 processes, seconds); step-2 files byte-identical to the farm's
  - [x] post job 6042476 (afterok, 3:15): check 0 FAIL, v3 vs v2 sources, v3 tarball (sha256 98bed44d...)
  - [x] al27-variants.md 4.1/5.3 spliced, 5.1 counts and section 1 updated (93 kB); decomposition note; weekend-report addendum; jobs table (Lead F total 64.2 node-hours) v3 vs v2 tables, 5.1 text, decomposition note, v3 tarball, addendum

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

Step 3 (submitted 15:03, binary build/frontier-hip at edc0bb5 copied into each farm-native-full):
```
BACKEND=hip NODES_1=15 NODES_2=15 WALLTIME=00:45:00 JOB_NAME=al27-v2-farm-full \
  EXTRA_SETS=output.snt_cutoff=absolute LOGDIR=$IMSRG_WORK/runs/al27/snt-full-logs \
  tools/al27/farm_sweep.sh $R/v2/N2LOsat:N2LOsat_omegas.toml:native-full \
  $R/v2/DN2LOGO:DN2LOGO_omegas.toml:native-full
# v3: the same with v3, NODES 40 + 40, WALLTIME=01:20:00, JOB_NAME=al27-v3-farm-full
```
Failures: rerun with SPEC=FLOW:MANIFEST:native-full:FLOW/farm-native-full/failed-<jobtag>-s<k>.txt.
Acceptance: `snt_superset.py --old <H>/farm-native --new <H>/farm-native-full --v1 v1/<H>/farm-native`.

## State at hand-back (2026-11-30 ~17:35 EST)
All four steps are done. Run outputs: runs/al27/snt-check (step 2), runs/al27/{v2,v3}/<H>/farm-native-full
(step 3), runs/al27/snt-full-check (acceptance: superset-*.md/.tsv; login/ = the same v3 check run on
the login node), runs/al27/variants-md-full (regenerated report sources; old/ = the same tools on the
old farm-native files). Open: WE-F-1 (default of output.snt_cutoff), WE-F-2 (flow-directory TCM).
