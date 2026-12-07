# 27Al dark-matter NREFT responses: VS-IMSRG(2) operator files, three variants

(Copy of the README of `$IMSRG_WORK/runs/al27/release/al27_responses_2026-12-01.zip`, sha256
6ed9f0c103904b66da438fb1e0499ff70da26affde0942b0344349fb398fddc8, 89 MB.)

Produced with the imsrg rewrite (C++20/Kokkos, repository branch `develop`) on OLCF Frontier,
2026-11-26 to 2026-12-01. These files reproduce and extend the owner's 2024 VS-IMSRG(2) 27Al
response calculations (imsrg++ fork `cheshyre/imsrg` commit 79e9330, "bleeding_edge").
Release assembled 2026-12-01 from develop 83d9717.

## 1. What is in here

```
al27_responses/
  README.md                      this file
  MANIFEST.txt                   file counts and sizes per directory
  docs/                          the reports the numbers below come from (copies from the repository)
  v1_compat/<H>/                 variant 1: imsrg++ fork 79e9330 behaviour emulated
    flow/                        IMSRG(2) flow outputs (see 1.2)
    responses/                   operator .snt files from the float64 ("native") Omegas
    responses_me2jp/             the same operators from the float32 ME2JP Omegas (format check)
  v2_default_unsplit/<H>/        variant 2: rewrite defaults, unsplit Magnus operator
    flow/  responses/
  v3_split_0.25/<H>/             variant 3: as v2, Magnus operator split at omega_norm_max = 0.25
    flow/  responses/
```

`<H>` is the Hamiltonian: `N2LOsat` or `DN2LOGO` (ΔN2LO_GO(394)).

### 1.1 `responses/`: the response operators

For every variant and Hamiltonian: **2,415 files** = 34 operator columns × 71 momentum transfers
+ TCM.

* Operator families (NREFT shorthands of the fork, normalizations as in the fork; Fitzpatrick et
  al. 2013 notation), each for protons (`p`) and neutrons (`n`):

  | Family | Multipoles L | Rank-0 (scalar) or tensor file |
  |---|---|---|
  | FM | 0, 2, 4 | FM0 scalar; FM2, FM4 tensor |
  | FPhipp (Φ'') | 0, 2, 4 | FPhipp0 scalar; FPhipp2, FPhipp4 tensor |
  | FPhitp (Φ̃') | 2, 4 | tensor (new; not in the 2024 runs) |
  | FSigmap (Σ') | 1, 3, 5 | tensor |
  | FSigmapp (Σ'') | 1, 3, 5 | tensor |
  | FDelta (Δ) | 1, 3, 5 | tensor |

  17 operators × 2 nucleon species = 34 columns. FM and FPhipp carry a √(4π) as in the fork; Σ', Σ''
  and Δ carry 1; FPhitp = √(4π)·Phitp (owner decision, 2026-11-26; Φ̃' = Φ' + ½Σ, Hermitian, even L
  only, J = 2, 4 being the multipoles that survive for the 5/2⁺ ground state). Details:
  `docs/` and the repository's `design/50-al27-responses.md` §3-4.
* Momentum transfer q = 0, 15, 30, ..., 1050 MeV (71 values); the number after the last `_` in a
  file name is q in MeV.
* `TCM`: the centre-of-mass operator of the fork (ħω = 16 MeV), transformed like the operators
  (for centre-of-mass checks in the shell-model calculation).
* File format: KSHELL ("tokyo") `.snt`, valence space sd shell above a 16O core. Scalar operators:
  one- and two-body matrix elements (two-body normalized and antisymmetrized, imsrg++
  conventions). Tensor operators (file names ending `_2b.snt`): reduced matrix elements as written
  by imsrg++'s tensor writer. Proton-neutron two-body elements of scalar operators are isospin
  averaged, as in the fork's writer (the 2024 files have the same convention).
* File names: v1 uses the fork's names `<H><name>.snt` (e.g. `N2LOsatFM0p_150.snt`,
  `N2LOsatFSigmap1n_300_2b.snt`, `N2LOsatTCM.snt`); v2/v3 use `<H>_<name>.snt`
  (`N2LOsat_FM0p_150.snt`, ...).
* Number format and cut-off: v1 uses the fork's writer (6 significant digits for tensor files,
  elements with |v| < 1e-7 omitted). v2/v3 use the rewrite's writer with 16 significant digits and
  keep every element with |v| ≥ 1e-14 (owner decision D79, 2026-12-01; `output.snt_cutoff =
  "absolute"`, `output.snt_cutoff_threshold = 1e-14`).
* Also in each `responses/`: `resolved_config.toml` (the full configuration of the farm run),
  `work.txt` (the work list), and for v1 the comparison tables against the 2024 archive
  (`compare-all.txt`, `compare-archive.txt`, `compare-native.txt`).

### 1.2 `flow/`: the IMSRG(2) solution

* `<H>.snt`: the decoupled valence-space Hamiltonian (sd shell, 16O core).
* `results.json`: HF, MBPT(2) and IMSRG energies, stage ends (steps, s, E0, norms), number of Omegas.
* `flow.txt`: the per-step flow log (s, E0, norms). For v3 N2LOsat it was restored from a
  bit-identical rerun after an accidental overwrite (its `wall_s` column comes from the rerun).
* `resolved_config.toml`: the full configuration of the flow (reproduce with
  `imsrg --config resolved_config.toml`).
* Logs: `flow1.log`, `flow2.log` (v1, CPU) or `flow-gpu.log` and `flow_summary.md` (v2/v3, GPU).
* Not included: the Omega files, checkpoints and binaries (see section 5). Use the TCM in
  `responses/`, not a TCM file from a flow directory.

## 2. The three variants

| | v1 compat | v2 default, unsplit | v3 split |
|---|---|---|---|
| Purpose | reproduce the 2024 archive to 1e-4 | rerun with the rewrite's solver | rerun with a split Magnus operator |
| `run.compat` | `imsrg_fork_79e9330` (fork bugs M15-1 and AL-F1 emulated, imsrg++ integer tensor norm) | none | none |
| Magnus step `domega` | 0.2 | 0.1 | 0.1 |
| Magnus splitting `omega_norm_max` | 50000 (unsplit, 2 Omegas) | 50000 (unsplit, 2 Omegas) | 0.25 (42 / 40 Omegas) |
| E0 N2LOsat (MeV) | -213.961460 | -213.956872 | -214.428763 |
| E0 ΔN2LOGO (MeV) | -217.066365 | -217.070296 | -216.987333 |

Common physics setup (all variants):

* Target 27Al; HO basis ħω = 16 MeV, e_max = 14 for HF and natural orbitals (3N: NO2B, e3max = 24),
  IMSRG(2) in e_max = 10; intrinsic kinetic energy with A = 27.
* Reference: Hartree-Fock (linear mixing), then MBPT(2) natural orbitals, ordered by descending
  |occupation| (owner decision D72).
* Valence space: sd shell above 16O. Flow: Magnus expansion; stage 1 core decoupling with the
  `atan` generator, stage 2 valence decoupling with `shell_model_atan`; smax = 100, dsmax = 0.5.
* Interactions (read-only inputs in `/lustre/orion/nph123/proj-shared/nuccor_interactions/me_matthias/MEs/`):

  | H | 2N | 3N (NO2B) |
  |---|---|---|
  | N2LOsat | `NNLOsat/TwBME-HO_NN-only_N2LO_sat_bare_hw16.0_emax16_e2max32.me2j.gz` | `NNLOsat/NO2B_ThBME_N2LOsat_3NFJmax15_IS_hw16.0_ms16_32_24.stream.bin` |
  | ΔN2LOGO | `Delta_N2LOGO_394/TwBME-HO_NN-only_DN2LOGO394_bare_hw16.0_emax18_e2max36.me2j.gz` | `Delta_N2LOGO_394/NO2B_ThBME_DN2LOGO394_JJmax15_IS_hw16.0_ms16_32_24.stream.bin` |

## 3. Validation (details in `docs/`)

* **v1 against the 2024 archive** (target 1e-4 absolute):
  * Flows: every printed digit of the archived run logs.
  * H `.snt`: 5e-7, the archive's rounding.
  * TCM: all 6 one-body and 158 two-body elements identical.
  * All 31 archived operator columns per Hamiltonian: max |Δ| ≤ 1.0e-9 with native Omegas and ≤ 1e-6 with ME2JP Omegas; no element missing on either side.
  * Where the archive has no file, our operators are zero (≤ 1e-7): q = 0 for L ≥ 2 except FPhipp2, and q = 15 for FDelta5.
  * The six ΔN2LOGO FM2p values at q = 975-1050 MeV, which are placeholders in the archive (job J00011500 died), are produced here and continue smoothly from q = 945/960.
  * All 852 J = 5 outputs match. `docs/al27-v1-farm.md`.
* **GPU vs CPU:**
  * A native v1 farm rerun on GPUs equals the CPU run to 6e-18.
  * Test flows agree to ≤ 3.5e-16 (E0); test farm items to ≤ 6.1e-16.
  * A full emax-10 flow agrees to 3.5e-14 (E0) and 2.1e-12 (Omegas).
* **Restart:** a v3 flow killed by SIGTERM mid-flow and restarted is bit-identical to an uninterrupted run (`docs/al27-restart.md`).
* **v2 vs v1** (`docs/al27-variants.md`, `docs/al27-variants-decomposition.md`):
  * E0 differs by 4.6 / 3.9 keV.
  * Tensor elements differ by up to 0.10. Measured one compat option at a time, the operator side of this is the fork bugs v1 emulates: M15-1 at every rank L ≥ 1 (one-body only), plus AL-F1 for odd L. The scalar columns differ through the flow alone (domega 0.2 vs 0.1).
* **v3 vs v2:**
  * E0 differs by -0.47 / +0.08 MeV; the dominant operator elements by a median 4-9 %.
  * This is the truncation error of the unsplit Magnus(2) flow. ODE IMSRG(2) flows from the same H_0 agree with v3 to 15.5 / 2.2 keV in E0 (v2: 487 / 81 keV). Their scalar operators (FM0p_150, FPhipp0p_0) agree with v3 to 0.1-0.4 % (v2: 4-9 %).
  * v3's own step-size error is 1-8 keV, its split-threshold error about 1 keV.
* **Completeness of v2/v3:** every file of the earlier v2/v3 runs is an exact subset of the files here (chain farm-native ⊂ farm-native-full ⊂ farm-native-e14). Every element present in v1 is present in v2/v3, except the fork's exact zeros of FM0 two-body at q = 0. The 1,805 smallest elements (1e-12 to 1e-9) are physical zero crossings, not round-off.

## 4. Provenance

Machine: OLCF Frontier (project nph123). CPU runs: frontier-cpu-release preset (GCC 14, cray-libsci,
Kokkos OpenMP, 56 cores per flow). GPU runs: frontier-hip preset (ROCm 7.0.2, Kokkos HIP gfx90a with
OpenMP host space), one GCD (+ 7-14 host cores) per flow or farm rank. Code: imsrg rewrite,
repository branch `develop` (hub and GitHub); the binaries do not embed a commit, so the code
version is given as the commit each run was built from.

| Files | Run | Code | Slurm job(s) | Date (EST) |
|---|---|---|---|---|
| v1 `flow/` | IMSRG(2) flows, CPU, 2 Omegas each (written in float64 and ME2JP float32) | `feature/al27-production-scalar` (0da3558, merged into develop before the weekend) | (see `design/benchmarks/al27-production.md`) | 2026-11-26 |
| v1 `responses/` | farm from the native Omegas, CPU | develop e5ecee9 + farm scripts of `feature/al27-v1-farm` | 6006462 (J = 0/1 + TCM, 32 nodes), 6006851 (rest, 108 nodes) | 2026-11-26/27 |
| v1 `responses_me2jp/` | farm from the ME2JP Omegas, GPU | develop 0024e6c (GPU path) + farm scripts | 6007467 (60 nodes, with a native GPU rerun) | 2026-11-27 |
| v2/v3 `flow/` | IMSRG(2) flows, GPU, one node, one flow per GCD; v3 starts from v2's stored H_0 | develop 4583b44 + flow-chain scripts of `feature/al27-variants` | 6015996 | 2026-11-27 |
| v2/v3 `responses/` | farms from the native Omegas, GPU, cut-off 1e-14 | develop 2342b2a (+ a config-description fix; `feature/al27-snt-e14`) | 6048466 (v2, 30 nodes), 6048467 (v3, 80 nodes) | 2026-12-01 |

* Reference (2024 archive): `$IMSRG_WORK/inputs/al27/README_al27_provenance.md` and
  `al27_provenance/original/` (the owner's imsrg++ runs J000110xx-J000118xx, 2024-03-01).
* Reports: `docs/2026-11-27-weekend.md` (run report with timeline, validation table, node-hours;
  addenda 2026-11-30 and 2026-12-01 on the v2/v3 cut-off), `docs/al27-jobs.md` (every job with
  node-hours; total ~490 node-hours including development allocations and the two v2/v3 reruns).
* Decisions referenced (repository `design/00-requirements-and-decisions.md`): D67 (task), D72 (NAT
  order, tensor norm), D76 (variants and acceptance), D77 (scale), D79 (complete .snt files, 1e-14).

## 5. Not included (available on Frontier)

Under `/lustre/orion/nph123/scratch/mheinz/imsrg/runs/al27/<v1|v2|v3>/<H>/`:

* Omega files: `<H>_omega_NNN.opb` (float64, ~0.29 GB each; 2 per v1/v2 flow, 40-42 per v3 flow) and
  `<H>_me2jp_omega_NNN.{me1j,me2jp.bin}` (float32) with manifests `*_omegas*.toml`; occupation and
  basis files; `checkpoint/` (with the prepared H_0). The responses can be recomputed from these with
  `run.task = "transform"` (`tools/al27/farm_sweep.sh`).
* Superseded v2/v3 response sets `farm-native` (devel writer cut) and `farm-native-full` (cut-off
  1e-9), both exact subsets of the files here, were deleted on 2026-12-07 at the owner's request.
* Full tarballs of each variant tree: `al27_v1.tar.zst`, `al27_v2.tar.zst`, `al27_v3.tar.zst`
  (sha256 in `al27_tarballs.sha256`).
