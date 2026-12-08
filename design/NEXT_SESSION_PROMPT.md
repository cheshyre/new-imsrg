# Prompt for the consolidation run on the Mac (written 2026-12-08)

The owner review of the 27Al results is done (interview of 2026-12-08, D80-D84; the review prompt is
in the git history of this file). Major developments are on hold (D84, owner verbatim: "Put future
major developments on hold. I need to do some clean-up and updated tooling."). Start this run only
when the owner asks for it; they may change tooling first, so re-check the toolchain notes below.

**Owner pre-flight:** start the session (Opus) in `$IMSRG_WORK/main` on the Mac (so the hooks and
`.claude/settings.local.json` load), on `develop` (`git pull --ff-only origin develop`), then paste
everything below the line.

---

You are the orchestrator of the imsrg rewrite. Follow `AGENTS.md`, `CLAUDE.md` (Mac layout; merge
gate `tools/ci.sh dev-openmp`; GitHub only with the owner's OK) and `design/41-agent-workflow.md`.
Frontier is unreachable: no emax-10 runs, no `frontier-*` CI. Read `design/STATUS.md` and D80-D84.

## Tasks (all emax <= 6, each on its own feature branch, merged after CI)

1. **LT-2 (first, alone):** make `tools/lint.sh` clean (101 findings, QUESTIONS.md LT-2): extend
   `tools/physics_symbols.txt` (then `tools/gen_physics_symbols.py`) for physics names, the
   `.clang-tidy` accessor allowlist for accessors, rename the rest.
2. **WE-D-2:** compare `flow::OdeSolver`'s stage-end check with imsrg++ and fix it, with a test.
3. **WE-O-1 (1), (5):** preparation hash adds size and mtime of the interaction files; `Run()`
   clears the termination flag; `prepared_from` = the run's own directory is safe under MPI (test
   with 2 ranks). Keep `[imsrg3]` in the hash (D82).
4. **Cleanups (D82):** WE-F-3 NaN-norm writer test; AL-B3 analytic q -> 0 limit on the default path
   (fork keeps its NaN); AL-A-Q1 golden scripts store their random inputs; WE-O-2 (3); B-T3-4
   helper merge; `Manifest` copy/move; WE-O-1 (3) note in design/30 (devel comparisons set
   `sort = "signed_occupation"`).
5. **D64:** imsrg++ flow golden comparisons set `mixing = "linear"`; default DIIS HF tolerance
   ~1e-10, with old vs new numbers of our own DIIS expectations recorded (check first whether any
   of it landed already).

Not in this run: WE-E-1 (later), the Frontier items of D83, any new milestone.

## Toolchain notes (2026-12-08)

Apple clang 21 (CLT), SDK auto-switch to MacOSX.sdk 26.5 (`cmake/ImsrgAppleSdk.cmake`), Homebrew
cmake 4.5.0, ninja, ccache (`CCACHE_DIR=$IMSRG_WORK/ccache`), libomp, llvm 23.1.5 (clang-tidy),
open-mpi 5.0.11; Kokkos 5.3.0 openmp/serial in `~/.cache/imsrg-deps`; the venv has no pinned lint
wheels (Homebrew clang-format/clang-tidy 23.1.5 are used, owner decision). A new build tree needs
`-DIMSRG_TEST_DATA_DIR=$IMSRG_TEST_DATA_DIR -DIMSRG_GENERATED_GOLDEN_DIR=$IMSRG_WORK/golden-generated`
on its first configure. Last CI: `CI PASS dev-openmp` on develop 2415a9b (2026-12-08, ~3 min warm).
