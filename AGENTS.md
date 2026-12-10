# AGENT Instructions

## Project

- This fork develops experimental NVIDIA Pascal CUDA support, currently targeting SM 6.1, while preserving upstream compatibility.
- Read [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2) and relevant `docs/pascal/` reports before changing code. If unavailable, request the current criteria.
- Keep stage-specific requirements in issues and reports.

## Branches & Upstream

- `main`: upstream integration baseline.
- `experimental/cuda-pascal`: permanent Pascal development branch.
- Verify remotes and branches. Merge approved upstream revisions into `main`, then merge `main` into the Pascal branch.
- Review relevant upstream changes and reference projects before each new stage.
- Prefer merges over rebases. Never force-push.
- Freeze the tested revision during hardware validation.
- Commit, push, merge, or delete branches only when explicitly authorized.

## Development

- Inspect the worktree before editing. Preserve unrelated user changes and limit staging to the approved scope.
- Gate features by compute capability and hardware limits.
- Use DP4A only in supported, validated paths. Follow the current numerical policy.
- Explicitly reject unsupported modes. Never silently fall back to CPU or Vulkan. Any fallback must be approved, visible, and validated.
- Preserve SM70+ CUDA, HIP, and Vulkan compatibility.
- Avoid unnecessary refactoring.
- Retain license notices and pin external references to immutable commits, versions, or dates.

## Hardware & Validation

- Acer: development and static review.
- Lenovo: current validation target, GTX 1050 Mobile, SM 6.1, 2 GiB VRAM.
- Use the latest hardware report for exact environment details.
- Run builds and hardware tests only within the approved scope. Do not change the toolchain without authorization.
- Validate numerical correctness before optimization.
- Repeat relevant regressions after upstream integration.
- Static checks, SKIP, and UNAVAILABLE are not hardware PASS.
- Preserve tested revisions, baselines, logs, and environment details.

## Workflow

- Follow the approved scope and acceptance criteria.
- Document unrelated defects separately.
- Record changes, verification results, limitations, and GO/NO-GO in `docs/pascal/`.
- Stop for review before starting the next stage.
## Test Policy

- Use `tools/pascal-test.sh`. Levels: `fast` (check + CPU unit tests, every change), `targeted` (plus GPU tests of the touched component), `hardware` (plus one Bonsai 2B Q2_0 run), `acceptance` (plus sanitizers, control logit `cmp`, llama.cpp, negative CLI checks; for stage completion or upstream integration).
- Run exact tests (`--exact`), never the full suite. Reuse one build directory and CUDA cache per revision; use a fresh cache only for module-load tests.
- Sanitizers and Racecheck only at acceptance, or when kernel synchronization/shared memory changed.
- CPU results never replace hardware results. Do not relax tolerances. Record times in the stage report.
- On Acer, run lightweight compilation checks only: `nice -n 15 cargo check --locked -j 2` (add `--tests` when test code changes) with `CARGO_TARGET_DIR=/opt/rust/target/RustingStrata`. Defer release builds, full test suites, CUDA hardware tests, benchmarks, and Compute Sanitizer to Lenovo.
