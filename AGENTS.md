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

- Use `tools/pascal-test.sh` with L1 host checks, L2 isolated kernels, L3 targeted sanitizers, L4 Bonsai 2B regression, and explicitly planned L5 acceptance. Select affected groups and justify evidence reuse in the stage report. [Pascal validation guide](docs/pascal/PASCAL-TEST-OPTIMIZATION.md)
- Run exact tests. Keep the numerical tolerances and record runtime, toolchain, artifacts and result status. Reuse the revision's cubin cache, starting fresh only for module-load validation. Reopen full-model instrumentation when evidence is invalidated.
- On Acer use `CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata" nice -n 15 cargo check --locked -j 2` (add `--tests` for test changes) and authorized exact CPU tests or portable test artifact builds. Use `RUSTFLAGS="-C target-cpu=x86-64-v3"` for transfer builds. Run GPU tests, sanitizers and benchmarks on Lenovo.
