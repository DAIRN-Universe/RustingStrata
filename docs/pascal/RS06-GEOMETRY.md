# RS06 — Generalized Pascal attention geometry

The original `nkv == 2` prefill check and the `HD=256, Q/KV=8/2` decode check reflected the configurations with model-path evidence. The kernels use head ratios and strides at launch time. The patch defines a computational contract for candidates and keeps the evidence requirements at the model boundary. The design starts at `9c0041f8e49d0c05710f4404a0f884a9e6c70bf9`. [RS06-H](RS06-H.md) · [RS05-FINAL](RS05-FINAL.md) · [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2) · [Issue #6](https://github.com/DAIRN-Universe/RustingStrata/issues/6)

## Geometry and resource audit

| Operation | Computational contract and bounds |
| --- | --- |
| Tiled prefill | SM 6.1, contiguous FP16 K/V, FP32 Q/accumulation, eight warps and 32 keys per tile. Grid is (query tiles, Q heads). Q head `h` uses KV head `h / (nh / nkv)`. Query width is `nh × HD`, KV row width is `nkv × HD`. HD 64/128/256 select 32/32/16 query rows per tile and 16,512/28,800/34,944 B dynamic shared. Shared-memory size depends on the tile, independent of the number of heads. The planner checks the approved format, pointer alignment on the backend path, live prefix, two-word step, Q/K/V/gate/output lengths, grid and narrowing conversions. |
| Decode and merge | For one token the one-head grid is `(nh, 16)`. In a grouped test the grid is `(nkv, 32)`, with `G = nh / nkv`. Grouped kernels handle G=1/2/4/8 with at most eight query heads per block and at most 2048 Q elements per block. Merge independently strides each head by `splits × (HD + 2)`. It expects the same split regime and an optional second-half FP32 gate. The model path requires gate and uses only the 16-split one-head route. The slab reserves `nh × 32 × (HD + 2)` floats and is checked on load with the Q/K/V projections, output and step extents. |
| Decode shared memory | One-head decode uses `8 × HD × sizeof(f32)` dynamic shared (2048/4096/8192 B). Grouped HD128 G=4 uses one synchronous FP16 K/V stage on SM 6.1 (20,480 B total dynamic). Other grouped HD128 ratios use two stages (36,864 B). Grouped HD64 and HD256 use register loads on SM 6.1. Merge uses 1024 B static shared for split weights. The resource probe reads compiled static/dynamic limits, max threads, registers and local bytes per thread. The applicable ceiling is 49,152 B per block. Measure register allocation, spills and launch success on Lenovo. |
| KV write/read | Prefill writes FP16 at `(position × nkv × HD) + offset`. Fused decode RMSNorm/RoPE uses `((position × nkv) + head) × HD`. The inner stride is HD in either path. Reading attention, writing KV and per-layer allocation use the same `nkv × HD` row extent. The model checks both allocations against the live range before changing state. |
| Integer and VRAM bounds | The candidate envelope validates positive head counts, divisibility, G=1/2/4/8, HD=64/128/256 and at most eight KV heads. The ceiling keeps `nh ≤ 64`. At ctx 4096 the largest K or V allocation is 8,388,608 FP16 elements and decode has at most 528,384 FP32 partials. These fit the current CUDA integer ABI, and the aligned KV strides meet vector-load constraints. The largest per-layer K+V cache is 32 MiB at ctx 4096. Actual residency depends on the GGUF, recurrent state, scratch, driver and configured margin. The pre-load check budgets validated weight bytes, KV, recurrence and margin. Allocations and a post-load free-memory check enforce the actual budget. |

The eight-KV-head ceiling bounds the candidate envelope for this stage. The kernel does not require a power-of-two KV head count. The matrix below selects the four requested counts. Runtime prefill keeps the RS04-C two-KV-head family, and runtime decode keeps RS05's 8/2 at HD256. Model admission checks both plus the separate architecture, tensor, Hadamard, DeltaNet, RoPE and memory contracts. GQA ratio 4 alone cannot establish the safety or residency of a different model. [CUDA launcher](../../src/cuda/mod.rs) · [Prefill plan](../../src/cuda/pascal_prefill.rs) · [Model checks](../../src/gpu_model/pascal.rs)

## Matrix and acceptance evidence

| KV heads | G=1 | G=2 | G=4 | G=8 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 2/1 | 4/1 | 8/1 |
| 2 | 2/2 | 4/2 | **8/2** | 16/2 |
| 4 | 4/4 | 8/4 | **16/4** | 32/4 |
| 8 | 8/8 | 16/8 | 32/8 | 64/8 |

Each row runs with HD 64, 128 and 256 for 48 geometries. L1 checks the plan, resource arithmetic, buffer lengths and both runtime gates. L2 isolated decode checks gated one-head and grouped decode/merge at prefixes 1, 31, 32, 33, 128, 256, 512, 1024 and 4096. It uses the independent f64 FP16-KV reference, verifies empty/active split payloads and guards the first future row and output. Independent deterministic K/V values distinguish positions and heads in the larger candidates. L2 prefill combines the existing two-KV-head coverage with full/chunked 65-query and tile-tail cases and gated prefill → decode at the 4096-row boundary. It checks bit-exact KV storage and canaries in addition to the existing numerical tolerances. The focused 16/4 suite starts with HD256 and also runs HD128 and HD64.

L3 attention adds representative 1/1, 16/4 and 64/8 cases to the existing synchronization fixture. It crosses the long-prefix boundary at 16/4 and covers short/partial tiles and split paths at the minimum and maximum head counts. Existing HD128 staging cases stay in the suite. A clean synthetic run earns evidence for the exercised contracts. Runtime promotion also requires production dispatch with the relevant head widths and KV strides, fused RMSNorm/RoPE-to-cache, model logits and actual memory on Lenovo. For 16/4, first inspect the existing Bonsai 9B Q2_0 file's exact SHA-256, GGUF head and value widths, RoPE, DeltaNet and tensor inventory. The observed rejection establishes the reported head counts and the old guard. HD256 for the exact GGUF and the 2 GiB residency plan remain to be verified. Streaming is tracked separately. [RS04-C](RS04-C.md) · [Incremental validation](PASCAL-TEST-OPTIMIZATION.md) · [Issue #4](https://github.com/DAIRN-Universe/RustingStrata/issues/4)

## Acer and Lenovo commands

Run L1 on Acer with the configured target directory. Use the portable optimized transfer build, GPU UUID, environment, evidence directory and hash checks from the [Issue #6 runbook](PASCAL-TEST-OPTIMIZATION.md#acer-build-and-lenovo-run). For warm Lenovo measurements, prepare or reuse the matching cubin and keep the test binaries and GPU configuration frozen. The CUDA source and compile policy are unchanged.

```bash
CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata" CARGO_PROFILE_TEST_OPT_LEVEL=0 \
  RUSTFLAGS="-C target-cpu=x86-64-v3" tools/pascal-test.sh L1
```

```bash
set -euo pipefail
: "${PASCAL_BUNDLE:?}" "${STRATA_NVRTC:?}" "${RS05_B_GGUF:?}" "${RS05_CONTROL_LOGITS:?}"
export STRATA_NVRTC RS05_B_GGUF
results=$(mktemp -d /tmp/pascal-rs06-geometry.XXXXXXXX)
export XDG_CACHE_HOME="$results/cache"
runner=tools/pascal-test.sh
artifact=(--lib-bin "$PASCAL_BUNDLE/lib-tests")

"$runner" L2 --group module "${artifact[@]}" --timeout 1800s --out "$results/module"
"$runner" L2 --group attention-16-4 "${artifact[@]}" --timeout 600s --out "$results/L2-priority"
"$runner" L2 --group geometry "${artifact[@]}" --timeout 600s --out "$results/L2-geometry"
for tool in memcheck synccheck initcheck racecheck; do
  "$runner" L3 --group attention --sanitizer "$tool" "${artifact[@]}" --timeout 600s \
    --out "$results/L3-$tool"
done
"$runner" L4 "${artifact[@]}" --timeout 900s --out "$results/L4"
cmp "$RS05_CONTROL_LOGITS" "$results/L4/bonsai-plain.f32"
```

The priority command can be omitted when running the complete geometry group in one campaign. The full group already runs the focused fixture. Keep timings and memory measurements for each group. A timeout is INCOMPLETE. The RS05 full-model Racecheck does not need to be repeated for this synthetic geometry expansion. Address discrepancies, resource failures or sanitizer findings before any runtime policy change.

## Verification

Acer L1 passed with Rust 1.95.0 and the portable CPU baseline. Cargo check took 10.53 s, the CLI test build took 20.38 s, and the library test build took 22.07 s. All 21 exact host tests passed in 1.05 s of combined process wall time. Test discovery verified all names in the default L1, L2 and L5 plans, the module and geometry selections, the priority 16/4 selection, all four L3 attention selections and the L4 model selection. The runner and documented Bash commands passed syntax checks. Raw host evidence is in `/tmp/rustingstrata-rs06-geometry-l1/` on Acer.

**GO for targeted Lenovo validation. NO-GO for runtime promotion.** Lenovo L2–L4 are NOT RUN. An Acer preflight for 16/4 returned NOT RUN with exit 2 because NVIDIA tooling was unavailable. Bonsai 9B admission is pending the matrix and sanitizer results, production-path evidence, exact GGUF audit and a measured memory budget.
