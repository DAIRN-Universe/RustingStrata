# RS07-A — Independent Static Review of Dense Layer Streaming

**Issue:** [DAIRN-Universe/RustingStrata#4](https://github.com/DAIRN-Universe/RustingStrata/issues/4)
**Branch:** `experimental/cuda-pascal`
**Review date:** 2026-12-10
**Scope:** Static audit only — no code modified, no builds/tests/hardware runs executed.

**Decision for Lenovo hardware validation: `CONDITIONAL GO`** (0 Critical, 2 High, 5 Medium, 3 Low findings; see §6 and §8).
**Bonsai 9B status:** remains **`NO-GO`** pending RS07-A Lenovo hardware PASS, RS05 Racecheck closure, and exact Bonsai 9B GGUF/budget audit.

---

## 1. Reviewed Base SHA and Local Diff Scope

- **Base `HEAD`:** `9d7ffa873d3faf4f37b6e1003c9622690ec04085` (`feat(pascal): implement RS06 Bonsai practical runtime`).
- **Uncommitted local changes reviewed** (`git status --short`, excluding untracked `.idea/`):
  - `src/gpu_model.rs` (+119 / -1): `DenseStream`, `STREAM_ALIGN = 256`, `stream_layer_tensors`, `build_dense_stream`, `GpuModel.stream`, `load_pascal_with_streaming`, `stream_stats`, `stage_stream_layer`, `load_part_with_stream`, decode callsite in `forward`.
  - `src/gpu_model/prefill.rs` (+1 / -0): prefill callsite `self.stage_stream_layer(il)?;` in `prefill_chunk_to`.
  - `src/gpu_model/pascal.rs` (+68 / -0): `check_streaming`, CPU test `rs07_a_streaming_rejects_resident_layers_over_n_layer`, ignored GPU test `rs07_a_dense_streaming_profiles`.
  - `src/main.rs` (+25 / -1): `--pascal-resident-layers` flag on `Engine`, `Engine::runner` dispatch + opt-in check, startup/finish streaming logs, CLI parse test `rs07_a_pascal_streaming_flag_parses`.
  - `AGENTS.md` (+1), `docs/pascal/RS06-B.md` (+2 / -2), untracked `docs/pascal/RS07-A.md`.

*(Verified directly via `git rev-parse HEAD` and `git diff`.)*

---

## 2. Reference Algorithm Comparison (Pinned Revisions)

All external references were inspected directly at pinned commits on 2026-12-10. No third-party code was copied or imported; comparison is algorithmic only.

| Reference & Pinned Revision | Inspected Entry Points | Mechanism & Sync Model | Difference vs RS07-A `DenseStream` | Reuse / Lesson for RS07 |
|---|---|---|---|---|
| **RustingStrata upstream** (base `9d7ffa87`, MIT) | `Backend::htod`/`sync`/`Buf::new` (`src/backend.rs`), `CudaBackend::htod_to` 64 MiB pinned ring (`src/cuda/mod.rs:209, 1464-1490`), `WeightArena` (`src/gpu_model/arena.rs`), `ExpertCache` (`src/expert_cache.rs`), `HostShare` (`src/gpu_model/host_share.rs`) | Static sub-buffer `Buf` views (`CHUNK_ALIGN = 256`); 64 MiB pinned staging ring for pageable H2D `>= 256 KiB`; `pin_host`/`host_register` for zero-copy DMA. | `DenseStream` directly reuses `Buf::new` views and the 64 MiB ring via `gpu.htod`. `ExpertCache`/`HostShare` are MoE-only. | Primary reuse base (§3). |
| **FlexGen** `Relaxed-System-Lab/FlexGen` @ [`47a71e7d`](https://github.com/Relaxed-System-Lab/FlexGen/commit/47a71e7d35fb3ed25487a46c3bee46280be94c7e) (2024-01-09, Apache-2.0) | `OptLM.generation_loop_normal` (`flexgen/flex_opt.py:928`), `load_weight(..., overlap=False)` (`L668`), `sync()` (`L810`) | Synchronous baseline iterates layers `0..L`, loads weights (`overlap=False`), runs compute, synchronizes via `torch.cuda.synchronize()`. Overlap variant adds separate copy stream + double buffers. | FlexGen also offloads KV/activations for large batch throughput; RS07-A keeps KV + DeltaNet state resident in VRAM and streams only tail layer weights for single-slot latency. | Validates RS07-A's synchronous single-buffer PoC structure before considering overlap. |
| **vLLM `PrefetchOffloader`** `vllm-project/vllm` @ [`ca04fba3`](https://github.com/vllm-project/vllm/commit/ca04fba3211d9a86d589a59b490eff3a8344aaa5) (2026-11-17, Apache-2.0) | `StaticBufferPool` (`vllm/model_executor/offloader/prefetch.py:61`), `PrefetchOffloader._hook_module_forward` (`L232`), `_wait_for_layer` (`L270`), `_ModuleOffloader.assign_buffer_slot` (`L507`) | Pre-allocates static GPU buffer slots; module parameters point permanently to static GPU buffers so forward needs no pointer swapping; uses stream events (`wait_event` / `wait_stream`) and handles CUDA graph capture explicitly. | RS07-A adopts the same **static-address view** insight (streamed `GpuTensor`s permanently reference `stream_buf + off`, zero kernel changes), using 1 slot and synchronous `sync()` instead of multi-slot async prefetch. | Confirms static-buffer view design; highlights the need for explicit graph-capture guard in `GpuModel` (Finding **M1**). |
| **DeepSpeed ZeRO-Inference** `deepspeedai/DeepSpeed` @ [`02dc2c80`](https://github.com/deepspeedai/DeepSpeed/commit/02dc2c80246c4d5070e0d36c2c088957cbf24033) (2026-12-10, Apache-2.0) | `PartitionedParameterCoordinator.fetch_sub_module` (`deepspeed/runtime/zero/partitioned_param_coordinator.py:333`), `release_sub_module` (`L515`), `__prefetch_nvme_param_partitions` (`L695`) | Dynamic parameter-level gather/release per submodule with configurable `prefetch_bucket_sz` and live parameter caps; supports partial GPU residency and CPU/NVMe offload. | Much heavier runtime coordinator designed for distributed/ZeRO-3 partitioned tensors; RS07-A uses whole-layer contiguous packing, which avoids per-tensor fragmentation and many tiny H2D calls. | Confirms coarse per-layer contiguous transfers (1 H2D/layer instead of 11–14 small H2D/layer) are better for low-VRAM single-GPU inference. |
| **AirLLM** `lyogavin/airllm` @ [`7c643a64`](https://github.com/lyogavin/airllm/commit/7c643a641b94bd52ed2e4e189273581d2f634a86) (2026-11-19, Apache-2.0) | `AirLLMBaseModel._pre_hook` (`air_llm/airllm/airllm_base.py:898`), `_post_hook` (`L914`), `load_layer_to_cpu` (`L439`), `move_layer_to_device` (`L609`) | Loads layer shards on-demand from disk/CPU, moves tensors to GPU in `_pre_hook`, evicts to `'meta'` in `_post_hook` (recent commit `7c643a64` showed per-layer `gc.collect` + `empty_cache` dominated latency: 123s → 7.8s when skipped). | RS07-A avoids per-layer alloc/free and disk reads altogether by pre-packing streamed layers in RAM and reusing one static `stream_buf`. | Strongly validates RS07-A's single pre-allocated `stream_buf` (zero per-layer `cuMemAlloc`/`cuMemFree` churn). |

---

## 3. Existing RustingStrata Mechanisms Available for Reuse

*(Verified against `src/` at `9d7ffa87`; note that `HostStore` and `PinnedArena` mentioned in Issue #4 do **not** exist in `src/` — they were conceptual names from `RS05-D1.md`.)*

1. **Already reused by RS07-A:**
   - `Backend::alloc`, `Backend::htod`, `Backend::sync`, `Backend::upload_type`, `Buf::new`, `GpuTensor::new` (`src/backend.rs`).
   - `CudaBackend::htod_to` 64 MiB pinned staging ring (`RING = 64 << 20`, `RING_MIN = 256 << 10`, `src/cuda/mod.rs:209, 1464-1490`): automatically handles each ~14–16 MiB packed layer transfer in one ring chunk without adding a second staging allocator.
   - `WeightArena` sub-view pattern (`CHUNK_ALIGN = 256`, `src/gpu_model/arena.rs:19, 66`): mirrored by `DenseStream` (`STREAM_ALIGN = 256`).
2. **Available for later stages (RS07-B / RS08, not required in RS07-A):**
   - `CudaBackend::pin_host_rw` / `host_is_pinned` (`src/cuda/mod.rs:1472, 1694`): could pin `DenseStream::layers` to eliminate the extra `Vec<u8> → ring` CPU memcpy if PCIe measurements justify it (subject to `ulimit -l` / RAM limits).
   - `weights::cold` (`src/weights.rs`): could release OS page-cache pages for tensors already copied into `DenseStream::layers` (useful for Bonsai 9B host RAM budgeting).
3. **Not reusable for dense streaming:**
   - `ExpertCache` (`src/expert_cache.rs`) and `HostShare` (`src/gpu_model/host_share.rs`) are hardcoded to MoE routed experts (`ffn_gate/up/down_exps.weight`).

---

## 4. Audit Verification & Classified Findings

### Verified Sound Properties (Source Evidence)
- **Ownership & lifetimes:** `DenseStream::buf: Buf` is kept alive both by `GpuModel.stream` and by each `GpuTensor`'s cloned `Buf` (`Arc` owner in `src/backend.rs:28`, constructed at `src/gpu_model.rs:242`). No dangling pointers.
- **Tensor layout & equivalence:** `stream_layer_tensors` (`src/gpu_model.rs:198-212`) covers all 14 Delta-layer tensors and all 11 Attn-layer tensors of Bonsai 2B (`18×14 + 6×11 + 2 global = 320`, exact match with `check_inventory` in `src/gpu_model/pascal.rs:56-90`). `F16 → F32` conversion (`src/gpu_model.rs:224-229`) matches `Backend::upload` (`src/backend.rs:305-312`) and `dequant_row(F16, ...)` (`src/quant/mod.rs:106`). `t.scale` is preserved via `.with_scale(scale)`.
- **Tied embedding/output weights:** `output` (`output.weight` fallback to `token_embd.weight`) and `output_norm.weight` are uploaded via `up(...)` (`src/gpu_model.rs:1242, 1246`), staying resident in VRAM and never aliasing `stream_buf`.
- **Synchronization at both execution callsites:** Both `forward` (`src/gpu_model.rs:3433`) and `prefill_chunk_to` (`src/gpu_model/prefill.rs:861`) call `stage_stream_layer(il)` **outside** `batch()`, `beside()`, and `copy_beside()` (`nb == usize::MAX && !in_copy`), so `htod()` submits to `&self.stream` (`src/cuda/mod.rs:1641`) and `sync()` (`wait()`, `src/cuda/mod.rs:1413`) waits on `&self.stream` (which already joined `&self.side` at the end of each `batch()`). Thus pre-overwrite sync and post-copy sync are sound for Bonsai 2B on CUDA SM 6.1.
- **KV-cache & recurrent state independence:** `kc`, `vc`, `conv`, `s` (`src/gpu_model.rs:1180-1181, 1198-1199`) are allocated in VRAM independently of `stream_buf`, preserving `save_state`, `restore_state`, `reset`, and `prefill_cached` multi-turn chat semantics.
- **Default resident path:** When `pascal_resident_layers` is `None` (or `== n_layer`), `stream_resident` is `None` (`src/gpu_model.rs:946`), `self.stream` is `None`, and `stage_stream_layer` returns immediately with zero extra GPU allocations.

### Classified Findings

#### Critical
- *None.* No memory corruption, buffer overrun, data race, or silent CPU/Vulkan fallback was found on the Bonsai 2B SM 6.1 path.

#### High
1. **`[H1]` `--pascal-resident-layers` without `STRATA_EXPERIMENTAL_PASCAL=1` is silently ignored on `OWN_ARCHS` and not rejected at `serve` startup**
   - **Location:** `src/main.rs:844` (inside `Engine::runner`), vs early returns in `Cmd::Generate` (`L2264-2300`), `Cmd::Chat` (`L2735-2812`), `Cmd::Serve` (`L2925`, `L5390`).
   - **Impact:** Passing `--pascal-resident-layers 18` without `STRATA_EXPERIMENTAL_PASCAL=1` on any `OWN_ARCHS` model (`gemma4`, `deepseek41`, `inkling2`, etc.) returns before `Engine::runner()` and silently ignores the flag. On `serve` without `--model`, the server starts and binds without rejecting the invalid flag. Violates `AGENTS.md` ("Explicitly reject unsupported modes").
   - **Fix:** Validate `engine.pascal_resident_layers.is_none()` immediately in `run()` when `!experimental_pascal()`.

2. **`[H2]` Existing tests leave key RS07-A acceptance criteria unchecked**
   - **Location:** `src/gpu_model/pascal.rs:536-589`, `src/main.rs:6512-6522`.
   - **Impact:**
     - `rs07_a_dense_streaming_profiles` compares logits with `rel <= 1e-4, abs <= 1e-3`, which is far looser than expected for identical weights/kernels on the same GPU (expected bit-for-bit `0.0` or `<= 1e-6 / 1e-5`) and could mask small-tensor corruption (norms/biases).
     - It runs teacher-forced 4 tokens (`[100, 101, 102, 103]`) rather than autoregressive greedy generation; does not test `prefill_cached` (the actual multi-turn chat path), `reset()`, or partial/alternate chunk boundaries under streaming.
     - It prints `loaded used` VRAM and `stream_stats()` via `eprintln!` with **no assertions** verifying `used_18 < used_24`, `used_12 < used_18`, exact `htod_transfers`, or exact `htod_bytes`; and captures no host RAM / RSS.
     - CPU unit tests do not cover `build_dense_stream` (alignment, bounds, F16→F32 packing) or rejection of `--pascal-resident-layers` without `STRATA_EXPERIMENTAL_PASCAL=1`.

#### Medium
3. **`[M1]` CUDA Graphs are not explicitly disabled by `GpuModel` when `self.stream.is_some()`**
   - **Location:** `src/gpu_model.rs:2295, 3315, 3392-3396`; relies solely on `if self.pascal { return f(); }` in `src/cuda/mod.rs:1848`.
   - **Impact:** Safe on Pascal today only indirectly via `self.pascal`. If streaming is ever invoked on non-Pascal CUDA or if graph policy changes, `stage_stream_layer`'s `sync()` inside stream capture will fail or record stale `stream_buf` addresses.
   - **Fix:** Gate `self.gpu.graph(...)` with `self.stream.is_none()` (e.g. `if !self.lora_host && self.stream.is_none()`).

4. **`[M2]` `pre-load` VRAM budget check omits resident weights, `stream_buf`, DeltaNet state, and scratch**
   - **Location:** `src/gpu_model.rs:948-953`.
   - **Impact:** `check_vram_budget(..., "pre-load")` only checks `vram_margin + kv_bytes(m, ctx)` (~259 MiB at ctx 256), ignoring ~340–550 MiB of weights, 16.11 MiB `stream_buf`, 19.27 MiB DeltaNet state, and scratch. Tight VRAM conditions will fail with raw driver OOM inside `load_part_with_stream` instead of a clean pre-load budget diagnostic.

5. **`[M3]` Unchecked size/alignment arithmetic, panicking layer index, and silent VRAM fallback in `lt`**
   - **Location:** `src/gpu_model.rs:212-254, 966, 1076-1080`.
   - **Impact:** `next_multiple_of`, `t.rows * t.cols`, `4 * t.rows * t.cols`, and `buf.addr() + off as u64` are unchecked; `ds.layers[il - ds.resident_layers]` uses panicking `[]`. Additionally, `build_dense_stream` does not reject `c.attn_sinks`, `qsa_on`, or looped `phys_layer`; for a future non-Bonsai model, unlisted layer tensors would silently fall through `lt()` to `arena.upload` (VRAM). Safe for Bonsai 2B today only because `check_bonsai` blocks those features.

6. **`[M4]` Synchronization invariant coupled to `CudaBackend` stream state & CPU busy-spin `wait()`**
   - **Location:** `src/gpu_model.rs:967-969`, `src/cuda/mod.rs:1413-1420, 1638-1643`.
   - **Impact:** `CudaBackend::sync()` only synchronizes `&self.stream`, whereas `htod()` routes to `&self.side`/`&self.copy` if `beside_active()` is true. Currently safe at both callsites, but unguarded against future refactors. Also, `wait()` spins with `std::hint::spin_loop()` twice per streamed layer (12–24 busy-waits/token), spiking CPU usage during H2D transfers (acceptable for PoC, should be observed on Lenovo).

7. **`[M5]` Mid-forward transfer failure state desync & `Runner::finish` H2D log timing**
   - **Location:** `src/gpu_model.rs:3433, 5186`, `src/gpu_model/prefill.rs:861, 1591`, `src/main.rs:567, 2945, 5474`.
   - **Impact:** A transfer error at layer `il` leaves layers `0..il-1` KV/DeltaNet state mutated while `self.pos` is unchanged (caller must `reset()` or `restore_state()`, same as existing `GpuModel` errors). H2D stats print only in `Runner::finish()` (EOF in `chat`, unload in `serve`), so `Ctrl-C` exits without printing transfer stats.

#### Low
8. **`[L1]` Pageable `Vec<u8>` double host copy and duplicate host RAM residency** (`src/gpu_model.rs:219`, `src/cuda/mod.rs:1475-1489`): Intentional for RS07-A PoC, but copies each layer through the 64 MiB ring and retains both mmapped GGUF pages and packed `Vec<u8>` (~93–187 MiB) in RAM.
9. **`[L2]` Staging buffer unit label** (`src/main.rs:840`): prints `buf_bytes >> 10` labeled `KB` (KiB) instead of `MiB`.
10. **`[L3]` Synthetic test sparse file size formula** (`src/gpu_model/pascal.rs:447`): uses `2048 * 248320 / 256 * 84` (`Q2K`, 166.87 MB) instead of `Q2_0`'s `2048 * 248320 / 64 * 18` (143.03 MB). Harmlessly oversized.

---

## 5. Memory and Transfer Budgets (Bonsai 2B Q2_0)

### Exact Source-Derived Sizes (`src/gpu_model/pascal.rs`, `src/quant/mod.rs`: `Q2_0` = 18 B / 64 elems, `F32` = 4 B)

- **`token_embd.weight` (tied `output`, resident):** `143,032,320 B` (`136.41 MiB`)
- **`output_norm.weight` (resident):** `8,192 B`
- **1 Delta layer (`18×`, `il % 4 != 3`):** raw `16,892,544 B` (`16.110 MiB`), packed (`STREAM_ALIGN=256`) `16,892,928 B` (`+384 B` padding)
- **1 Attn layer (`6×`, `il % 4 == 3`):** raw `14,764,032 B` (`14.080 MiB`), packed `14,764,032 B` (`0 B` padding)
- **All 320 tensors raw:** `535,690,496 B` (`510.87 MiB`)
- **Persistent DeltaNet state (`18×` resident):** `1,122,304 B/layer × 18 = 20,201,472 B` (`19.27 MiB`) *(cross-checked against RS05-FINAL measured `save_state()` jump: `670,333,007 - 650,131,535 = 20,201,472 B` — exact match)*
- **Persistent FP16 KV (`6×` Attn layers):** `12,288 B/tok` → `3.00 MiB` (`ctx=256`), `48.00 MiB` (`ctx=4096`)
- **Single reusable `stream_buf` (when `K < 24`):** `max(16,892,928, 14,764,032) = 16,892,928 B` (`16.11 MiB`)

### Per-Profile Budget Comparison (`ctx = 256, chunk = 32`)

| Metric | Baseline (24/0) | Streaming A (18/6: 4D+2A) | Streaming B (12/12: 9D+3A) | Source / Basis |
|---|---:|---:|---:|---|
| Resident weights (VRAM) | `510.87 MiB` | `418.27 MiB` | `323.64 MiB` | **Exact (verified)** |
| Reusable `stream_buf` (VRAM) | `0.00 MiB` | `16.11 MiB` | `16.11 MiB` | **Exact (verified)** |
| **Net VRAM saved vs 24/0** | `0.00 MiB` | **`76.49 MiB`** | **`171.12 MiB`** | **Exact (verified)** |
| Est. loaded device VRAM (`ctx=256`) | `~648 MiB`* | `~572 MiB` | `~477 MiB` | *RS05-FINAL measured; A/B **estimated** |
| Extra packed Host RAM (`Vec<u8>`) | `0.00 MiB` | `92.60 MiB` | `187.23 MiB` | **Exact (verified)** |
| H2D per forward pass | `0` (`0` xfers) | `92.60 MiB` (`6` xfers) | `187.23 MiB` (`12` xfers) | **Exact (verified)** |
| H2D in `rs07_a` test (8 passes: 3 pf + 4 dec + 1 replay) | `0` (`0` xfers) | `740.81 MiB` (`48` xfers) | `1,497.87 MiB` (`96` xfers) | **Exact (verified)** |
| H2D for 23-tok prefill + 128-tok decode (129 passes) | `0` (`0` xfers) | `11.67 GiB` (`774` xfers) | `23.59 GiB` (`1,548` xfers) | **Exact (verified)** |
| Est. decode throughput @ ~6 GB/s eff. H2D | `~63.3 tok/s`* | `~30–35 tok/s` | `~18–22 tok/s` | *RS05-FINAL measured; A/B **unverified estimate** |

---

## 6. Recommended Minimal Corrections (Before Lenovo Hardware Run)

1. **[H1]** Move the `--pascal-resident-layers` opt-in guard to `run()` in `src/main.rs` so it rejects before `OWN_ARCHS` dispatch and before `serve` binds, and add a unit test covering `!experimental_pascal()`.
2. **[H2]** Strengthen `rs07_a_dense_streaming_profiles` (`src/gpu_model/pascal.rs`):
   - tighten logit parity check against resident baseline (assert `rel <= 1e-6, abs <= 1e-5` and log exact L2/max-abs — expect `0.0`);
   - add autoregressive greedy decode (e.g. 16–32 generated tokens) and assert exact token sequence equality vs Baseline 24/0;
   - add `prefill_cached` (2-turn) and `reset()` parity checks under streaming;
   - assert VRAM monotonicity (`used_18 < used_24`, `used_12 < used_18`) and exact `stream_stats()` (`transfers`, `htod_bytes`, `buf_bytes`);
   - add a CPU unit test verifying `build_dense_stream` alignment/bounds/F16 conversion (or synthetic `check_streaming` + layout helper).
3. **[M1]** Add `&& self.stream.is_none()` to `GpuModel`'s `self.gpu.graph(...)` guards (`src/gpu_model.rs:2295, 3392`).
4. **[M3]** Replace unchecked arithmetic in `build_dense_stream` with `checked_mul` / `checked_add` / `checked_next_multiple_of`, use `.get()` in `stage_stream_layer`, and assert `!c.attn_sinks && c.idx_top_k == 0 && c.phys_layer.iter().copied().eq(0..c.n_layer)` in `build_dense_stream`.
5. **[M2]** *(Optional for RS07-A, required before Bonsai 9B)* Include estimated resident weights + `stream_buf` + DeltaNet state in the `pre-load` VRAM budget check.

---

## 7. Proposed Lenovo Validation Checklist (GTX 1050 Mobile, SM 6.1, 2 GiB VRAM)

Following `AGENTS.md` test policy (`--exact`, one build dir and cubin cache per revision):

1. **Fast / CPU tests (after applying §6 fixes):**
   - `tools/pascal-test.sh fast`
   - `cargo test --locked --lib gpu_model::pascal::tests::rs07_a_streaming_rejects_resident_layers_over_n_layer -- --exact`
   - `cargo test --locked --bin rustingstrata flag_tests::rs07_a_pascal_streaming_flag_parses -- --exact`
2. **Targeted hardware comparison (24/0, 18/6, 12/12):**
   - Run `STRATA_EXPERIMENTAL_PASCAL=1 RS05_B_GGUF="$MODEL" cargo test --locked --lib gpu_model::pascal::tests::rs07_a_dense_streaming_profiles -- --exact --include-ignored --nocapture`
   - Verify: logits match resident baseline (record exact L2/max abs), greedy generated tokens match 100%, `used_18 < used_24` (~76 MiB delta), `used_12 < used_18` (~171 MiB delta vs 24/0), `stream_stats()` matches §5 exact byte/transfer counts, `prefill_cached` & `reset()` pass.
   - Record process RSS (`/proc/<pid>/status` `VmHWM` or `/usr/bin/time -v`) and `nvidia-smi` peak VRAM for each profile.
3. **CLI `generate` & interactive multi-turn `chat`:**
   - Run `generate` (23-tok ChatML prompt, `-n 128`) on 24/0, 18/6, and 12/12; verify identical greedy text and record separate prefill/decode tok/s and H2D summary line.
   - Run interactive 3-turn `chat` on 18/6 and 12/12 (`--ctx 256` and `--ctx 1024`); verify history continuity, coherent replies, and clean EOF H2D summary.
4. **Negative & safety checks:**
   - `--pascal-resident-layers 18` without `STRATA_EXPERIMENTAL_PASCAL=1` → explicit error (no silent fallback or ignore).
   - `--pascal-resident-layers 25` with `STRATA_EXPERIMENTAL_PASCAL=1` → explicit error before CUDA allocation.
   - Excessive `--vram-margin` (e.g. `1900`) → explicit `Pascal VRAM budget exceeded` error.
5. **Memory/sync diagnostics & regression:**
   - Run `compute-sanitizer --tool memcheck` and `--tool synccheck` on `rs07_a_dense_streaming_profiles` (report if unavailable).
   - Confirm default resident path (`rs05_b_bonsai_cuda` without `--pascal-resident-layers`) shows no regressions.

---

## 8. Final Verdict

- **For RS07-A Lenovo hardware validation:** **`CONDITIONAL GO`**
  - *Basis:* Core `DenseStream` design (single 256-byte-aligned GPU staging buffer, permanent `Buf` views, synchronous `sync() -> htod() -> sync()` outside `batch()`/`beside()`, resident tied output/KV/DeltaNet state, untouched default path) has **0 Critical flaws** and aligns with vLLM's static buffer pool and FlexGen's synchronous reference loop.
  - *Conditions before running Lenovo validation:* Apply minimal corrections **H1**, **H2**, **M1**, and **M3** (§6) so CLI rejections, graph safety, checked arithmetic, and hardware assertions cover all Issue #4 acceptance criteria in one clean Lenovo pass.
- **For Bonsai 9B (RS07-B):** **`NO-GO`** until RS07-A passes Lenovo hardware validation, RS05 Racecheck is closed, and exact Bonsai 9B GGUF/memory budgets are audited.
