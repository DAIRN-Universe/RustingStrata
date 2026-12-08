# RS05-A — Bonsai target compatibility

**NO-GO for first inference at this revision.** The normal CUDA model backend rejects SM 6.1; the individual validated kernels do not establish full-model correctness. GO for review of a narrowly gated RS05-B implementation and its hardware acceptance, subject to the unresolved allocation and reference questions below. RS04-D performance remains open ([RS04-C](RS04-C.md), [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2)); no performance claim is made here.

## Evidence and identity

Analysis revision `e0c71f03ecee8967e6d42bc158118b5c82c39704`, branch `experimental/cuda-pascal`; untracked `.idea/` was present and left untouched. RS04-C hardware-tested revision is `1f4cf2ae8efc0e929ba13914f6c289de90a43ec0`, the only tracked difference is the RS04-C report, so the source code matches the hardware-tested revision; nevertheless the target model and integrated path were not tested. Target identity is **reported by** `~/rs05-a-logs/model-sha256.txt` and `model-size.txt`: SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`, 546,689,504 bytes. The GGUF itself was not supplied in this workspace; its bytes and log provenance cannot be independently verified here. All inventory below is transcribed from `bonsai-2b-gguf.txt`; preserve the logs with hardware results and re-hash the actual file before testing.

Metadata: qwen35, 24 layers, full attention every fourth layer, embedding 2048, FFN 6144, vocab 248320, context metadata 262144; attention 8/2 heads of 256, rotary dimension 64 and sections 11/11/10/0; DeltaNet 16/16 heads, 128/128 dimensions, convolution 6144 channels × 4; Hadamard v2 normalized, explicit signs, block 512, tied output. A full metadata context is not a feasible default on this GPU. The log prints only the first of 8192 sign values and the first of 150 weight names, so complete metadata content has not been checked.

## Tensor inventory

320 tensors, all file 0. `blk.*` groups identical names and shapes across layers; the source log lists each individual name. Type 0 is F32; type 42 is Q2_0 in this repository. There is no separate output tensor in the inventory.

| Count | Name | GGUF dimensions | Type |
|---:|---|---|---:|
| 18 | `blk.*.attn_gate.weight` | 2048, 2048 | 42 |
| 6 | `blk.*.attn_k.weight` | 2048, 512 | 42 |
| 6 | `blk.*.attn_k_norm.weight` | 256 | 0 |
| 24 | `blk.*.attn_norm.weight` | 2048 | 0 |
| 6 | `blk.*.attn_output.weight` | 2048, 2048 | 42 |
| 6 | `blk.*.attn_q.weight` | 2048, 4096 | 42 |
| 6 | `blk.*.attn_q_norm.weight` | 256 | 0 |
| 18 | `blk.*.attn_qkv.weight` | 2048, 6144 | 42 |
| 6 | `blk.*.attn_v.weight` | 2048, 512 | 42 |
| 24 | `blk.*.ffn_down.weight` | 6144, 2048 | 42 |
| 24 | `blk.*.ffn_gate.weight` | 2048, 6144 | 42 |
| 24 | `blk.*.ffn_up.weight` | 2048, 6144 | 42 |
| 24 | `blk.*.post_attention_norm.weight` | 2048 | 0 |
| 18 | `blk.*.ssm_a` | 16 | 0 |
| 18 | `blk.*.ssm_alpha.weight` | 2048, 16 | 0 |
| 18 | `blk.*.ssm_beta.weight` | 2048, 16 | 0 |
| 18 | `blk.*.ssm_conv1d.weight` | 4, 6144 | 0 |
| 18 | `blk.*.ssm_dt.bias` | 16 | 0 |
| 18 | `blk.*.ssm_norm.weight` | 128 | 0 |
| 18 | `blk.*.ssm_out.weight` | 2048, 2048 | 42 |
| 1 | `output_norm.weight` | 2048 | 0 |
| 1 | `token_embd.weight` | 2048, 248320 | 42 |

The 151 type-42 tensors occupy 528,777,216 bytes and 169 F32 tensors 6,913,280 bytes, totaling 535,690,496 bytes of tensor payload, calculated from logged dimensions and block sizes. File size additionally contains metadata, alignment and other overhead. These are payload estimates, not measured GPU allocations; tied output must be checked for actual allocation aliasing.

## Path and compatibility

`src/quant/mod.rs` maps ID 42 to Q2_0, 64 elements / 18 bytes; `src/cuda/kernels.cu` implements its dequant and integer dot, `(code - 1) * d`. CUDA registers it in `src/cuda/mod.rs`. RS04-C reports Q2_0 DP4A GEMV and FP32 FMA GEMM regression passes on its tested revision, on source code identical to this HEAD, but not through this model or at all target shapes. This is native quantized-weight execution, not proof of an end-to-end model run; verify the file's producer format independently against actual tensor bytes and an independent reference.

### Actual execution route and blockers

The loader validates Hadamard metadata (`src/config.rs:110`): it requires the complete 150-name list to match all rotatable matrices, validates sign values and widths, and requires inverse embedding and no separate output for tied v2. The dump truncates those lists, so the log cannot establish that the actual file passes these checks. qwen35 sets `q_gate=true` and `k_interleave=false`; the 4096-wide Q projection is eight 512-wide query/gate pairs. Six attention layers are 3, 7, 11, 15, 19, 23 (zero based); the others are DeltaNet. The output-head tensor is uploaded once from `token_embd.weight` (`gpu_model.rs:975`); embedding lookup does not create a second device copy.

**CPU work is present in the existing GPU route.** `Model::embed` (`src/model.rs:623`) reads and dequantizes the requested embedding row on the host and applies the inverse Hadamard there; `put_embed` and prefill upload the resulting floats. Tokenization and sampling also run on the host. This is the existing explicit model-input path, not evidence of CPU execution of transformer layers; however, project policy requires approval of any CPU fallback. Before RS05-B, clarify whether this host embedding preprocessing is acceptable under that policy; if a GPU-only embedding is required, a small GPU row-dequant/inverse-rotation integration is also needed. Do not call the current route wholly GPU-resident.

| Stage | Decode / chunked prefill path and evidence |
|---|---|
| Input | Tokenizer `src/tokenizer.rs` qwen35; host embedding above. `gpu_model.rs:2757` handles decode, `gpu_model/prefill.rs:704` chunked prefill. |
| Per-layer input | RMSNorm with residual, 2048-wide Hadamard and activation quantization for GEMV (`layer:3922`); prefill uses rotated FP32 activations and `gemm_dense`. |
| DeltaNet | QKV and gate projections consume rotated inputs; F32 beta/alpha consume unrotated norm output. Decode uses `conv_silu` including fused Q/K L2 norm for DK=128, `deltanet_strided` with A and dt bias, `norm_gate`, rotation and Q2_0 output GEMV. Prefill uses QKV GEMM, `conv_seq`, separate L2, beta/alpha GEMM and `ssm_gates`, `deltanet`, gated norm, rotation and output GEMM (`prefill.rs:846–908`). The different gate and normalization routes need matching state/output tests. NK=NV means the optional head regroup permutation is absent (`config.rs:175`). |
| Attention | Q/gate, K, V projections; Q/K RMSNorm, 64-dimensional RoPE, FP16 KV store, causal attention and sigmoid gate, 2048-wide rotation, output projection. Decode calls `attn_decode_q` and merge (`gpu_model.rs:4066` onward); prefill calls `attn_prefill_m_at` (`prefill.rs:995`). RS04-C tiled tests **did cover 8 query / 2 KV heads, HD 256**, gate and boundary cases, but invoked the test launcher, not the model path. Decode coverage did not establish the target's ordinary threshold-selected path or fused norm/RoPE/store. |
| FFN | Post-attention RMSNorm/residual and hidden rotation; Q2_0 gate/up, SiLU product, 6144-wide signed Hadamard, Q2_0 down and residual. Decode uses GEMV with fused Hadamard/SiLU; prefill uses GEMM, SiLU product and Hadamard separately (`gpu_model.rs:4215`, `prefill.rs:1035`). |
| Output | Final RMSNorm, 2048-wide rotation and tied Q2_0 output GEMV for decode (`gpu_model.rs:2814`); chunk prefill uses `dense_head` before the head. Full-vocabulary logits and sampling require reference comparison. |

**Integration blocker beyond the execution floor:** `attn_prefill_m_at` is a default trait method which discards host position and calls CUDA's legacy `attn_prefill_m`; the validated Pascal launcher in `pascal_prefill.rs` is currently test-only. The legacy HD256 kernel was reported above the SM 6.1 shared-memory budget in RS04-C. Merely relaxing `Gpu::new` would therefore not enable safe prefill. Connect the existing Pascal launcher through the real model call with checked buffer extents, step/position, mask/gate and resource contract, or explicitly reject chunked prefill until that is done. Use the RS04-C implementation handoff and reject unsupported masks, windows, sinks, KV modes and graph capture. Audit decode launch selection, mailbox, all fallback and graph paths before enabling the target; retain the gate for unsupported configurations and preserve SM70+, HIP and Vulkan dispatch. `STRATA_NO_GRAPH` currently disables graph capture but is a user setting, not a sufficient enforced policy.

## Memory accounting and limitations

The earlier slab estimate was wrong: it counted the 4096-float base twice. Below is a source-derived allocation estimate, **not a measured peak**. Assume one CUDA device, one slot, context C=2048, chunk P=128, FP16 KV, no speculation, host KV, LoRA or draft, and logged dense model configuration. One slot normally allocates the full requested C; growth is conditional (`gpu_model.rs:870`). Chunk is capped at C. Verify the actual configuration and allocator at runtime.

| Allocation | Bytes | Basis |
|---|---:|---|
| Uploaded weights | 535,690,496 | Logged tensor payload, including one 143,032,320-byte output-head upload from tied embedding. `Backend::upload` copies F32 and Q2_0 unchanged; embedding table otherwise remains host-side. Assumes each logged tensor is loaded once and no hidden extras; verify. |
| Live recurrent state | 20,201,472 | 18 × 4 × (3 × 6144 + 16 × 128 × 128). |
| Saved recurrent state | 20,201,472 | Additional single-slot device copy, allocated lazily on `save_state`; not necessarily present at load. Multi-slot saved copies use host buffers if available. |
| FP16 KV | 25,165,824 | 6 × 2 arrays × 2048 × 512 × 2; `kv_mode_words(0,n)=n`. In general 12,288 × C bytes; C=262144 requires 3,221,225,472 bytes for KV alone. |
| Decode intermediate `bufs` | 8,036,172 | `17 × 4 × 118179` floats from `gpu_model.rs:1175–1226`, including 4,491,264 bytes of attention partials (`17 × 8 × 32 × 258 × 4`), Hadamard scratch and quantized input scratch; assumes optional expert/shared/hyper fields are zero. No regroup permutation for NK=NV. |
| Decode x and logits | 17,025,024 | x: 17 × 2048 × 4 = 139,264; logits: 17 × 248320 × 4 = 16,885,760. Small IDs, steps, argmax and RoPE buffers are additional. |
| Hadamard signs | 32,768 | (2048 + 6144) × 4. |
| Prefill slab | 11,550,720 | `4 × P × (4096 + 6144 + 2048 + 6144 + 2048 + 32 + 2048)` = 90,240 × P. The first 4096 is x/h base; the five mixer regions follow; last 2048 is separate dense rotation. FFN region aliases mixer and is smaller. |
| Prefill integer and tile buffers | 2,096 | 16 × P + 48 × floor(P/128), with one effective expert and zero actual experts; see `Scratch::new`. |

These listed allocations total **637,906,044 bytes** (about 608.35 MiB), including the lazy saved-state copy. This is an accounting subtotal, not a proven lower bound or total peak: the model cannot currently reach these allocations on SM 6.1, tensor upload and optional-field assumptions remain to be verified, and omitted driver/module/context, allocator granularity, staging, transient and lazy workspaces can change it. Chunk P=4096 makes the slab 369,623,040 bytes, so the default/calibrated chunk must be recorded; automatic chunk reduction may occur on memory pressure (`src/main.rs:891`).

Speculation is excluded. If enabled, each DeltaNet layer additionally allocates `4 × (nsnap × 18432 + ceil(nsnap/stride) × 262144 + 17 × (6144 + 16 + 16))` bytes for snapshot and saved-input buffers, plus other speculative allocations. Parallel slots, KV growth (including old/new overlap), quantization/GEMM caches and graph allocations change the peak. Measure driver free/used and process peak, capture allocation sizes at load, prefill, decode and save/restore, with exact C/P, option flags and external GPU use. Distinguish host pinned memory and kernel shared/local memory from persistent VRAM. No fit or throughput claim follows from this subtotal.

## RS05-B — minimum integration and acceptance proposal

1. Freeze the reviewed source revision and model SHA; obtain an independent trusted reference run with matching GGUF, tokenizer, prompt token IDs, context, FP16 KV and deterministic settings. Resolve the host embedding policy first. Wire the validated Pascal prefill launcher into the model path with host position and checked buffer lengths; explicitly gate SM 6.1 model execution to the supported target/configuration, disable graph capture and reject unsupported mailbox, fallback, KV, speculative and attention modes until validated. Keep the current gate for everything else. Route existing Pascal attention, FP32 FMA prefill and validated DP4A decode; do not import a new kernel or alter global numerical policy.
2. Add focused tests on GTX 1050: actual type-42 blocks and target matrix widths 2048/6144 against independently decoded FP32 reference, GEMV and multi-row GEMM; Hadamard block 512 with actual signs, inverse embedding, tied-output rotation and full logits; DeltaNet 16×128 and conv 6144×4, zero and nonzero state, single versus chunked prefill and save/restore; attention 8/2/256, gate, partial RoPE, causal boundaries, nonzero prefixes, actual threshold-selected decode/merge and model prefill dispatch (the isolated tiled geometry already passed RS04-C). Include finite values, canaries and memory/synchronization diagnostics where available.
3. Compare deterministic per-layer intermediates and final logits on a short fixed token sequence against the reference, including prefill and multiple autoregressive steps; predeclare numerical tolerances from independent reference behavior before running, and report max absolute and relative L2 errors. Verify greedy token IDs as supplemental evidence, not the only oracle. Test explicit failures for unsupported configurations and no CPU/Vulkan fallback. Run relevant RS02/RS03/RS04-C regressions and preserve SM70+ dispatch checks.
4. Capture SHA-256, exact source and cubin identities, device, driver, NVRTC, configuration, allocation/peak VRAM, prompts and complete logs. Report unavailable diagnostics as UNAVAILABLE, never PASS. First inference requires all correctness and safety gates to pass within available VRAM. No optimization or RS04-D crossover decision is included.

No build or hardware test was run for RS05-A. The exact file bytes, independent numerical reference, target-specific kernel results, complete memory peak and full backend dispatch audit remain blockers; the table above is a source-level route map, not a proof that every launch is safe. Stop for review before RS05-B.
