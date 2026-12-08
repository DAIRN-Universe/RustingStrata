# RS05-B — Experimental Bonsai inference on SM 6.1

**GO for review and a controlled Lenovo acceptance run after approval. NO-GO for hardware acceptance or general Pascal model support.** This stage connects the existing kernels to inference. The exact file, numerical tolerances, peak VRAM and fully integrated execution still need verification on Lenovo. RS04-D remains deferred until profiling the model. [RS05-A](RS05-A.md) · [RS04-C](RS04-C.md) · [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2)

## Supported execution

- `STRATA_EXPERIMENTAL_PASCAL=1` with `generate` or `score`, `--gpu --backend cuda`, one SM 6.1 device and one slot. The experimental path opens CUDA directly and propagates failures. The ordinary CUDA constructor retains its SM70 floor.
- The loader checks Bonsai's name, file size, geometry, full 320-tensor inventory, Hadamard profile and layer order. The Lenovo procedure verifies the exact file with SHA-256. The runtime checks structure and size. Context is bounded to 256 and the allocated chunk must be a multiple of four between 4 and 32 for FP32 vector-load alignment. A prompt can end with a shorter tail within that allocation. The acceptance profile is context 256 and chunk 32 with FP16 K/V.
- CPU tokenization, input embedding row lookup, dequantization and inverse Hadamard, and sampling follow the existing path. All layers and output projection use CUDA. Tensor weights stay in native Q2_0 or F32. The tied output is the one device upload of `token_embd.weight`.
- The runtime logs the loaded kernel configuration and checks NVRTC 12.x, CUDA binary target, the 49,152 B shared-memory block limit and loaded tile resources. Model prefill provides position and the buffer extents to `attn_prefill_m_at`. It checks the KV allocation before either forward updates state, then checks the attention scratch regions and pointer alignment before launching `attn_prefill_pascal_256` with 34,944 B dynamic shared memory. Decode uses the existing one-query-head split kernel and gated merge. The loader checks the shared memory and thread limits of both functions. The exact model decode path needs testing.
- CUDA Graph capture and verify GEMM are disabled for this profile. Single-token decode retains DP4A GEMV and prompt projections retain FP32 FMA GEMM. The gate rejects speculative decode, adapters, host/growing KV, prompt and lookup caches, and unsupported attention features and multimodal paths. It also excludes the ordinary CUDA/Vulkan fallback. The HIP prefill ABI accepts the new extent argument and preserves its launch choice. No CUDA source or dependencies changed.

At context 256 and chunk 32 the source-derived subtotal is about **560 MiB** before a saved recurrent state, or **579 MiB** with it. This uses 535,690,496 B of weights, 3,145,728 B of KV, 20,201,472 B per live/saved recurrent state, 2,887,680 B of prefill slab, and the persistent decode buffers and signs from RS05-A. The CUDA module, context, allocation granularity, and temporary workspaces affect measured peak. The fixture's separate projection probes also upload one real layer matrix at a time.

## Lenovo acceptance

Run these commands after review from the frozen candidate checkout. Preserve the existing RS04-C logs and cubin. A new isolated cache records which cubin the candidate actually uses. The existing driver and NVRTC installation are sufficient for this procedure. The local RustingStrata and independent llama.cpp builds are separate. [Lenovo setup](RS01.md)

```bash
set -euo pipefail
export RS05_B_GGUF="$HOME/models/Ternary-Bonsai-2-2B-Q2_0.gguf"
test "$(stat -c %s "$RS05_B_GGUF")" = 546689504
printf '%s  %s\n' c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650 \
  "$RS05_B_GGUF" | sha256sum --check

rs05_logs=$(mktemp -d "$HOME/rs05-b.XXXXXX")
printf '%s\n' "$rs05_logs"
export XDG_CACHE_HOME="$rs05_logs/cache"
export CARGO_TARGET_DIR="$PWD/target"
export RS05_B_LOGITS="$rs05_logs/cuda-logits.f32"
export STRATA_NVRTC="$HOME/.local/opt/nvrtc-12.9.86/lib/libnvrtc.so.12"
export LD_LIBRARY_PATH="$(dirname "$STRATA_NVRTC")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset STRATA_EXPERIMENTAL_PASCAL STRATA_NO_GRAPH STRATA_LLAMA_NUMERICS STRATA_KV STRATA_KV_K STRATA_KV_V STRATA_KV_Q8
unset STRATA_KV_HOST STRATA_KV_GROW_MOE STRATA_KV_WINDOW STRATA_SPEC_SNAP STRATA_VERIFY_GEMM
unset STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW STRATA_GEMV_BLOCK STRATA_GEMV_BLOCK_DENSE
unset STRATA_NO_DP4A STRATA_GEMM_TC STRATA_NVRTC_OPTS STRATA_RPW STRATA_RPW_DENSE STRATA_PLE
{
  git rev-parse HEAD
  git status --short
  git diff HEAD --binary
  git ls-files -z src Cargo.toml Cargo.lock | xargs -0 sha256sum
  rustc --version
  cargo --version
  sha256sum "$RS05_B_GGUF" "$STRATA_NVRTC" src/gpu_model/pascal.rs
  nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv
} > "$rs05_logs/identity.txt"

cargo build --offline --locked --release --bin rustingstrata 2>&1 | tee "$rs05_logs/build.log"
cargo test --offline --locked --lib rs04_b_checks_pascal_launch_contract -- --nocapture 2>&1 | tee "$rs05_logs/rs04_b_checks_pascal_launch_contract.log"
rg -F '1 passed' "$rs05_logs/rs04_b_checks_pascal_launch_contract.log"
cargo test --offline --locked --lib rs02_kernel_policy -- --nocapture 2>&1 | tee "$rs05_logs/rs02_kernel_policy.log"
rg -F '1 passed' "$rs05_logs/rs02_kernel_policy.log"
cargo test --offline --locked --lib rs05_b_checks_bonsai_prefill_boundary -- --nocapture 2>&1 | tee "$rs05_logs/rs05_b_checks_bonsai_prefill_boundary.log"
rg -F '1 passed' "$rs05_logs/rs05_b_checks_bonsai_prefill_boundary.log"
cargo test --offline --locked --lib --no-run --message-format=json > "$rs05_logs/test-build.jsonl" 2> "$rs05_logs/test-build.stderr"
rs05_test=$(python3 - "$rs05_logs/test-build.jsonl" <<'PY'
import json, sys
paths = [r["executable"] for r in map(json.loads, open(sys.argv[1]))
         if r.get("reason") == "compiler-artifact" and r.get("executable")
         and r["profile"]["test"] and r["target"]["name"] == "rusting_strata"]
assert len(paths) == 1, paths
print(paths[0])
PY
)
sha256sum "$rs05_test" target/release/rustingstrata | tee "$rs05_logs/binaries.sha256"
```

Identify the GTX 1050 in `nvidia-smi -L` and make it CUDA device 0 by setting `CUDA_VISIBLE_DEVICES` to its GPU UUID. Use that same UUID for NVML sampling. Sample device-wide used VRAM before load through process exit, report the highest observed value alongside synchronized phase checkpoints, and record the idle baseline and other GPU activity. The sampling interval can miss sub-interval spikes.

```bash
export CUDA_VISIBLE_DEVICES=GPU-5a3cbf99-9a04-4c9a-e27d-cc3fc79aea2a
rs05_measure() (
  label=$1
  shift
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,memory.used,memory.free \
    --format=csv,noheader,nounits --loop-ms=50 > "$rs05_logs/$label.vram.csv" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
  sleep 0.2
  kill -0 "$sampler"
  "$@" 2>&1 | tee "$rs05_logs/$label.log"
)

export STRATA_EXPERIMENTAL_PASCAL=1
"$rs05_test" cuda::pascal_prefill::hardware::rs05_b_bonsai_attention_dispatch \
  --exact --ignored --nocapture --test-threads=1 2>&1 | tee "$rs05_logs/attention.log"
rg -F '1 passed' "$rs05_logs/attention.log"
rs05_measure numerical "$rs05_test" gpu_model::pascal::tests::rs05_b_bonsai_cuda \
  --exact --ignored --nocapture --test-threads=1
rg -F '1 passed' "$rs05_logs/numerical.log"
test "$(stat -c %s "$RS05_B_LOGITS")" = 4966400
find "$XDG_CACHE_HOME" -name '*.cubin' -type f -exec sha256sum {} + | tee "$rs05_logs/cubin.sha256"
```

The attention probe compares both production dispatch paths against causal f64 attention at the 256-row capacity using FP16 KV. It checks the output canary, an oversized prefill rejection and the one-head split scratch layout. The model fixture runs 65 prompt IDs with a 32+32+1 split and four teacher-forced decode inputs. It exercises the gated attention path at a nonzero prefix, checks per-layer convolution FIFO and DeltaNet state after prefill and decode against the Rust CPU implementation, checks reset and alternate chunk boundaries, and replays a token after restoring device state. Its projection probes exercise actual 2048- and 6144-wide Q2_0 tensors and the corresponding explicit signs. The CPU dots use Q8-per-32 activations for DP4A, and FP16-rounded weights and activations for FP32 FMA. Output canaries check that both projections stay within their result buffers. The printed times exclude model load and cubin compilation. For memory and synchronization diagnostics, run this same fixture with `compute-sanitizer --tool memcheck --error-exitcode 1` before the test executable, and repeat with `--tool synccheck` if available. Set `RS05_B_LOGITS` to a fresh path for those runs. Record unavailable diagnostics as UNAVAILABLE. These probes cover the target profile.

## Independent numerical comparison

Use the CPU build of the pinned llama.cpp revision in RS01. The harness below evaluates the same input IDs and writes five full vocabulary rows with FP16 K/V. It has no RustingStrata dependency. Run it from the llama.cpp checkout built with shared libraries. Record the commit, loader output and compiler. Flash attention is explicitly disabled in the CPU reference. Use a separate host with the same GGUF if needed. [Pinned reference build](RS01.md#llamacpp-как-эталон) · [Pinned llama.cpp C API](https://github.com/ggml-org/llama.cpp/blob/0541e50e2fd463b376a3332fd891243aa5ce9c6a/include/llama.h)

```bash
test "$(git rev-parse HEAD)" = 0541e50e2fd463b376a3332fd891243aa5ce9c6a
cat > "$rs05_logs/reference.cpp" <<'CPP'
#include "llama.h"
#include <cstdio>
#include <memory>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != 248320) return 4;
    std::unique_ptr<FILE, decltype(&fclose)> out(fopen(argv[2], "wb"), fclose);
    if (!out) return 5;
    auto decode = [&](std::vector<llama_token> tokens, bool save) {
        if (llama_decode(ctx.get(), llama_batch_get_one(tokens.data(), tokens.size()))) return false;
        if (!save) return true;
        const float *logits = llama_get_logits_ith(ctx.get(), -1);
        return logits && fwrite(logits, sizeof(float), 248320, out.get()) == 248320;
    };
    for (int start : {33, 65, 97}) {
        std::vector<llama_token> tokens;
        for (int t = start; t < start + 32 && t <= 97; ++t) tokens.push_back(t);
        if (!decode(tokens, start == 97)) return 6;
    }
    for (int token : {100, 101, 102, 103}) if (!decode({token}, true)) return 7;
    return fflush(out.get()) == 0 ? 0 : 8;
}
CPP
c++ --version | tee "$rs05_logs/reference-compiler.txt"
test -r build-cpu/bin/libllama.so
c++ -std=c++17 -O2 -Iinclude -Iggml/include "$rs05_logs/reference.cpp" \
  -Lbuild-cpu/bin -l:libllama.so -Wl,-rpath,"$PWD/build-cpu/bin" -o "$rs05_logs/reference"
"$rs05_logs/reference" "$RS05_B_GGUF" "$rs05_logs/reference-logits.f32" 2>&1 | tee "$rs05_logs/reference.log"

python3 - "$RS05_B_LOGITS" "$rs05_logs/reference-logits.f32" <<'PY'
from array import array
from math import isfinite, sqrt, fsum
import sys

def load(path):
    vals = array("f")
    with open(path, "rb") as f:
        vals.frombytes(f.read())
    if sys.byteorder != "little":
        vals.byteswap()
    assert len(vals) == 5 * 248320 and all(map(isfinite, vals)), path
    return vals

gpu, ref = map(load, sys.argv[1:])
failed = False
for row in range(5):
    start = row * 248320
    a, b = (v[start:start + 248320] for v in (gpu, ref))
    diffs = [x - y for x, y in zip(a, b)]
    rel = sqrt(fsum(d*d for d in diffs) / max(1e-30, fsum(y*y for y in b)))
    peak = max(map(abs, diffs))
    ga, gb = (max(range(len(v)), key=v.__getitem__) for v in (a, b))
    ref_margin = b[gb] - max(v for i, v in enumerate(b) if i != gb)
    print(f"row {row}: relative L2={rel:.6g}, max abs={peak:.6g}, "
          f"argmax CUDA={ga}, llama.cpp={gb}, llama.cpp top-2 margin={ref_margin:.6g}")
    failed |= rel > 0.05 or peak > 1.0
sys.exit(failed)
PY
```

### Provisional RS05-B acceptance limits

Apply these limits to each comparison in the fixture before calling the Lenovo run a pass. They remain provisional until the hardware and reference results are reviewed. A failure requires diagnosis. Any revised limit needs a documented rationale and review before a new acceptance run.

| Comparison | Relative L2 maximum | Maximum absolute error |
|---|---:|---:|
| Gated 8/2/256 prefill and decode vs causal CPU f64 attention on identical FP16 KV | `1e-5` | — |
| Signed Hadamard vs CPU, both widths | `1e-6` | `1e-5` |
| Q2_0 DP4A GEMV vs scalar dot with Q8-per-32 activations | `1e-4` | `1e-4` |
| Q2_0 FP32 FMA GEMM vs scalar dot with FP16 operand rounding | `1e-4` | `1e-4` |
| Full-vocabulary logits vs Rust CPU and pinned llama.cpp CPU, per row and per reference | `0.05` | `1.0` |
| Per-layer convolution FIFO vs Rust CPU, after prefill and decode | `0.08` | `0.8` |
| Per-layer DeltaNet state vs Rust CPU, after prefill and decode | `0.10` | `0.3` |
| First decode after restoring saved state vs original first decode | `1e-6` | `1e-5` |
| Prefill logits with alternate chunk boundaries vs original | `1e-4` | `0.002` |
| First decode after alternate chunk boundaries vs original | `0.005` | `0.1` |

Compared outputs must be finite. Canaries, step contents and the expected split layout must pass their exact checks. Full-vector errors are the primary checks. Inspect argmax differences alongside the score margin. RS06 covers broader numerical validation.

## First generation and negative checks

From the RustingStrata checkout, use the same environment and shell functions. Run the numerical comparison before claiming first-inference acceptance. Record the CLI prefill and generation rates and the test's separate phase times. Generate the same prompt twice with fresh processes and compare reply text locally if repeatability needs investigation.

```bash
rs05_prompt='The following is a short factual explanation for a curious reader. Explain in plain language why a clear daytime sky usually appears blue, why the color changes near sunset, and what air molecules have to do with both observations. Start with one sentence.'
rs05_measure generate target/release/rustingstrata generate --model "$RS05_B_GGUF" \
  --gpu --backend cuda --device 0 --ctx 256 --chunk 32 --kv f16 --mtp 0 --temp 0 \
  --vram-margin 256 --prompt "$rs05_prompt" -n 32

rg 'gen ([1-9]|[12][0-9]|3[0-2]) tok' "$rs05_logs/generate.log"
awk -F, '$2 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ { ++n; u=$2+0; if (u>peak) peak=u }
  END { if (!n) exit 1; print "sampled device-wide peak MiB:", peak }' "$rs05_logs/generate.vram.csv"

# Confirm the opt-in, backend, KV and speculation guards. Each command must fail for its stated reason.
rs05_reject() {
  case_name=$1
  reason=$2
  shift 2
  if "$@" > "$rs05_logs/reject-$case_name.log" 2>&1; then
    printf 'Unexpected success in %s\n' "$case_name" >&2
    return 1
  fi
  rg -F -- "$reason" "$rs05_logs/reject-$case_name.log"
}
rs05_args=(generate --model "$RS05_B_GGUF" --gpu --ctx 256 --chunk 32 --prompt test -n 1)
rs05_reject opt-in 'requires sm_70' env -u STRATA_EXPERIMENTAL_PASCAL target/release/rustingstrata "${rs05_args[@]}" --backend cuda
rs05_reject backend 'one device/slot' target/release/rustingstrata "${rs05_args[@]}"
rs05_reject kv 'FP16 K/V' target/release/rustingstrata "${rs05_args[@]}" --backend cuda --kv q8
rs05_reject speculation 'drafts' target/release/rustingstrata "${rs05_args[@]}" --backend cuda --mtp 1
```

Acceptance needs a successful CUDA-only generation, finite logits and passing numerical checks, supported dispatch with diagnostics recorded, and a recorded VRAM peak within the card's available budget. Review the experimental startup record for SM 6.1, FP16 KV and the loaded tile resources. A missing exact model, reference failure, CUDA launch error, numerical mismatch or incomplete memory record leaves acceptance open.

## Acer verification

Source and launch-ABI review, whitespace checks, and syntax checks of the shell and Python snippets. The integrated build, CUDA execution, independent reference comparison and timings are pending on Lenovo.
