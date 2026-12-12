# Incremental Pascal validation

Issue #6 starts from `1441a5c3f6c7adf125e0d40a96575039e07fb8e8` on `experimental/cuda-pascal`. RS05 acceptance covers the frozen Bonsai 2B Q2_0 candidate. The report records the binary provenance and limitations of the old archive. Issue #6 stays open pending targeted hardware results and measurement. [Issue #6](https://github.com/DAIRN-Universe/RustingStrata/issues/6) · [RS05-FINAL](RS05-FINAL.md)

## Inventory and coverage

| Existing evidence and exact fixtures | Input and computational coverage | Current use |
| --- | --- | --- |
| RS02 policy and SM70 admission, RS04 resource/source and launch plans, RS05/06 flags and model policies, Hadamard CPU reference and cache key | Host only. RS06 writes a sparse synthetic GGUF for metadata and tensor inventory. It exercises the context and VRAM estimator, malformed inventory and CLI modes. | L1. SM61 NVRTC source compilation remains a separate dependency-specific RS02 probe. |
| RS03-A module load | SM 6.1, NVRTC, source generation, function/resource checks, cold cubin compilation and a cache-hit assertion. | L2 `module` to prepare the revision cache. L5 retains the cold load step. |
| RS03-B/C/D add, DP4A GEMV, FMA GEMM | Synthetic arithmetic. GEMV covers Q2_0/PTQ1_0 K widths and nonuniform activations. GEMM covers the small and regular tiles with M/N/K tails. Both compare to CPU references with their existing rounding rules. | L2 `add`, `gemv`, `gemm`. L3 reuses each applicable exact fixture. |
| RS03-E KV store and decode/merge | FP16 storage bits, multiple offsets, output canaries, extreme data and HD=256 one-head and grouped decode. | L2 `kv`. L3 samples the coupled store/prefill/decode path. |
| RS04 tiled prefill | 168 synthetic causal cases across HD=64/128/256 and G=1/2/4/8, tails, gates, future-key poisoning, full/chunked and decode comparisons. | L2 `prefill`. L3 uses a subset of geometries with the same f64 reference and existing thresholds. L5 retains instrumented full-matrix runs. |
| RS05-B and RS06-H attention dispatch, decode matrix and prefill-to-decode | Synthetic despite the Bonsai name. FP16 KV, production 8/2/256 fixed one-head decode and low-level specialization tests. Model dispatch fixture checks invalid extents and unused split storage. | L2 `attention` and `decode`. `geometry` selects the combined attention, KV and geometry tests. |
| RS05-B `rs05_b_bonsai_cuda` | Real Bonsai 2B GGUF. CPU logits, recurrent state/FIFO, reset, save/restore and replay, alternate prefill boundaries, real-weight Q2_0 and in-place Hadamard. | L4 `bonsai` once. L5 retains the instrumented variants and archived comparisons. |
| RS05-U2/U3 external checks | Archived logits, pinned llama.cpp, negative CLI cases, real GGUF/resource and performance evidence. | L5. The runner executes the Rust checks and control `cmp`. External comparison and CLI/performance results require the planned runbook and review. |
| RS07-A tests and review on `dfccdaec` | Distinct branch with host pack/alignment and CLI checks plus a resident/streamed Bonsai GGUF fixture. | Future RS07 acceptance. Reports are available via `git show dfccdaec:docs/pascal/RS07-A.md` and `RS07-A-REVIEW.md`. |

[RS02](RS02.md) · [RS03-A](RS03-A.md) · [RS03-E](RS03-E.md) · [RS04-C](RS04-C.md) · [RS05-U2](RS05-U2.md#6-rs05-u3--команды-для-lenovo) · [RS06-H](RS06-H.md)

L2 adds four model-free tests. `dequant` decodes deterministic Q2_0 bytes on the CPU and compares exactly over five rows and repeated launches. `hadamard` checks an in-place signed 512-element transform across six blocks against a direct f64 matrix product. `conv` checks the FIR result, exact FIFO and snapshots across 517 channels, a short chunk and a repeated single-token path. `state` tests a 19-token DeltaNet recurrence with multiple head and value tiles, a partial second shared-memory stage, a scalar f64 reference, snapshot, device-to-device save/restore and exact replay. The integrated L4 test still exercises model position, layer iteration, actual tensor shapes and state operations together.

L3 attention covers all three head widths and G=1/2/4/8 using the existing fixture. It keeps a 65-query full/chunked case, gated 33-query partial tiles and a decode following prefill near KV length 4096. Each case uses multiple warps and head blocks and tests one-head and grouped decode. HD128 includes the G=4 single staging buffer and the other grouped double-buffer path. Gated and ungated paths and past/future KV boundaries are retained. L2 retains the full matrix, including finite extreme data and short split boundaries. The overlap means one restore/replay or one full CPU reference computation can support multiple contracts in a report. It does not make the four sanitizer tools interchangeable. [Attention test source](../../src/cuda/pascal_prefill/hardware.rs) · [Decode probe](../../src/cuda/pascal_attention_test.rs)

L3 `prefill`, `decode` and `kv` select the same coupled fixture. Run one of those groups per tool for a coupled change. `conv`, `add` and `dequant` are NOT APPLICABLE for Racecheck/Synccheck in these fixtures because their selected kernel paths have no shared exchange or barriers. Memcheck and Initcheck still apply. The conv probe uses `nn=0` in `conv_silu` and does not exercise fused norm. Use additional tests when the changed path includes fused Conv/RMSNorm/RoPE, prequantized activation layouts, device/host lifetime or launch paths that the selected synthetic fixture does not cover. L3 fixtures use initialized inputs and canaries where reference checks need them. Initcheck on those fixtures covers accesses to uninitialized device memory that they exercise. Canary and numerical checks also matter for initialized but stale or wrong data.

## Levels and selection

| Level | Trigger | Warm target |
| --- | --- | --- |
| L1 | Every change. Cargo check plus exact CPU policy/configuration tests. | 1 min excluding build |
| L2 | Changed kernels, dispatch or geometry. Select the affected group. | 5 min |
| L3 | Changed indexing, initialization, allocation, geometry or synchronization. Select the affected group and applicable tools. | 10 min per suite |
| L4 | Model-facing changes and stage/integration regression. | 15 min |
| L5 | Major changes invalidating broad evidence, unresolved findings or an explicit release plan. Requires `--full`. | Explicitly planned |

The levels run independently. `--list` prints the test plan without build, GPU or model access. `--group` selects one group and `--sanitizer` selects one L3 tool or `all`. Legacy `fast`, `targeted`, `hardware`, `rs06-h` and `acceptance` remain available. Kick off L2/L3/L4 individually when collecting timing and evidence. Legacy `targeted` and `hardware` compose levels. `acceptance` requires `--full` like L5.

Each execution directory contains a TSV with per-step elapsed wall time and status, numbered raw logs, shell-quoted commands, raw process exits and GNU time RSS. An exact-test summary must confirm one test ran and passed. Sanitizer PASS also requires a clean final summary and successful tool exit. Keep and review the raw sanitizer logs for warnings and unsupported instrumentation. An unavailable required dependency is NOT RUN. Timeout, signal or invalid test count is INCOMPLETE. Rust failures and sanitizer findings are FAIL. A selection with only NOT APPLICABLE checks exits 4. Missing prerequisites exit 2 and invalid or skipped test execution exits 3. A timeout propagates 124 (137 after forced kill) and failures propagate the underlying code. When several checks fail, use the individual recorded statuses and exit codes. L5 explicitly records pending manual checks as NOT RUN. Keep the official acceptance decision in the stage report.

## Evidence reuse and escalation

For each change, record the old revision, artifact hashes, covered contracts and new diff. Reuse evidence when the kernel and its generated CUDA source, NVRTC/options and compile policy, launch shape/specialization, tensor format, indexing, allocation/initialization, synchronization contracts, fixture and hardware/toolchain conditions remain equivalent. Include the full relevant call chain, such as FP16 KV creation, prefill position and bounds, decode split layout and merge. Compare the cubin identity and compile policy even when a Rust-only diff leaves `.cu` files untouched. A hash match by itself cannot establish that a new caller supplies equivalent inputs and buffer lifetimes.

- Documentation-only changes can reuse RS05 CUDA evidence. Host CLI argument changes trigger L1. Admission, device selection, mode or dispatch changes require tests of the backend path they can reach and L4 when model behavior can change.
- A tiled prefill synchronization change triggers L2 prefill/attention and applicable L3 tools, including Racecheck, Synccheck, Memcheck and Initcheck. Include L4 if the Bonsai path is affected. Reuse unrelated GEMV evidence after confirming compiler and launch contracts.
- New layouts or execution paths require new evidence. Add cases for changed staging, index boundaries, dispatch, initialization or reuse. Unknown impact, numerical deviations and sanitizer findings require expanded validation. Escalate to model-level instrumentation if targeted checks cannot resolve the effect.
- Racecheck diagnoses shared-memory hazards. Use Memcheck and boundary checks for global memory, Initcheck for initialization, Synccheck for barriers, and explicit producer/consumer ordering and lifetime checks for cross-stream and host/device transfers.

## RS06 and RS07 requirements

RS06 retains HD=64/128/256, G=1/2/4/8, KV boundary lengths through 4096 and full/chunked prefill. The older RS04 4097-row synthetic kernel case stays in the suite. The model limit remains 4096. L2 covers real backend 8/2/256 dispatch at ctx 256, 257, 512, 1024, 2048 and 4096 with synthetic inputs. The new 16/4 prefill fixture covers all three head widths, full/chunked comparison, KV writes and ranges through 4096 using the existing test-only launcher. L1 verifies that the model planner still rejects 16/4. Decode/merge resource and split-layout tests for 16/4, fused RoPE-to-KV, integrated transition, exact GGUF validation and a real memory budget are prerequisites for future admission. Bonsai 9B Q2_0 remains a future target.

For RS07, compare resident, mixed and fully streamed execution with identical tokens, context, chunking and exact model. Exercise layer alignment, last tensor and last layer extents, allocation failures, shutdown and rejection of unsupported modes. Verify host source and device view lifetime across prefill and decode. Trace H2D completion before the consuming launch, and consumption before overwrite or reuse. Use distinct per-layer patterns, repeated reuse, tail copies and synchronization checks, including event order across streams if introduced. Verify KV and recurrent state survive layer swaps and reset/save/restore correctly. Compare logits, per-layer or boundary state, token replay and chunked prefill with the resident reference under the approved numerical policy. Measure peak VRAM against the 2 GiB budget, reserve margin, peak host RSS, transfer bytes and warm runtime. Bonsai 2B is the mandatory resident reference. The separate RS07 acceptance plan must validate these contracts before any Bonsai 9B run.

## Acer build and Lenovo run

Run commands from the repository root. Freeze the exact source revision before transferring. The commands build portable test executables under the configured shared target root. Keep `CARGO_PROFILE_TEST_OPT_LEVEL=0` confined to Acer CPU verification. For Lenovo timings use the repository's optimized `[profile.test]` and record Cargo/rustc versions and build configuration.

```bash
set -euo pipefail
export CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata"
export RUSTFLAGS="-C target-cpu=x86-64-v3"
unset CARGO_PROFILE_TEST_OPT_LEVEL
bundle=$(mktemp -d /tmp/pascal-bundle.XXXXXXXX)
git rev-parse HEAD > "$bundle/revision"
git status --porcelain --untracked-files=no > "$bundle/tracked-status"
test ! -s "$bundle/tracked-status"
{
  cargo --version
  rustc -Vv
  printf 'RUSTFLAGS=%s\nCARGO_TARGET_DIR=%s\nCargo test profile, default features, --locked\n' "$RUSTFLAGS" "$CARGO_TARGET_DIR"
} > "$bundle/build.txt"
/usr/bin/time -o "$bundle/build.time" -f 'elapsed_seconds=%e host_max_rss_KiB=%M' \
  nice -n 15 cargo test --locked -j 2 --lib --bin rustingstrata --no-run --message-format=json \
  > "$bundle/cargo.jsonl" 2> "$bundle/build.log"
python3 - "$bundle" <<'PYBUILD'
import json
import shutil
import sys
from pathlib import Path

bundle = Path(sys.argv[1])
tests = {}
with (bundle / "cargo.jsonl").open() as log:
    for line in log:
        item = json.loads(line)
        if item.get("reason") != "compiler-artifact" or not item.get("executable") or not item["profile"]["test"]:
            continue
        for kind in item["target"]["kind"]:
            if kind in ("lib", "bin"):
                if kind in tests:
                    raise SystemExit(f"Duplicate {kind} test executable")
                tests[kind] = item["executable"]
if set(tests) != {"lib", "bin"}:
    raise SystemExit("Both library and CLI test executables are required")
for kind, output in [("lib", "lib-tests"), ("bin", "cli-tests")]:
    shutil.copy2(tests[kind], bundle / output)
PYBUILD
(cd "$bundle" && sha256sum lib-tests cli-tests > binaries.sha256 && ldd ./lib-tests ./cli-tests > ldd.txt)
printf '%s\n' "$bundle"
```

### Package and transfer a prebuilt revision

The commands above produce the **build record** on Acer. For L2–L4 transfers, run the packager against that record. It verifies the recorded clean source revision, portable flags and binary hashes, compares the committed runner's selected plans against the original revision, and checks exact test names against the ignored Rust harness. The package records the source revision and runner revision separately. The runner can be newer than the binary when the selected plans match.

The package contains `lib-tests`, the committed runner, selected exact tests, revision/build metadata, original binary checksums, a package-wide SHA-256 manifest and short instructions. Use `--with-cli` only when the receiver needs the separate CLI test executable. The standalone runner serves L2–L4. L1 and full L5 use the checkout and build workflow. The package uses local system libraries, Bash, GNU utilities and GNU time. On Lenovo, run with the NVIDIA driver, NVRTC 12.9.86 and companion builtins, and the validated Compute Sanitizer for L3. An archive requires the corresponding decompressor. Git, Cargo and Python are unnecessary on Lenovo.

On Acer, from the committed packaging checkout:

```bash
set -euo pipefail
build_record=/tmp/rustingstrata-rs06-fba8a80c.M5YcA2c3
revision=fba8a80cbd20b5ef9624c59e658d6536f8e03ad7
package="$HOME/rs06-hardware-$revision"
read -r -p 'Lenovo SSH destination (user@host or alias): ' lenovo
tools/pascal-bundle.sh --from "$build_record" --revision "$revision" --out "$package" \
  --select L2:module --select L2:attention-16-4 --select L2:geometry \
  --select L3:attention --select L4:bonsai --archive-zstd
sha256sum "$package.tar.zst"
scp "$package.tar.zst" "$lenovo:"
# Alternatively add --deploy "$lenovo" to pascal-bundle.sh instead of calling scp.
```

Omit the archive option for direct directory transfer (`scp -r`) or use `--archive` for gzip. Without `--select`, the package permits the default L2–L4 groups and the module probe. For a restricted package, select each group or alias that will be used, including the focused 16/4 selection if required. Pass `--sanitizer` to the runner to narrow a packaged L3 group to one tool.

On Lenovo, compare the archive hash with Acer's output, extract into a new directory, then check the file manifest before invoking its runner:

```bash
set -euo pipefail
revision=fba8a80cbd20b5ef9624c59e658d6536f8e03ad7
archive="$HOME/rs06-hardware-$revision.tar.zst"
read -r -p 'Expected archive SHA-256 from Acer: ' archive_sha
printf '%s  %s\n' "$archive_sha" "$archive" | sha256sum -c -
package=$(mktemp -d "$HOME/rs06-hardware.XXXXXXXX")
tar --zstd -xf "$archive" -C "$package"
(cd "$package" && sha256sum --check --strict SHA256SUMS)
test "$(cat "$package/revision")" = "$revision"

: "${STRATA_NVRTC:?absolute path to libnvrtc.so.12.9.86}"
: "${RS05_B_GGUF:?absolute path to existing Bonsai 2B Q2_0}"
: "${RS05_CONTROL_LOGITS:?archived RS05-C control f32 file}"
export STRATA_NVRTC RS05_B_GGUF
CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader |
  awk -F ', ' '/GTX 1050/ { uuid=$2; matches++ } END { if (matches != 1) exit 1; print uuid }')
test -n "$CUDA_VISIBLE_DEVICES"
export CUDA_VISIBLE_DEVICES
results=$(mktemp -d "$HOME/pascal-lenovo.XXXXXXXX")
# For an existing verified warm revision cache, set XDG_CACHE_HOME to its path
# and omit the module-load probe below.
export XDG_CACHE_HOME="$results/cache"
nvidia-smi -q > "$results/nvidia-smi.txt"
sha256sum "$STRATA_NVRTC" "$RS05_B_GGUF" "$RS05_CONTROL_LOGITS" > "$results/inputs.sha256"
printf '2f386873be30bd84916e0876316db86b28959eeed6d5b1b4b4c4a421a1cb2c6b  %s\n' \
  "$RS05_CONTROL_LOGITS" | sha256sum -c -

runner="$package/tools/pascal-test.sh"
artifact=(--package --lib-bin "$package/lib-tests")
"$runner" L2 --group module "${artifact[@]}" --timeout 1800s --out "$results/L2-module"
"$runner" L2 --group attention-16-4 "${artifact[@]}" --timeout 600s --out "$results/L2-priority"
"$runner" L2 --group geometry "${artifact[@]}" --timeout 600s --out "$results/L2-geometry"
for tool in memcheck synccheck initcheck racecheck; do
  "$runner" L3 --group attention --sanitizer "$tool" "${artifact[@]}" \
    --timeout 600s --out "$results/L3-attention-$tool"
done
"$runner" L4 "${artifact[@]}" --timeout 900s --out "$results/L4"
cmp "$RS05_CONTROL_LOGITS" "$results/L4/bonsai-plain.f32"
```

The runner checks the package again before selection or execution. It logs the original build configuration and package manifest hash, checks ELF dependencies with `ldd`, and probes driver-library resolution before a hardware test. The module probe confirms that the local NVRTC installation can load its companion builtins and compile the cubin. Record the software versions and physical UUID with the evidence. Use a warm cache for performance comparisons. The geometry group includes the focused 16/4 fixture and will repeat it if both commands are run.


| Lenovo L3 checks for Issue #6 | Tool selections |
| --- | --- |
| attention (includes decode/merge and KV) | racecheck, memcheck, synccheck, initcheck |
| gemv, gemm, hadamard, state | racecheck, memcheck, synccheck, initcheck for each group |
| add, dequant, conv | memcheck, initcheck for each group |

Before warm measurements, confirm the module log showed a compilation followed by a hit. Compare the before/after cubin manifests for warm runs. Leave NVRTC numerics and CUDA tuning at defaults and preserve the CPU governor, Turbo state and thermal conditions. The module uses `$XDG_CACHE_HOME/rusting_strata/*.cubin`. Its filename key includes generated source, arch and NVRTC major/minor plus options. The SHA-256 of the actual library and cubin provides stricter identity. Leave the CUDA driver JIT cache at the same setting across runs. Record any cache miss as cold time and repeat the affected measurement warm.

For GPU memory observations, sample device-total memory during each timed command with `nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,memory.used,temperature.gpu --format=csv -lms 250` in a second terminal and save its output with the group evidence. Record an idle baseline and end the sampler between groups. Use L4's synchronized phase checkpoints alongside the sampled maximum. Polling can miss short peaks, and display usage is included. Record the CPU power profile and relevant thermal changes with the logs. Keep GNU time's per-process RSS measure distinct from GPU memory and the old RS05 observed RSS.

L5 is for a separate approved campaign. With a fresh revision cache, the same binary inputs and the archived control, `tools/pascal-test.sh L5 --full --timeout 5400s` retains the full Rust and sanitizer tests. The external llama.cpp, CLI and comparison steps in the approved campaign complete the evidence. This command is outside the Issue #6 run above. [Full acceptance procedure](RS05-U2.md#6-rs05-u3--команды-для-lenovo)

## Verification and remaining work

**GO for targeted Lenovo validation** with optimized portable test artifacts and the existing CUDA environment. **NO-GO for hardware acceptance or a measured performance claim** pending the observed results.

Acer ran the following command with Rust 1.95.0, the configured target directory, and the portable CPU baseline. The CPU verification used an unoptimized test profile to keep the host build lightweight. Compile times are listed separately from exact-test execution. Evidence is in `/tmp/rustingstrata-issue6-acer-l1-final/` on Acer.

```bash
CARGO_TARGET_DIR=/opt/rust/target/RustingStrata CARGO_PROFILE_TEST_OPT_LEVEL=0 \
  RUSTFLAGS="-C target-cpu=x86-64-v3" tools/pascal-test.sh L1
```

| Check | Result |
| --- | --- |
| Acer Cargo check with `--locked --tests -j 2` | PASS. The portable compile check took 62 s, including dependency checks. The cached final check took 0.16 s. |
| Acer host exact tests | 21/21 PASS, 0.91 s combined process wall time. Initial unoptimized test build took 2 min 41 s. Incremental CLI and library rebuilds took about 11 and 12.22 s respectively. |
| Test discovery | Verified every listed exact name against the compiled Rust harness and verified the ignored GPU classifications. L1 21, L2 14 plus separate module probe, L3 32 including six non-applicable selections, L4 1, L5 45. |
| Shell syntax, selection and exit handling | PASS with shell syntax checks and simulated executables. Tested exit 0, zero/ignored test exit 3, Rust failure 101, timeout 124, SIGTERM 143, sanitizer findings 99, missing summary 3, missing model/tool exit 2 and NOT APPLICABLE exit 4. An actual Acer L2 preflight also reported NOT RUN with exit 2 because NVIDIA tooling is absent. |
| Lenovo L2, L3, L4 | NOT RUN. Run the exact selections above and retain hardware logs. |
| L5 / full RS05 repeat | NOT RUN. Frozen RS05 evidence is archived. |

The RS05-U3 baseline is 2369.64 s for the complete Bonsai 2B Racecheck and approximately 8.6 GiB observed host RSS. The earlier plain Bonsai fixture took 84.14 s. The old run changed CPU Turbo during execution and did not record peak RSS or peak VRAM. Compare the sum of relevant warm L3 suite times and the separately measured L4 time against the prior workflow after Lenovo runs. Report per-suite maximum host RSS and sampled GPU memory with the measurement method. L3 samples kernel contracts while the old baseline instruments the full model, so report validation turnaround and coverage alongside the time delta. No hardware speedup or memory improvement has been measured on Acer. [RS05-FINAL §7](RS05-FINAL.md#7-полный-racecheck-и-базовый-замер-для-issue-6)

Outstanding hardware checks are module/cache validation, the L2 matrix including 16/4 prefill, all applicable L3 groups with zero unresolved findings, Bonsai logits comparison, and timing/RSS/VRAM measurements. RS06 model context and runtime acceptance and RS07 transfer/lifetime/production equivalence remain their own gates. Keep Issue #6 open until the targeted run and comparison are recorded.

## Minimal portable package measurements

Acer measured the prior RS06 build record plus the actual history bundle `/tmp/rs06-transfer.1T7QUWBO/rs06-source.bundle`. The original `lib-tests` was 309,790,064 B, `cli-tests` was 347,342,032 B, and the Git bundle was 40,768,952 B. Build metadata and logs totaled 140,675 B. The runner was inside the Git history, so the original transfer had zero separate script bytes. ELF debug sections occupied 271,396,453 B in the library and 340,568,053 B in the CLI. Omitting the CLI gives the largest uncompressed saving.

| Metric | Original | Optimized | Improvement |
| --- | ---: | ---: | ---: |
| Total package payload, uncompressed files | 698,041,723 B | 309,814,301 B | 388,227,422 B smaller (55.6%) |
| File payload offered for transfer | 698,041,723 B | 74,076,176 B Zstandard archive | 623,965,547 B smaller (89.4%) |
| Transmitted SSH bytes and transfer time | NOT RUN | NOT RUN | NOT RUN |
| Preparation, reusing prebuilt tests | 2.37 s | 1.56 s directory / 3.88 s Zstandard | 0.81 s faster directory preparation / 1.51 s slower with compression |
| Local unpack step | 2.27 s Git clone | 0.61 s Zstandard extraction | 1.66 s faster (73.1%) |

Preparation timing is a local reproduction from the same binaries. The legacy comparison copied the build record, recreated the Git bundle and verified the binary hashes. Git can produce a slightly different pack size when recreated. Unpack compares the original checkout step with archive extraction. These times exclude transfer, test execution, and the 655.39 s original compilation. Gzip produced 79,159,775 B, with 9.83 s preparation and 2.98 s extraction in the host trial. Times are individual observed runs on Acer and depend on filesystem and cache conditions.

An Acer-only `objcopy --strip-debug` experiment yielded a 38,060,616 B library with a separate 275,155,448 B debug file. One exact CPU test passed on the stripped copy. This does not establish Compute Sanitizer source attribution or diagnostic parity. The packaging workflow ships the original executable byte-for-byte and retains all debug information. The original artifacts remain on Acer. Paths embedded in debug information still refer to the Acer build tree. A tool that needs to open a source file may require path mapping or a targeted export from the recorded revision.

Host verification passed for both archive formats, manifest verification after extraction, exact L2/L3/L4 discovery, explicit CLI inclusion, simulated SCP argument handling and rejection of a wrong build revision, a modified binary, an unselected group and a substituted executable. A standalone preflight outside Git reported the recorded RS06 revision and NOT RUN on Acer without NVIDIA tooling. A simulated missing shared library also reported NOT RUN. Cargo and Git stubs were never invoked during standalone execution. Existing runner tests covered zero tests, ignore, exit propagation, signal, timeout and sanitizer verdicts. Evidence from these host trials is under `/tmp/rs06-minimal-check.rOOnDjxK/` on Acer.

**GO for subsequent Lenovo deployment.** The active RS06 validation keeps its original package. After it finishes, verify the new manifest and binary SHA against the original, compare the selected test names, and run the priority 16/4 case, the four attention sanitizers and L4 Bonsai 2B with the same NVRTC, driver, fixture and warm cubin. Compare numerical diagnostics and sanitizer summaries, including source attribution where present, against the original run. Compare Bonsai logits byte-for-byte with the archived control and keep both raw logs. Real transfer timing, Lenovo execution and sanitizer equivalence are pending. Keep Issue #6 open until hardware verification is complete.
