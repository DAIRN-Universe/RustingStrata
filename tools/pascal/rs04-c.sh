#!/usr/bin/env bash
# Run on the Lenovo SM 6.1 test stand. See docs/pascal/RS04-U.md.
set -euo pipefail
export LC_ALL=C

die() { printf '%s\n' "$*" >&2; exit 1; }
usage() {
    cat <<'USAGE'
Usage: bash tools/pascal/rs04-c.sh STAGE [EXPECTED_SHA]
Stages: all, build, rs02, module, prefill, regressions, diagnostics,
        memcheck, initcheck, racecheck, synccheck
Run build before rs02 or module, and module before prefill, regressions or diagnostics.
Settings: RS04_RUN_DIR, RS04_NVRTC, RS03_BASELINE_CUBIN, RS04_SANITIZER
For the uncommitted RS04-B2 correction only: RS04_LOCAL_MANIFEST (see report)
USAGE
}

stage=${1:-all}
case "$stage" in
    -h|--help|help) usage; exit 0 ;;
    all|build|rs02|module|prefill|regressions|diagnostics|memcheck|initcheck|racecheck|synccheck) ;;
    *) usage >&2; exit 2 ;;
esac
(( $# <= 2 )) || die 'Expected at most a stage and a full commit SHA.'
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
sha=$(git rev-parse HEAD)
[[ ${2:-$sha} == "$sha" ]] || die "HEAD is $sha; expected $2."
if [[ -n ${RS04_LOCAL_MANIFEST:-} ]]; then
    local_files=(src/cuda/pascal_prefill/hardware.rs tools/pascal/rs04-c.sh)
    cmp -s <(git diff --name-only HEAD --) <(printf '%s\n' "${local_files[@]}") \
        || die 'Expected only the two tracked RS04-B2 correction files to differ from HEAD.'
    cmp -s "$RS04_LOCAL_MANIFEST" <(sha256sum -- "${local_files[@]}") \
        || die 'RS04-B2 local file hashes differ from the transfer manifest.'
else
    git diff --quiet HEAD -- || die 'Tracked files differ from HEAD.'
fi
[[ -z $(git ls-files --others --exclude-standard -- src tests tools/pascal .cargo) ]] \
    || die 'Untracked files in source, test, script or Cargo configuration directories.'

run_suffix=${RS04_LOCAL_MANIFEST:+-local}
run_dir=${RS04_RUN_DIR:-"$HOME/rs04-c-logs/$sha$run_suffix"}
mkdir -p -- "$run_dir"
run_dir=$(realpath -- "$run_dir")
exec 9>"$run_dir/run.lock"
flock -n 9 || die "Another RS04-C invocation is using $run_dir."
logs=$(mktemp -d "$run_dir/$stage.XXXXXX")
printf 'RS04-C logs: %s\n' "$logs"
exec > >(tee "$logs/stage.log") 2>&1

export STRATA_NVRTC=${RS04_NVRTC:-"$HOME/.local/opt/nvrtc-12.9.86/lib/libnvrtc.so.12.9.86"}
STRATA_NVRTC=$(realpath -e -- "$STRATA_NVRTC")
[[ -r $STRATA_NVRTC && ${STRATA_NVRTC##*/} == libnvrtc.so.12.9.86 ]] \
    || die 'Set RS04_NVRTC to the NVRTC 12.9.86 library.'
export LD_LIBRARY_PATH="${STRATA_NVRTC%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export STRATA_EXPERIMENTAL_PASCAL=1 CUDA_MODULE_LOADING=EAGER CUDA_CACHE_DISABLE=1
unset STRATA_NVRTC_OPTS STRATA_LLAMA_NUMERICS STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW

prefill_test=cuda::pascal_prefill::hardware::rs04_b_checks_pascal_tiled_prefill
source_hashes() {
    git ls-files -z -- Cargo.toml Cargo.lock .cargo src tests tools/pascal/rs04-c.sh \
        | xargs -0 sha256sum --
}
nvrtc_hash() { sha256sum -- "$STRATA_NVRTC"; }

preserve_baseline() {
    local old_cubin=${RS03_BASELINE_CUBIN:-"$HOME/rs03-a-logs/cache.qXBmKnXQ/rusting_strata/d0ceab50e1b02761.cubin"}
    local old_sha=40e1f1d38c477f73651d2674812f4137a5e1570516c4797142003cdaec9b0235
    local saved="$run_dir/baseline/d0ceab50e1b02761.cubin"
    if [[ -f $saved ]]; then
        printf '%s  %s\n' "$old_sha" "$saved" | sha256sum -c -
    elif [[ -r $old_cubin ]]; then
        printf '%s  %s\n' "$old_sha" "$old_cubin" | sha256sum -c -
        mkdir -p -- "$run_dir/baseline"
        cp -p -- "$old_cubin" "$saved"
        printf '%s  %s\n' "$old_sha" "$saved" | sha256sum -c -
    else
        printf 'UNAVAILABLE RS03 baseline: %s\n' "$old_cubin" | tee "$logs/baseline.status"
        return
    fi
    sha256sum -- "$saved" | tee "$logs/baseline.sha256"
}

build() {
    if [[ -f $run_dir/build.sha ]]; then
        require_build
        printf 'Reusing verified test binary: %s\n' "$test_bin"
        return
    fi
    preserve_baseline
    source_hashes > "$run_dir/sources.sha256"
    nvrtc_hash > "$run_dir/nvrtc.sha256"
    cargo test --offline --locked --lib --no-run --message-format=json \
        > "$logs/cargo.jsonl" 2> >(tee "$logs/cargo.stderr" >&2)
    test_bin=$(python3 - "$logs/cargo.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1]) as log:
    records = [json.loads(line) for line in log]
binaries = {r["executable"] for r in records
            if r.get("reason") == "compiler-artifact" and r.get("executable")
            and r.get("profile", {}).get("test")
            and r.get("target", {}).get("name") == "rusting_strata"
            and "lib" in r["target"]["kind"]}
if len(binaries) != 1:
    sys.exit(f"Expected one RustingStrata lib test binary, found {len(binaries)}")
print(binaries.pop())
PY
)
    [[ -x $test_bin ]] || die "Test binary unavailable: $test_bin"
    printf '%s\n' "$test_bin" > "$run_dir/test-bin"
    sha256sum -- "$test_bin" > "$run_dir/test-bin.sha256"
    "$test_bin" --exact --nocapture cuda::tests::rs02_kernel_policy |& tee "$logs/rs02-policy.log"
    check_one "$logs/rs02-policy.log"
    "$test_bin" --exact --nocapture cuda::tests::rs02_hd256_exceeds_pascal_block_limit |& tee "$logs/rs02-block-limit.log"
    check_one "$logs/rs02-block-limit.log"
    "$test_bin" --nocapture rs04_b_checks_pascal |& tee "$logs/cpu.log"
    grep -Eq '2 passed; 0 failed; 1 ignored' "$logs/cpu.log"
    {
        printf 'commit=%s\ntest=%s\n' "$sha" "$test_bin"
        rustc --version
        cargo --version
        sha256sum -- "$test_bin" "$STRATA_NVRTC"
    } | tee "$logs/build-info.log"
    printf '%s\n' "$sha" > "$run_dir/build.sha"
}

require_build() {
    [[ -f $run_dir/build.sha && $(<"$run_dir/build.sha") == "$sha" ]] \
        || die "Run build for $sha in $run_dir first."
    sha256sum -c --quiet "$run_dir/sources.sha256"
    cmp -s "$run_dir/nvrtc.sha256" <(nvrtc_hash) || die 'NVRTC path or identity differs from build.'
    sha256sum -c --quiet "$run_dir/test-bin.sha256"
    test_bin=$(<"$run_dir/test-bin")
    [[ -x $test_bin ]] || die "Test binary unavailable: $test_bin"
}

check_one() {
    one_test_passed "$1" || die "Expected one passing test without SKIP: $1"
}

one_test_passed() {
    grep -qx 'running 1 test' "$1" &&
        grep -q '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$1" &&
        ! grep -Eiq '(^|[^[:alnum:]_])skip(ped|ping)?([^[:alnum:]_]|$)' "$1"
}

test_ignored() {
    local name=$1 logfile=$2
    "$test_bin" --exact --ignored --nocapture "$name" |& tee "$logfile"
    check_one "$logfile"
}

rs02() {
    require_build
    test_ignored cuda::tests::nvrtc_compiles_device_source_for_sm61 "$logs/rs02-nvrtc.log"
    grep -Eq '^RS02: full sm_61 cubin, [1-9][0-9]* bytes$' "$logs/rs02-nvrtc.log"
}

device_info() {
    local info
    info=$(nvidia-smi -i 0 --query-gpu=name,compute_cap,driver_version,memory.total,uuid --format=csv,noheader)
    printf '%s\n' "$info" | tee "$logs/gpu.csv"
    [[ $info == *GTX\ 1050*,\ 6.1,* ]] || die 'CUDA device 0 must be the Lenovo GTX 1050 SM 6.1.'
    export CUDA_VISIBLE_DEVICES="${info##*, }"
    printf '%s\n' "$info" > "$logs/device-id"
}

module() {
    require_build
    if [[ -f $run_dir/cache-path ]]; then
        require_module
        printf 'Reusing verified SM 6.1 cubin cache: %s\n' "$XDG_CACHE_HOME"
        return
    fi
    device_info
    XDG_CACHE_HOME=$(mktemp -d "$run_dir/cache.XXXXXX")
    export XDG_CACHE_HOME
    printf 'New RS04 cache: %s\n' "$XDG_CACHE_HOME"
    test_ignored cuda::tests::rs03_a_loads_pascal_module "$logs/module.log"
    grep -q 'sm_61 cubin compiled:' "$logs/module.log"
    grep -q 'sm_61 cubin cache hit:' "$logs/module.log"
    grep -Eq 'Pascal: full module loaded, [1-9][0-9]* CUDA functions resolved;' "$logs/module.log"
    grep -q 'ordinary CUDA backend rejected sm_61' "$logs/module.log"
    local entry hd bytes
    for entry in 64:16512 128:28800 256:34944; do
        IFS=: read -r hd bytes <<< "$entry"
        grep -Fq "attn_prefill_pascal_${hd}: 0 B static + $bytes B dynamic" "$logs/module.log"
    done
    local cubins=()
    mapfile -d '' -t cubins < <(find "$XDG_CACHE_HOME/rusting_strata" -maxdepth 1 -type f -name '*.cubin' -print0)
    (( ${#cubins[@]} == 1 )) || die 'Expected exactly one compiled cubin.'
    sha256sum -- "${cubins[0]}" | tee "$run_dir/rs04-cubin.sha256"
    cp -- "$logs/device-id" "$run_dir/module-device-id"
    printf '%s\n' "$XDG_CACHE_HOME" > "$run_dir/cache-path"
}

require_module() {
    require_build
    [[ -f $run_dir/cache-path ]] || die 'Run module first.'
    device_info
    cmp -s "$run_dir/module-device-id" "$logs/device-id" || die 'GPU identity or driver differs from module stage.'
    export XDG_CACHE_HOME
    XDG_CACHE_HOME=$(<"$run_dir/cache-path")
    sha256sum -c --quiet "$run_dir/rs04-cubin.sha256"
}

prefill() {
    require_module
    test_ignored "$prefill_test" "$logs/prefill.log"
    prefill_coverage "$logs/prefill.log" || die 'Expected 168 tiled cases, 12 chunk comparisons and 2 decode comparisons.'
}

prefill_coverage() {
    [[ $(grep -c '^RS04-B: HD=.*worst head relative L2' "$1") == 168 &&
       $(grep -c '^RS04-B2: HD=.* full vs chunked prefill:' "$1") == 12 &&
       $(grep -c '^RS04-B: HD=256 .* decode relative L2' "$1") == 2 ]]
}

regressions() {
    require_module
    test_ignored cuda::tests::rs03_b_executes_pascal_add "$logs/rs03-b.log"
    test_ignored cuda::tests::rs03_c_executes_pascal_dp4a_gemv "$logs/rs03-c.log"
    test_ignored cuda::tests::rs03_d_executes_pascal_fma_gemm "$logs/rs03-d.log"
    test_ignored cuda::pascal_attention_test::rs03_e_checks_fp16_kv_and_decode "$logs/rs03-e.log"
}

diagnostics() {
    require_module
    local sanitizer=${RS04_SANITIZER:-compute-sanitizer} mode status
    if ! command -v "$sanitizer" >/dev/null; then
        printf 'UNAVAILABLE Compute Sanitizer: %s\n' "$sanitizer" | tee "$logs/diagnostics.status"
        return
    fi
    "$sanitizer" --version |& tee "$logs/sanitizer-version.log"
    local failed=0
    for mode in "$@"; do
        local extra=()
        [[ $mode != racecheck ]] || extra=(--racecheck-report analysis)
        status=0
        "$sanitizer" --tool "$mode" --error-exitcode 99 "${extra[@]}" \
            "$test_bin" --exact --ignored --nocapture "$prefill_test" \
            |& tee "$logs/$mode.log" || status=$?
        if (( status == 0 )) \
            && one_test_passed "$logs/$mode.log" \
            && prefill_coverage "$logs/$mode.log" \
            && grep -Eq 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$logs/$mode.log"; then
            printf 'PASS %s\n' "$mode" | tee -a "$logs/diagnostics.status"
        else
            printf 'FAIL %s (exit=%s; see tool log)\n' "$mode" "$status" | tee -a "$logs/diagnostics.status"
            failed=1
        fi
    done
    return "$failed"
}

case "$stage" in
    all) build; rs02; module; prefill; regressions; diagnostics memcheck initcheck racecheck synccheck ;;
    diagnostics) diagnostics memcheck initcheck racecheck synccheck ;;
    memcheck|initcheck|racecheck|synccheck) diagnostics "$stage" ;;
    *) "$stage" ;;
esac
