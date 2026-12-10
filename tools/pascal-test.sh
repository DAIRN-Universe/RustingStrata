#!/usr/bin/env bash
# Pascal validation levels (see docs/pascal/RS-TEST.md). Usage: tools/pascal-test.sh fast|targeted|hardware|acceptance|rs06-h
# Each step is one exact test (exactly one test must run) and its wall time is appended to $RS_TEST_LOG.
# Hardware/acceptance levels need the Lenovo environment (RS05_B_GGUF, STRATA_NVRTC, STRATA_EXPERIMENTAL_PASCAL=1).
set -euo pipefail
level=${1:?fast|targeted|hardware|acceptance|rs06-h}
log=${RS_TEST_LOG:-rs-test-times.log}
T="--locked"

run() { # run <label> <command...>
  local label=$1; shift
  local s=$SECONDS
  "$@"
  printf '%s\t%ss\n' "$label" "$((SECONDS - s))" | tee -a "$log"
}
one_test() {
  local output
  output=$(mktemp)
  if ! "$@" 2>&1 | tee "$output"; then
    rm -f "$output"
    return 1
  fi
  if ! grep -Eq '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$output"; then
    printf 'Expected one passing exact test from %s\n' "$*" >&2
    rm -f "$output"
    return 1
  fi
  rm -f "$output"
}
lib() { local name=$1; shift; run "lib:$name" one_test cargo test $T --lib "$name" -- --exact --include-ignored "$@"; }
bin() { run "bin:$1" one_test cargo test $T --bin rustingstrata "$1" -- --exact; }
san() {
  local tool=$1 name=$2 exe=$3
  run "san-$tool:$name" one_test compute-sanitizer --tool "$tool" --error-exitcode 99 "$exe" "$name" --exact --include-ignored
}
lib_test_executable() {
  cargo test $T --lib --no-run --message-format=json | python3 -c '
import json, sys

artifacts = (json.loads(line) for line in sys.stdin)
paths = [a["executable"] for a in artifacts
         if a["reason"] == "compiler-artifact" and a.get("executable")
         and a["profile"]["test"] and "lib" in a["target"]["kind"]]
if len(paths) != 1:
    sys.exit("Expected exactly one library test executable")
print(paths[0])
'
}
need_hw() {
  : "${RS05_B_GGUF:?}" "${STRATA_NVRTC:?}"
  export STRATA_EXPERIMENTAL_PASCAL=1
}

fast() {  # no GPU; seconds after the first build
  run check cargo check $T --all-targets
  lib cuda::tests::rs02_kernel_policy
  lib cuda::tests::min_arch_error_rejects_pascal_and_older
  lib config::hadamard_ssm_out_regroups_the_value_heads
  lib cuda::pascal_prefill::launch::rs04_b_checks_pascal_launch_contract
  lib cuda::pascal_prefill::launch::rs05_b_checks_bonsai_prefill_boundary
  lib cuda::tests::rs06_h_checks_pascal_attention_policy_and_decode_resources
  lib cuda::pascal_prefill::launch::rs06_h_checks_model_prefill_dispatch_and_extents
  lib gpu_model::pascal::tests::rs06_a_allows_compatible_profile_with_other_name_and_size
  lib gpu_model::pascal::tests::rs06_a_rejects_incompatible_arch_geometry_and_tensors
  lib gpu_model::pascal::tests::rs06_h_checks_model_capabilities_before_cuda
  lib gpu_model::pascal::tests::rs06_h_allows_compatible_dense_geometry_with_different_model_dimensions
  lib gpu_model::pascal::tests::rs06_h_checks_linear_kv_context_boundaries
  bin flag_tests::rs05_u2_pascal_gate_rejects_dynamic_chunk
  bin flag_tests::rs05_u2_pascal_gate_rejects_video
}
targeted_hw() { # GPU, small kernels: run the ones touching the changed area (see docs/pascal/RS-TEST.md)
  need_hw
  lib cuda::tests::rs03_b_executes_pascal_add
  lib cuda::tests::rs03_c_executes_pascal_dp4a_gemv
  lib cuda::tests::rs03_d_executes_pascal_fma_gemm
  lib cuda::pascal_attention_test::rs03_e_checks_fp16_kv_and_decode
  lib cuda::pascal_prefill::hardware::rs04_b_checks_pascal_tiled_prefill
  lib cuda::pascal_prefill::hardware::rs05_b_bonsai_attention_dispatch
}
bonsai() {  # the Bonsai 2B Q2_0 regression baseline: model load + numerics, once
  need_hw
  : "${RS05_B_LOGITS:?}"
  lib gpu_model::pascal::tests::rs05_b_bonsai_cuda
}

geometry_hw() {
  : "${STRATA_NVRTC:?}"
  export STRATA_EXPERIMENTAL_PASCAL=1
  lib cuda::pascal_attention_test::rs06_h_checks_decode_geometry_matrix --nocapture
  lib cuda::pascal_prefill::hardware::rs06_h_checks_prefill_then_decode --nocapture
  lib cuda::pascal_prefill::hardware::rs06_h_checks_bonsai_dispatch_extended_context --nocapture
}

case $level in
  fast) fast ;;
  targeted) fast; targeted_hw ;;                    # edit the list to the touched component
  hardware) fast; targeted_hw; bonsai ;;
  rs06-h) geometry_hw ;;
  acceptance)
    need_hw
    : "${XDG_CACHE_HOME:?use a fresh cache directory}" "${RS05_B_LOGITS:?}"
    fast
    lib cuda::tests::rs03_a_loads_pascal_module
    targeted_hw
    geometry_hw
    bonsai
    test_exe=$(lib_test_executable)
    for tool in memcheck synccheck initcheck racecheck; do
      RS05_B_LOGITS="$RS05_B_LOGITS.$tool.f32" san "$tool" gpu_model::pascal::tests::rs05_b_bonsai_cuda "$test_exe"
    done
    for tool in memcheck synccheck initcheck racecheck; do
      san "$tool" cuda::pascal_prefill::hardware::rs04_b_checks_pascal_tiled_prefill "$test_exe"
    done
    echo "Acceptance also needs: cmp of logits against the control build, llama.cpp reference check, negative CLI checks, perf vs control (docs/pascal/RS05-U2.md 6.5-6.9)." ;;
  *) echo "unknown level $level" >&2; exit 2 ;;
esac
