#!/usr/bin/env bash
# Pascal validation levels (see docs/pascal/RS-TEST.md). Usage: tools/pascal-test.sh fast|targeted|hardware|acceptance
# Each step is one exact test (exactly one test must run) and its wall time is appended to $RS_TEST_LOG.
# Hardware/acceptance levels need the Lenovo environment (RS05_B_GGUF, STRATA_NVRTC, STRATA_EXPERIMENTAL_PASCAL=1).
set -euo pipefail
level=${1:?fast|targeted|hardware|acceptance}
log=${RS_TEST_LOG:-rs-test-times.log}
T="--locked"

run() { # run <label> <command...>
  local label=$1; shift
  local s=$SECONDS
  "$@"
  printf '%s\t%ss\n' "$label" "$((SECONDS - s))" | tee -a "$log"
}
lib()  { run "lib:$1" cargo test $T --lib "$1" -- --exact --include-ignored; }
bin()  { run "bin:$1" cargo test $T --bin rustingstrata "$1" -- --exact; }
san()  { # san <tool> <test>: Compute Sanitizer around the same cached test binary
  local tool=$1 name=$2 exe
  exe=$(cargo test $T --lib --no-run --message-format=json 2>/dev/null | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | tail -1)
  run "san-$tool:$name" compute-sanitizer --tool "$tool" --error-exitcode 99 "$exe" "$name" --exact --include-ignored
}
need_hw() {
  : "${RS05_B_GGUF:?}" "${STRATA_NVRTC:?}"
  export STRATA_EXPERIMENTAL_PASCAL=1
}

fast() {  # no GPU; seconds after the first build
  run check cargo check $T --all-targets
  lib cuda::tests::rs02_kernel_policy
  lib cuda::tests::min_arch_error_rejects_pascal_and_older
  lib cuda::pascal_prefill::launch::rs04_b_checks_pascal_launch_contract
  lib cuda::pascal_prefill::launch::rs05_b_checks_bonsai_prefill_boundary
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
  lib gpu_model::pascal::tests::rs05_b_bonsai_cuda
}

case $level in
  fast) fast ;;
  targeted) fast; targeted_hw ;;                    # edit the list to the touched component
  hardware) fast; targeted_hw; bonsai ;;
  acceptance)
    fast; targeted_hw; bonsai
    lib cuda::tests::rs03_a_loads_pascal_module     # use a fresh cache dir; ~170 s
    for t in memcheck synccheck initcheck; do san "$t" gpu_model::pascal::tests::rs05_b_bonsai_cuda; done
    san racecheck gpu_model::pascal::tests::rs05_b_bonsai_cuda
    for t in memcheck synccheck initcheck racecheck; do san "$t" cuda::pascal_prefill::hardware::rs04_b_checks_pascal_tiled_prefill; done
    echo "Acceptance also needs: cmp of logits against the control build, llama.cpp reference check, negative CLI checks, perf vs control (docs/pascal/RS05-U2.md 6.5-6.9)." ;;
  *) echo "unknown level $level" >&2; exit 2 ;;
esac
