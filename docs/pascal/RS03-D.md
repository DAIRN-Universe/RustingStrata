# RS03-D — FP32 FMA GEMM на Pascal

База — RustingStrata 1.6.1, ветка `experimental/cuda-pascal`, коммит `4fcef9d5b755911beb0d28b4bb51af0fcd2a868c`. На Lenovo подтверждены загрузка модуля и кеш RS03-A, а также выполнение `add` по журналу [RS03-B](RS03-B.md). Аппаратная приёмка RS03-C и RS03-D предстоит.

Тест `cuda::tests::rs03_d_executes_pascal_fma_gemm` загружает тот же cubin SM 6.1 из кеша RS03-A. Он использует штатный выбор сетки dense prefill и напрямую запускает `gemms_*` и `gemm_*` для Q2_0 и PTQ1_0. На SM 6.1 обе точки входа вызывают `gemm_q` с `mma16816`, которая преобразует FP16-операнды в FP32 и выполняет `fmaf`. Политика RS02 отключает Tensor Cores, DP4A prefill и специализацию FP16x2.

| Позиции M | Строки весов N | Столбцы K | Что покрыто |
| ---: | ---: | ---: | --- |
| 32 | 64 | 256 | Полная малая плитка `gemms_*` и полный суперблок |
| 35 | 67 | 320 для Q2_0, 640 для PTQ1_0 | Хвосты по позициям, строкам и суперблоку весов |
| 129 | 3521 | 128 | 112 блоков штатной сетки, переход на `gemm_*`, полные плитки и хвосты по M и N |

Операнды обоих знаков. Тест делит CPU-референс с существующей проверкой `gemv_partial_superblocks_and_q2_0`. Веса деквантуются на CPU, оба операнда округляются до FP16 и перемножаются с накоплением в FP32. Допуск относительной L2-ошибки — `1e-4`. Выход инициализируется NaN. Все элементы каждого результата должны быть записаны и конечны. K остаётся кратным 64 и физическому блоку формата.

## Перенос на Lenovo

Используйте checkout базового коммита в `~/src/RustingStrata`. На Acer из корня репозитория вручную перенесите изменения, подставив адрес Lenovo вместо `user@lenovo`.

```bash
rsync -rtR src/cuda/mod.rs tests/kernels.rs tests/common/quant_reference.rs \
  docs/pascal/RS03-B.md docs/pascal/RS03-C.md docs/pascal/RS03-D.md user@lenovo:src/RustingStrata/
```

## Сборка и запуск на Lenovo

Блок один раз собирает тесты и последовательно выполняет оба аппаратных теста. Ошибка одного этапа не отменяет запуск другого, но общий статус будет ненулевым. При перемещении кеша задайте `RS03_CD_CACHE_HOME` с путём к каталогу, содержащему `rusting_strata/d0ceab50e1b02761.cubin`.

При наличии `cuobjdump` блок читает машинный код того же cubin. Для RS03-C он ищет DP4A, для RS03-D — FP32 `FFMA` и проверяет отсутствие DP4A, Tensor Core и FP16x2-арифметики в проверяемых функциях. Без `cuobjdump` журнал явно сообщает об отсутствии независимой проверки SASS. Оба аппаратных теста всё равно выполняются. [CUDA Binary Utilities](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-binary-utilities/index.html)

```bash
(
  set -euo pipefail
  cd "$HOME/src/RustingStrata"
  log_dir="$HOME/rs03-cd-logs"
  mkdir -p "$log_dir"
  nvrtc_lib="$HOME/.local/opt/nvrtc-12.9.86/lib"
  export STRATA_NVRTC="$nvrtc_lib/libnvrtc.so.12.9.86"
  export LD_LIBRARY_PATH="$nvrtc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export STRATA_EXPERIMENTAL_PASCAL=1 CUDA_MODULE_LOADING=EAGER CUDA_CACHE_DISABLE=1
  export XDG_CACHE_HOME="${RS03_CD_CACHE_HOME:-$HOME/rs03-a-logs/cache.qXBmKnXQ}"
  unset STRATA_NVRTC_OPTS STRATA_LLAMA_NUMERICS STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW
  unset STRATA_GEMV_BLOCK STRATA_GEMV_BLOCK_DENSE STRATA_RPW STRATA_RPW_DENSE
  cubin="$XDG_CACHE_HOME/rusting_strata/d0ceab50e1b02761.cubin"
  test -r "$STRATA_NVRTC"
  test -s "$cubin"

  cargo test --offline --locked --lib --test kernels --no-run 2>&1 | tee "$log_dir/build.log"

  cuobjdump=$(command -v cuobjdump || true)
  tools_dir="$HOME/.local/opt/cuda-12.9.1-tools"
  if [[ -z "$cuobjdump" && -d "$tools_dir" ]]; then
    cuobjdump=$(find "$tools_dir" -name cuobjdump -executable -print -quit)
  fi
  sass="$log_dir/rs03-cd.sass"
  sass_status=0
  if [[ -n "$cuobjdump" ]]; then
    "$cuobjdump" --dump-sass "$cubin" > "$sass" 2> "$log_dir/sass-error.log" || sass_status=$?
  fi

  run_stage() {
    local stage=$1 test_name=$2 expected=$3
    shift 3
    local log="$log_dir/rs03-${stage,,}.log" kernel
    (
      git rev-parse HEAD &&
      sha256sum src/cuda/{mod.rs,kernels.cu,nvrtc.rs} tests/common/quant_reference.rs "$STRATA_NVRTC" "$cubin" &&
      rustc --version && cargo --version &&
      nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv &&
      cargo test --offline --locked --lib "cuda::tests::$test_name" -- --exact --ignored --nocapture
    ) 2>&1 | tee "$log" || return 1

    grep -Fxq 'running 1 test' "$log" &&
    grep -Fq '1 passed; 0 failed; 0 ignored' "$log" &&
    grep -Fq 'RS03-A: full module loaded, 470 CUDA functions resolved' "$log" &&
    grep -Fq "sm_61 cubin cache hit: 14122224 bytes ($cubin)" "$log" &&
    [[ $(grep -Fc "RS03-$stage:" "$log") -eq $expected ]] || return 1

    if [[ -z "$cuobjdump" ]]; then
      echo "RS03-$stage SASS: cuobjdump недоступен" | tee -a "$log"
      return
    fi
    if (( sass_status != 0 )); then
      cat "$log_dir/sass-error.log" | tee -a "$log"
      return 1
    fi
    for kernel in "$@"; do
      awk -v stage="$stage" -v kernel="$kernel" '
        $1 == "Function" && $2 == ":" { active = ($3 == kernel) }
        active && /[[:space:]]IDP(\.4A|4A)/ { dp4a = 1 }
        active && /[[:space:]]FFMA([.[:space:]])/ { ffma = 1 }
        active && /[[:space:]]([HIB]MMA|HFMA2|HMUL2|HADD2|IDP)/ { excluded = 1 }
        END {
          pass = stage == "C" ? dp4a : (ffma && !excluded)
          print "RS03-" stage " SASS: " kernel, pass ? "PASS" : "FAIL"
          exit !pass
        }
      ' "$sass" | tee -a "$log" || return 1
    done
  }

  status=0
  run_stage C rs03_c_executes_pascal_dp4a_gemv 5 \
    gemv_q2_0 gemv_q2_0_p gemv_ptq1_0 gemv_ptq1_0_p || status=1
  run_stage D rs03_d_executes_pascal_fma_gemm 6 \
    gemms_q2_0 gemm_q2_0 gemms_ptq1_0 gemm_ptq1_0 || status=1
  exit "$status"
)
```

С Acer вручную скопируйте журналы.

```bash
mkdir -p "$HOME/rs01-logs"
scp user@lenovo:rs03-cd-logs/rs03-c.log user@lenovo:rs03-cd-logs/rs03-d.log "$HOME/rs01-logs/"
```

## Статическая проверка на Acer

Проверены ABI dense GEMM, расчёт сетки и размеры плиток. Препроцессор с профилем RS02 для SM 6.1 подтвердил путь `gemm_q → mma16816 → fmaf`, раздельные GEMV-точки входа с `__dp4a` и отсутствие вариантов DP4A prefill. Проверены синтаксис Bash и правила разбора SASS на синтетическом листинге. Сборка и выполнение CUDA на Acer не проводились.
