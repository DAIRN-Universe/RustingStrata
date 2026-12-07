# RS03-A — Инициализация CUDA и загрузка модуля Pascal

Аппаратная приёмка на Lenovo пройдена на коммите `7898ff00d94f6dffe7ebe9b6f07aec0aefead725` в ветке `experimental/cuda-pascal` (RustingStrata 1.6.1). Журнал сохранён на Acer в `~/rs01-logs/rs03-a.log`.

- На GTX 1050 (SM 6.1, 2 ГиБ, драйвер 580.196.07) создан CUDA-контекст. Драйвер сообщил по 49 152 байта shared memory для baseline и opt-in.
- NVRTC 12.9.86 скомпилировал полный cubin размером 14 122 224 байта. При первой и повторной загрузке разрешены все 470 функций. Повторная загрузка прочитала тот же cubin из штатного кеша.
- `cuda::tests::rs03_a_loads_pascal_module` прошёл за 240,22 с (`1 passed; 0 failed; 0 ignored`). Обычный CUDA-бэкенд отклонил SM 6.1. Проверка выполнения ядра относится к [RS03-B](RS03-B.md).

`cuda::probe_pascal_module` с `STRATA_EXPERIMENTAL_PASCAL=1` открывает контекст CUDA на устройстве SM 6.1, загружает полный cubin профиля RS02 (FP16 K/V, FP32 FMA, DP4A decode) и разрешает все 470 функций. Для каждой функции проверяются бинарная архитектура и сумма статической памяти с сообщённым драйвером максимумом динамической. При равных baseline и opt-in в 49 152 байта сохраняются настройки драйвера. Для `attn_prefill_256` журнал показывает фактически доступный динамический бюджет и запрос в 72 704 байта.

Для пробы требуется NVRTC 12.x, в том числе при попадании в кеш. SM 6.0 отклоняется. Обычный CUDA-бэкенд для моделей по-прежнему требует SM 7.0 или новее. Аппаратный тест обращается напрямую к CUDA и дважды загружает модуль через штатный кеш cubin. Между загрузками освобождаются ссылки на функции, модуль и контекст. Вычислительные ядра и модели в тесте не запускаются.

## Перенос на Lenovo

Для повторного прогона используйте checkout проверенного коммита в `~/src/RustingStrata`. Если изменения находятся в рабочем дереве Acer, перенесите их вручную из корня репозитория, подставив SSH-адрес Lenovo вместо `user@lenovo`.

```bash
rsync -rtR src/cuda/mod.rs docs/pascal/RS02.md docs/pascal/RS03-A.md user@lenovo:src/RustingStrata/
```

## Сборка и аппаратный тест

Выполните на Lenovo в Bash. Блок использует имеющиеся зависимости и NVRTC из RS02. Каждый прогон создаёт отдельный каталог кеша под `~/rs03-a-logs`.

```bash
(
  set -euo pipefail
  cd "$HOME/src/RustingStrata"
  log_dir="$HOME/rs03-a-logs"
  mkdir -p "$log_dir"
  bash -euo pipefail -s -- "$log_dir" <<'RUN' 2>&1 | tee "$log_dir/rs03-a.log"
    log_dir=$1
    nvrtc_lib="$HOME/.local/opt/nvrtc-12.9.86/lib"
    export STRATA_NVRTC="$nvrtc_lib/libnvrtc.so.12.9.86"
    export LD_LIBRARY_PATH="$nvrtc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export STRATA_EXPERIMENTAL_PASCAL=1
    export CUDA_MODULE_LOADING=EAGER CUDA_CACHE_DISABLE=1
    XDG_CACHE_HOME=$(mktemp -d "$log_dir/cache.XXXXXXXX")
    export XDG_CACHE_HOME
    unset STRATA_NVRTC_OPTS STRATA_LLAMA_NUMERICS STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW
    unset STRATA_KV STRATA_KV_K STRATA_KV_V STRATA_KV_Q8
    test -r "$STRATA_NVRTC"
    git rev-parse HEAD
    sha256sum src/cuda/{mod.rs,kernels.cu,nvrtc.rs} "$STRATA_NVRTC"
    rustc --version
    cargo --version
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
    cargo test --offline --locked --lib --no-run
    cargo test --offline --locked --lib cuda::tests::rs03_a_loads_pascal_module -- --exact --ignored --nocapture
RUN

  log="$log_dir/rs03-a.log"
  grep -Fxq 'running 1 test' "$log"
  grep -Fq '1 passed; 0 failed; 0 ignored' "$log"
  grep -Fq 'sm_61 cubin compiled:' "$log"
  grep -Fq 'sm_61 cubin cache hit:' "$log"
  test "$(grep -Fc 'RS03-A: full module loaded, 470 CUDA functions resolved' "$log")" -eq 2
  grep -Fq 'RS03-A: ordinary CUDA backend rejected sm_61' "$log"
)
```

Для приёмки нужны успешный статус блока и две загрузки с сообщениями о контексте SM 6.1, лимите 49 152 байта и разрешении 470 функций. Первая загрузка компилирует cubin, вторая читает тот же файл из кеша. Ошибки драйвера, NVRTC, загрузки модуля или разрешения функций завершают тест ошибкой. При отсутствии SM 6.1 тест также завершается ошибкой.

С Acer вручную получите журнал, включая диагностику при неуспешном прогоне.

```bash
mkdir -p "$HOME/rs01-logs"
scp user@lenovo:rs03-a-logs/rs03-a.log "$HOME/rs01-logs/rs03-a.log"
```
