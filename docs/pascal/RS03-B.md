# RS03-B — Выполнение CUDA-ядра на Pascal

Аппаратная приёмка пройдена на Lenovo на коммите `4fcef9d5b755911beb0d28b4bb51af0fcd2a868c` (RustingStrata 1.6.1, `experimental/cuda-pascal`). Журнал на Acer — `~/rs01-logs/rs03-b.log`.

На GTX 1050, SM 6.1, создан CUDA-контекст и из кеша RS03-A загружен cubin размером 14 122 224 байта. Разрешены 470 функций. После запуска `add` совпали все 259 результатов и сохранились все 253 значения за логической границей. `cuda::tests::rs03_b_executes_pascal_add` завершился за 0,21 с с результатом `1 passed; 0 failed; 0 ignored`.

Тест `cuda::tests::rs03_b_executes_pascal_add` использует экспериментальный загрузчик RS03-A и штатный кеш полного cubin. Он выделяет два GPU-буфера, копирует в них детерминированные данные и один раз запускает существующее поэлементное ядро `add`. Сетка из двух блоков по 256 потоков обрабатывает 259 значений, из которых три приходятся на второй блок. Буферы покрывают всю сетку, поэтому после синхронизации и копирования на CPU тест проверяет сумму для 259 значений и сохранность 253 значений за логической границей. Входы и суммы точно представимы в FP32. CUDA-ресурсы освобождаются при выходе из теста.

Тест обращается напрямую к CUDA. Ошибка драйвера, отсутствие SM 6.1, ошибка выделения, копирования, запуска, синхронизации или сравнения завершают тест ошибкой. Обычный запуск моделей на Pascal остаётся запрещённым.

## Перенос на Lenovo

Используйте checkout проверенного коммита в `~/src/RustingStrata`. Если изменения находятся в рабочем дереве Acer, перенесите их вручную из корня репозитория, подставив SSH-адрес Lenovo вместо `user@lenovo`.

```bash
rsync -rtR src/cuda/mod.rs docs/pascal/RS03-A.md docs/pascal/RS03-B.md user@lenovo:src/RustingStrata/
```

## Сборка и запуск

Выполните на Lenovo в Bash. По умолчанию выбран каталог кеша из успешного прогона RS03-A. Если каталог перемещён, задайте `RS03_B_CACHE_HOME` с путём к каталогу, содержащему подкаталог `rusting_strata`. При промахе штатный кеш скомпилирует cubin заново.

```bash
(
  set -euo pipefail
  cd "$HOME/src/RustingStrata"
  log_dir="$HOME/rs03-b-logs"
  mkdir -p "$log_dir"
  log="$log_dir/rs03-b.log"
  bash -euo pipefail -s <<'RUN' 2>&1 | tee "$log"
    nvrtc_lib="$HOME/.local/opt/nvrtc-12.9.86/lib"
    export STRATA_NVRTC="$nvrtc_lib/libnvrtc.so.12.9.86"
    export LD_LIBRARY_PATH="$nvrtc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export STRATA_EXPERIMENTAL_PASCAL=1
    export CUDA_MODULE_LOADING=EAGER CUDA_CACHE_DISABLE=1
    export XDG_CACHE_HOME="${RS03_B_CACHE_HOME:-$HOME/rs03-a-logs/cache.qXBmKnXQ}"
    unset STRATA_NVRTC_OPTS STRATA_LLAMA_NUMERICS STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW
    test -r "$STRATA_NVRTC"
    git rev-parse HEAD
    sha256sum src/cuda/{mod.rs,kernels.cu,nvrtc.rs} "$STRATA_NVRTC"
    rustc --version
    cargo --version
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
    cargo test --offline --locked --lib --no-run
    cargo test --offline --locked --lib cuda::tests::rs03_b_executes_pascal_add -- --exact --ignored --nocapture
RUN

  grep -Fxq 'running 1 test' "$log"
  grep -Fq '1 passed; 0 failed; 0 ignored' "$log"
  grep -Fq 'sm_61, 49152 B baseline / 49152 B opt-in' "$log"
  grep -Fq 'RS03-B: allocated and uploaded two CUDA buffers of 512 f32 values' "$log"
  grep -Fq 'RS03-B: CUDA add synchronized and read back; 259 results match CPU, 253 padding values intact' "$log"
)
```

Для приёмки нужен успешный статус блока и журнал с контекстом SM 6.1, выделением и загрузкой буферов, завершением ядра и совпадением результата. Из Acer вручную скопируйте журнал, включая диагностику при ошибке.

```bash
mkdir -p "$HOME/rs01-logs"
scp user@lenovo:rs03-b-logs/rs03-b.log "$HOME/rs01-logs/rs03-b.log"
```
