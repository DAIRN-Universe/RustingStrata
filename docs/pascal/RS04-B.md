# RS04-B — реализация FP32 tiled prefill для SM 6.1

**Статус — реализация и статические проверки на Acer завершены.** База `experimental/cuda-pascal` — `c099159fae468c5da3df43026e580daca6e60a23`. CUDA/NVRTC, Cargo и GPU-тесты на Acer не запускались. Команды ниже предназначены для ручного запуска на Lenovo. Аппаратная приёмка RS04-C ещё не проводилась. [Проект RS04-A](RS04-A.md) · [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2)

## Реализация

| HD | Плитка Q × K/V | Потоков | Расчётная static shared, Б | Расчётная dynamic shared, Б | Всего, Б |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 32 × 32 | 256 | 0 | 16 512 | 16 512 |
| 128 | 32 × 32 | 256 | 0 | 28 800 | 28 800 |
| 256 | 16 × 32 | 256 | 0 | 34 944 | 34 944 |

Один шаблон обслуживает одну Q-голову на блок. Используются FP32 Q, QK FMA, online softmax и PV FMA. K и V занимают по очереди один shared-буфер с битами FP16, score остаётся в регистрах, а веса после exp записываются в shared как FP32. Один проход по K/V завершает нормировку и пишет результат без split scratch. Полные warps выполняют shuffle, а весь блок участвует в барьерах. Causal и границы записанного префикса проверяются до глобальных загрузок хвоста и при выборе вклада для каждого запроса. GQA делит KV-голову через `h/(nh/nkv)`, gate использует существующую вторую половину Q-проекции. [CUDA-ядро](../../src/cuda/pascal_prefill.cu)

Таблица Rust задаёт специализации для генератора CUDA, реестра и параметров запуска. Только профиль SM 6.1 дополняет CUDA-исходник новыми ядрами. Загрузчик под `STRATA_EXPERIMENTAL_PASCAL=1` требует 473 функции, проверяет SM 6.1 и лимиты функций и печатает фактические static/shared, число регистров, локальную память и максимальный размер блока. Приращение реестра составляет три функции. Исходный CUDA-файл и политика для SM70+/HIP сохранены. [Таблица и лаунчер](../../src/cuda/pascal_prefill.rs) · [Политика CUDA](../../src/cuda/mod.rs#L492)

Приватный лаунчер сейчас доступен только тестовому стенду. Он использует существующие layout Q/out/gate/KV и `step=[start,seq]`, проверяет размеры фактических аллокаций и передаёт ядру верхнюю границу `start+T`. Вызывающий код обязан синхронизировать запись KV и `step` на том же stream. Обычный CUDA backend по-прежнему закрыт для SM 6.1 до RS05. Экспериментальный лаунчер отклоняет CUDA Graph capture, QSA, sinks, окна и квантованные K/V. Отдельные bias/softcap и непрямые KV в его ABI отсутствуют. Для сравнения используется существующий single-query HD=256 decode+merge. Batched decode fallback в RS04-B не добавлен. [Тестовый стенд](../../src/cuda/pascal_prefill/hardware.rs)

## Статические проверки на Acer

- Системный препроцессор для профиля SM 6.1 раскрыл 473 уникальные CUDA-точки входа. Исходные 470 сохранены. Добавились только `attn_prefill_pascal_{64,128,256}`. В раскрытом исходнике есть FP32 FMA и DP4A, отсутствуют `mma.sync`, `ldmatrix`, `cp.async`, `fma.rn.f16x2` и `__nanosleep`. Вставка Pascal-исходника под CUDA SM 7.0, HIP или с любым квантованным KV отклоняется препроцессором.
- По исходникам сверены размеры и порядок областей shared, покрытие всех строк и компонент плитки, индексация ненулевого старта и хвостов на границах 16/32/64. Проверены Bash-синтаксис команд ниже и `git diff --check`. Числа в таблице являются расчётом. Значения в журналах загрузчика станут результатами измерения только после запуска на Lenovo.
- Тесты Rust подготовлены для проверки выбора архитектуры и ресурсов, переполнений, коротких аллокаций и отказа для неподдержанных режимов. Ignored GPU-тест создаёт exact-size кеши, заполняет текущий чанк через `kv_store`, сверяет биты и сравнивает tiled prefill с CPU f64 на 144 сочетаниях HD, GQA, старта, длины и gate. Включены выбросы, изменение будущих V, контрольный хвост выхода и неизменность `step`. Для HD 256 есть сравнение с геометриями RS03-E MHA и GQA 8.

## Ручной перенос на Lenovo

Из корня checkout на Acer выполните команду, заменив `user@lenovo` на адрес стенда. Checkout Lenovo должен быть в ветке `experimental/cuda-pascal` на указанном выше базовом коммите. `RS04-A.md` включён в перенос для ссылок из этого отчёта.

```bash
rsync -rtR src/cuda/mod.rs src/cuda/pascal_prefill.rs src/cuda/pascal_prefill.cu \
  src/cuda/pascal_prefill/hardware.rs docs/pascal/RS04-{A,B}.md \
  user@lenovo:src/RustingStrata/
```

## Ручная сборка и тесты на Lenovo

Для приёмки RS04-C используйте [единый сценарий](../../tools/pascal/rs04-c.sh) и [дополнение RS04-B2](RS04-B2.md#дополнительная-проверка-перед-rs04-c). После B2 тест содержит 168 основных случаев, 12 сравнений full/chunked и 2 сравнения с decode. Сценарий требует эти подтверждения и отклоняет явный SKIP даже при успешном статусе libtest. Ниже сохранена ручная последовательность исходного этапа B.

В Bash на Lenovo используйте окружение RS03 с уже скачанными Cargo-зависимостями и NVRTC 12.9.86. Блок собирает Rust-тесты, запускает CPU-проверки, один раз компилирует полный cubin через существующий тест загрузки RS03-A и повторно загружает его из кеша. Следующие GPU-тесты используют тот же кеш. Существующий кеш RS03 и cubin `d0ceab50e1b02761.cubin` сохраните как baseline. Новый исходник меняет ключ cubin SM 6.1, который включает исходник, архитектуру и тег NVRTC с дополнительными опциями.

```bash
(
  set -euo pipefail
  cd "$HOME/src/RustingStrata"
  test "$(git branch --show-current)" = experimental/cuda-pascal
  rs04_log="$HOME/rs04-b-logs"
  mkdir -p "$rs04_log"
  XDG_CACHE_HOME="$(mktemp -d "$rs04_log/cache.XXXXXX")"
  export XDG_CACHE_HOME
  printf '%s\n' "$XDG_CACHE_HOME" | tee "$rs04_log/cache-path"
  nvrtc_dir="$HOME/.local/opt/nvrtc-12.9.86/lib"
  export STRATA_NVRTC="$nvrtc_dir/libnvrtc.so.12.9.86"
  export LD_LIBRARY_PATH="$nvrtc_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export STRATA_EXPERIMENTAL_PASCAL=1 CUDA_MODULE_LOADING=EAGER CUDA_CACHE_DISABLE=1
  unset STRATA_NVRTC_OPTS STRATA_LLAMA_NUMERICS STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW
  test -r "$STRATA_NVRTC"
  {
    git rev-parse HEAD
    sha256sum src/cuda/{mod.rs,kernels.cu,nvrtc.rs,pascal_attention_test.rs,pascal_prefill.rs,pascal_prefill.cu} \
      src/cuda/pascal_prefill/hardware.rs tests/common/{attention_reference.rs,quant_reference.rs} "$STRATA_NVRTC"
    rustc --version
    cargo --version
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
  } 2>&1 | tee "$rs04_log/environment.log"
  cargo test --offline --locked --lib --no-run 2>&1 | tee "$rs04_log/build.log"
  cargo test --offline --locked --lib rs04_b_checks_pascal -- --nocapture 2>&1 | tee "$rs04_log/cpu.log"
  rg -q '2 passed; 0 failed; 1 ignored' "$rs04_log/cpu.log"

  run_gpu_test() {
    local name="$1" logfile="$2"
    cargo test --offline --locked --lib "$name" -- --exact --ignored --nocapture 2>&1 | tee "$logfile"
    rg -q '^running 1 test$' "$logfile"
    rg -q '1 passed; 0 failed; 0 ignored' "$logfile"
  }

  run_gpu_test cuda::tests::rs03_a_loads_pascal_module "$rs04_log/module.log"
  rg -q 'sm_61 cubin compiled:' "$rs04_log/module.log"
  rg -q 'sm_61 cubin cache hit:' "$rs04_log/module.log"
  rg -q '473 CUDA functions resolved' "$rs04_log/module.log"
  find "$XDG_CACHE_HOME/rusting_strata" -maxdepth 1 -type f -name '*.cubin' -exec sha256sum {} + \
    | tee "$rs04_log/cubin.sha256"
  test -s "$rs04_log/cubin.sha256"

  run_gpu_test cuda::pascal_prefill::hardware::rs04_b_checks_pascal_tiled_prefill "$rs04_log/prefill.log"
  run_gpu_test cuda::tests::rs03_b_executes_pascal_add "$rs04_log/rs03-b.log"
  run_gpu_test cuda::tests::rs03_c_executes_pascal_dp4a_gemv "$rs04_log/rs03-c.log"
  run_gpu_test cuda::tests::rs03_d_executes_pascal_fma_gemm "$rs04_log/rs03-d.log"
  run_gpu_test cuda::pascal_attention_test::rs03_e_checks_fp16_kv_and_decode "$rs04_log/rs03-e.log"
)
```

Для повторного прогона GPU-тестов используйте путь из `~/rs04-b-logs/cache-path` и те же настройки окружения. Тест загрузки `rs03_a_loads_pascal_module` требует свежий кеш, поэтому его повторный запуск с сохранённым кешем завершится ошибкой. Логи и фактические атрибуты GPU входят в RS04-C. План диагностики памяти и синхронизации описан в [RS04-A](RS04-A.md#план-rs04-c-на-lenovo).

## Лицензия

В CUDA-файле сохранены уведомления авторов и полный MIT. Адаптированы распределение QK/PV по lane, staging FP16 K/V, хранение score в регистрах, online softmax и FP32 накопление. В RustingStrata добавлены собственная адресация, предикаты causal и хвостов, выходной gate и запуск без разделения KV. Из GGML не переносятся его tensor ABI, пул, конвертация KV и combine. CUDA-файл использует локальные `ink_h2f2`/`h2f`, `warp_max`, `warp_sum` и `sigmoid`. [Закреплённый исходник](https://github.com/ikawrakow/ik_llama.cpp/blob/93fcd517074fc767d8c903beb89ebaf5be269fb7/ggml/src/ggml-cuda/fattn-tile-f32.cu) · [MIT](https://github.com/ikawrakow/ik_llama.cpp/blob/93fcd517074fc767d8c903beb89ebaf5be269fb7/LICENSE) · [PR #2142](https://github.com/ikawrakow/ik_llama.cpp/pull/2142) · [PR #2580](https://github.com/ikawrakow/ik_llama.cpp/pull/2580)
