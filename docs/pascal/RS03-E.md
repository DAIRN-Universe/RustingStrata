# RS03-E — FP16 KV cache и decode attention на Pascal

База — RustingStrata 1.6.1, `experimental/cuda-pascal`, коммит `4fcef9d5b755911beb0d28b4bb51af0fcd2a868c` с рабочими изменениями RS03-C/D. [RS03-A](RS03-A.md) подтвердил контекст SM 6.1 и повторную загрузку полного cubin. [RS03-B](RS03-B.md) подтвердил выполнение `add`. На Acer нет подтверждающих журналов RS03-C/D. Аппаратная приёмка RS03-E предстоит.

## Аппаратный тест

`cuda::pascal_attention_test::rs03_e_checks_fp16_kv_and_decode` использует загрузчик RS03-A/B и требует попадание в штатный кеш cubin. Тест вызывает CUDA напрямую. Ошибка CUDA, промах кеша, неверная запись, некорректный split, NaN/Inf в активном результате или превышение допуска приводят к ошибке теста.

- `kv_store` записывает 1061 позицию двумя диапазонами с началом в 0 и 17. Сравниваются все FP16-биты K и V после записи, включая округление ties-to-even, отрицательный ноль, минимальный FP16 subnormal и крайние конечные значения `±65504`. Последняя контрольная позиция должна сохранить исходные биты.
- `attn_decode_256` выполняет MHA с двумя query heads и двумя KV heads, по 16 splits. `attn_decode_gqa_256` выполняет GQA с 16 query heads и двумя KV heads, по 32 splits. `attn_merge` объединяет результаты в обоих случаях.
- Для обоих режимов проверяются причинные префиксы 1, 17, 33, 529 и 1061, обычные и экстремальные входы обоих знаков. Длины дают пустые splits, неполные 32-позиционные чанки и несколько чанков на split. Для пустых splits допускается только предусмотренный протоколом `max = -Inf` при нулевых сумме и векторе. Для активных splits и итогового выхода требуется конечность.
- Независимый CPU-референс рассчитывает один устойчивый softmax на голову в f64 по FP32 Q и ожидаемым FP16-битам K/V. Он не делит префикс на splits. Использован существующий допуск относительной L2-ошибки **1e-5** из `attn_prefill_matches_decode`.

## Shared memory

| Функция | Запрос dynamic | Static |
| --- | ---: | --- |
| `kv_store` | 0 Б | В ветке FP16 нет статического буфера |
| `attn_decode_256` | 8 192 Б | Буферы редукции, значение из Driver API в журнале |
| `attn_decode_gqa_256` | 8 192 Б | Буферы редукции для групп голов, значение из Driver API в журнале |
| `attn_merge` | 0 Б | Буфер 256 × FP32 (1 024 Б по исходнику) |

Для HD=256 на SM 6.1 `ATT_RUN_CP` отключает staging K/V. Тест запишет сообщённые драйвером static и максимум dynamic для каждой функции и проверит запрошенный dynamic против обоих ограничений. Сумма static и dynamic должна укладываться в 49 152 байта. Значения static в таблице выведены из исходника, аппаратные значения появятся в `rs03-e.log`.

## Предпосылки и ограничения RS04

- Для причинного префилла без окна, маски, sink и gate можно последовательно применять decode attention к каждому запросу с `step = позиция`, если доступны его Q и соответствующий префикс K/V. Тест проверяет эти причинные срезы, хотя полный кеш уже заполнен. Подход математически даёт ту же причинную операцию Q·K → softmax → P·V. Порядок округления может отличаться от tiled prefill. Полный prefill, его интеграция и производительность в RS03-E не проверяются.
- Для существующей плитки `attn_prefill_256` расчёт RS02 даёт 72 704 Б dynamic. Сообщение RS03-A теперь диагностическое. Если плитка RS04 уложится в бюджет, загрузчик сможет её принять. Проверки лимита функций в загрузчике сохранены. Новый размер запроса и фактический запуск плитки относятся к RS04.
- [`attn_prefill_matches_decode`](../../tests/kernels.rs) уже покрывает HD=256, причинный f64-референс, неполную плитку, пустые splits, gate и batched decode. RS03-E использует тот же референс после выделения в общий тестовый модуль.
- Для RS04 уже существуют `attn_prefill_parity_and_outliers` в [CUDA-тестах](../../src/cuda/mod.rs), а также `attn_prefill_extreme_first_key`, `attn_prefill_qsa_mask_all_ones_matches_unmasked` и `attn_prefill_sink_and_window_match_cpu` в [tests/kernels.rs](../../tests/kernels.rs). Их запуск на SM 6.1 потребует пути к адаптированному prefill. Эта задача ограничена FP16 K/V и decode, без запуска моделей.

## Сборка и запуск на Lenovo

На Acer из корня репозитория перенесите файлы в checkout базового коммита, подставив SSH-адрес Lenovo вместо `user@lenovo`. Команда включает общий модуль фикстур из RS03-C/D, нужный для сборки этого рабочего дерева.

```bash
rsync -rtR src/cuda/mod.rs src/cuda/pascal_attention_test.rs tests/kernels.rs \
  tests/common/{attention_reference.rs,quant_reference.rs} docs/pascal/RS03-E.md user@lenovo:src/RustingStrata/
```

На Lenovo выполните блок в Bash. Если кеш RS03-A перемещён, задайте `RS03_E_CACHE_HOME` с путём к каталогу, содержащему `rusting_strata/d0ceab50e1b02761.cubin`.

```bash
(
  set -euo pipefail
  cd "$HOME/src/RustingStrata"
  log_dir="$HOME/rs03-e-logs"
  mkdir -p "$log_dir"
  log="$log_dir/rs03-e.log"
  cache_root="${RS03_E_CACHE_HOME:-$HOME/rs03-a-logs/cache.qXBmKnXQ}"
  cubin="$cache_root/rusting_strata/d0ceab50e1b02761.cubin"
  bash -euo pipefail -s -- "$cache_root" "$cubin" <<'RUN' 2>&1 | tee "$log"
    export XDG_CACHE_HOME="$1"
    cubin=$2
    nvrtc_lib="$HOME/.local/opt/nvrtc-12.9.86/lib"
    export STRATA_NVRTC="$nvrtc_lib/libnvrtc.so.12.9.86"
    export LD_LIBRARY_PATH="$nvrtc_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export STRATA_EXPERIMENTAL_PASCAL=1 CUDA_MODULE_LOADING=EAGER CUDA_CACHE_DISABLE=1
    unset STRATA_NVRTC_OPTS STRATA_LLAMA_NUMERICS STRATA_GEMM_BK STRATA_GEMM_MIN_BLOCKS STRATA_GEMV_LOADW
    test -r "$STRATA_NVRTC"
    test -s "$cubin"
    git rev-parse HEAD
    sha256sum src/cuda/{mod.rs,kernels.cu,nvrtc.rs,pascal_attention_test.rs} \
      tests/common/{attention_reference.rs,quant_reference.rs} "$STRATA_NVRTC" "$cubin"
    rustc --version
    cargo --version
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
    cargo test --offline --locked --lib --test kernels --no-run
    cargo test --offline --locked --lib cuda::pascal_attention_test::rs03_e_checks_fp16_kv_and_decode \
      -- --exact --ignored --nocapture
RUN

  grep -Fxq 'running 1 test' "$log"
  grep -Fq '1 passed; 0 failed; 0 ignored' "$log"
  grep -Fq "sm_61 cubin cache hit: 14122224 bytes ($cubin)" "$log"
  test "$(grep -Fc 'RS03-E: kv_store 1061 positions bit-exact' "$log")" -eq 2
  for kernel in kv_store attn_decode_256 attn_decode_gqa_256 attn_merge; do
    grep -Fq "RS03-E: $kernel shared memory:" "$log"
  done
  for kernel in attn_decode_256 attn_decode_gqa_256; do
    test "$(grep -Fc "RS03-E: $kernel + attn_merge prefix" "$log")" -eq 10
  done
)
```

На Acer вручную получите журнал, включая диагностику при ошибке.

```bash
mkdir -p "$HOME/rs01-logs"
scp user@lenovo:rs03-e-logs/rs03-e.log "$HOME/rs01-logs/rs03-e.log"
```
