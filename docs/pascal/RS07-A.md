# RS07-A — Dense Layer Streaming Proof of Concept (Bonsai 2B Q2_0)

**Статус: `IMPLEMENTED — PENDING HARDWARE VALIDATION`**
**Рекомендация по Bonsai 9B: `NO-GO` до прохождения аппаратной валидации RS07-A на Lenovo и закрытия RS05/RS06.**

На Acer выполнена лёгкая проверка компиляции (`cargo check --locked --tests -j 2`, `6.74s`, 0 ошибок). Аппаратные испытания (Baseline 24, Streaming A 18/6, Streaming B 12/12, замеры VRAM/RAM, скорости, объёма H2D-передач и многоходового `chat`) на Acer не выполнялись и перенесены на Lenovo (GTX 1050 Mobile, SM 6.1, 2 GiB VRAM).

## 1. Реализация

Синхронный стриминг плотных слоёв встроен в `GpuModel` без отдельного движка:

- **Явный opt-in:** флаг CLI `--pascal-resident-layers <N>` ([src/main.rs](../../src/main.rs#L257)) работает только при `STRATA_EXPERIMENTAL_PASCAL=1`; без opt-in отклоняется явно. При отсутствии флага (`None`) используется обычный резидентный путь без изменений.
- **Разделение памяти (`DenseStream`, [src/gpu_model.rs](../../src/gpu_model.rs#L191)):**
  - первые `K` слоёв (`0..K-1`), `token_embd.weight`, `output_norm.weight`, а также весь KV-cache (`kc`, `vc`), recurrent state (`conv`, `s`) и рабочие буферы остаются резидентными в VRAM;
  - слои `K..n_layer-1` упакованы в RAM (`Vec<u8>`) с выравниванием `STREAM_ALIGN = 256` байт (с конвертацией `F16 -> F32` при загрузке, аналогично `Backend::upload`);
  - выделен **один** переиспользуемый GPU-буфер (`stream_buf`) по размеру максимального потокового слоя; `GpuTensor` потоковых слоёв ссылаются на смещения внутри `stream_buf`.
- **Синхронная передача (`stage_stream_layer`):** перед выполнением каждого потокового слоя в decode ([src/gpu_model.rs](../../src/gpu_model.rs#L3438)) и prefill ([src/gpu_model/prefill.rs](../../src/gpu_model/prefill.rs#L861)) выполняются `gpu.sync()` → `gpu.htod()` → `gpu.sync()`, с учётом объёма переданных байт и числа передач (`stream_stats()`).
- **Безопасность:** CUDA Graphs отключены; без `STRATA_EXPERIMENTAL_PASCAL=1` поведение не изменено; `--pascal-resident-layers > n_layer` отклоняется до выделения GPU-буферов (`check_streaming` в [src/gpu_model/pascal.rs](../../src/gpu_model/pascal.rs#L52)).

## 2. Воспроизводимые команды запуска (Bonsai 2B Q2_0)

```bash
export STRATA_EXPERIMENTAL_PASCAL=1
MODEL=~/models/Ternary-Bonsai-2-2B-Q2_0.gguf

# Baseline: все 24 слоя резидентны в VRAM
./rustingstrata chat --model "$MODEL" --gpu --backend cuda --ctx 256 --chunk 32 --kv f16 --mtp 0

# Streaming A: 18 резидентных / 6 потоковых
./rustingstrata chat --model "$MODEL" --gpu --backend cuda --ctx 256 --chunk 32 --kv f16 --mtp 0 --pascal-resident-layers 18

# Streaming B: 12 резидентных / 12 потоковых
./rustingstrata chat --model "$MODEL" --gpu --backend cuda --ctx 256 --chunk 32 --kv f16 --mtp 0 --pascal-resident-layers 12
```

## 3. Подготовленные тесты и план валидации на Lenovo

1. **CPU unit-тесты (`fast`):**
   ```bash
   cargo test --locked --lib gpu_model::pascal::tests::rs07_a_streaming_rejects_resident_layers_over_n_layer -- --exact
   cargo test --locked --bin rustingstrata flag_tests::rs07_a_pascal_streaming_flag_parses -- --exact
   ```
2. **Аппаратное сравнение трёх профилей (Baseline 24, Streaming A 18/6, Streaming B 12/12):**
   ```bash
   STRATA_EXPERIMENTAL_PASCAL=1 RS05_B_GGUF="$MODEL" \
     cargo test --locked --lib gpu_model::pascal::tests::rs07_a_dense_streaming_profiles -- --exact --include-ignored --nocapture
   ```
   Проверяет совпадение логитов в пределах `rel L2 <= 1e-4, max abs <= 1e-3`, совпадение greedy argmax токенов, `save_state`/`restore_state`, потребление VRAM, время prefill/decode и статистику `stream_stats()`.
3. **Интерактивный многоходовой `chat`:** запуск команд из §2 для проверки сохранения истории, recurrent state и вывода объёма H2D-передач (`experimental Bonsai streaming H2D: ...`).

## 4. Итог и рекомендация по Bonsai 9B

- **RS07-A:** `IMPLEMENTED — PENDING HARDWARE VALIDATION`.
- **Bonsai 9B:** **`NO-GO`** до получения аппаратного PASS на Lenovo для всех трёх профилей RS07-A (численная эквивалентность, greedy tokens, замеры VRAM/RAM, H2D-трафик и многоходовой `chat`) и закрытия RS05/RS06.
