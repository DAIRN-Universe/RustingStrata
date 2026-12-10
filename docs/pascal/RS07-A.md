# RS07-A — Dense Layer Streaming Proof of Concept (Bonsai 2B Q2_0)

**Статус: `IMPLEMENTED — PENDING HARDWARE VALIDATION` (обязательные правки ревью `RS07-A-REVIEW.md` §6 внесены)**
**Рекомендация по Bonsai 9B: `NO-GO` до прохождения аппаратной валидации RS07-A на Lenovo и закрытия RS05/RS06.**

На Acer выполнена лёгкая проверка компиляции (`CARGO_TARGET_DIR=/opt/rust/target/RustingStrata nice -n 15 cargo check --locked --tests -j 2`, `8.01s`, 0 ошибок и предупреждений). Выполнение CPU unit-тестов (`[profile.test]` с `opt-level = 3`) и аппаратные испытания (Baseline 24, Streaming A 18/6, Streaming B 12/12, замеры VRAM/RAM, скорости, объёма H2D-передач и многоходового `chat`) на Acer не выполнялись согласно `AGENTS.md` и перенесены на Lenovo (GTX 1050 Mobile, SM 6.1, 2 GiB VRAM).

## 1. Реализация

Синхронный стриминг плотных слоёв встроен в `GpuModel` без отдельного движка:

- **Явный opt-in и fail-closed валидация (H1):** флаг CLI `--pascal-resident-layers <N>` ([src/main.rs](../../src/main.rs#L257)) работает только при `STRATA_EXPERIMENTAL_PASCAL=1`; при его отсутствии отклоняется на входе в `run()` функцией `check_non_pascal_cmd` ([src/main.rs](../../src/main.rs#L2240)) до диспетчеризации `OWN_ARCHS` и до бинда `serve` (плюс сохранена защита в `Engine::runner`). При отсутствии флага (`None`) используется обычный резидентный путь без изменений.
- **Разделение памяти (`DenseStream`, `pack_dense_stream_layers`, [src/gpu_model.rs](../../src/gpu_model.rs#L191)):**
  - первые `K` слоёв (`0..K-1`), `token_embd.weight`, `output_norm.weight`, а также весь KV-cache (`kc`, `vc`), recurrent state (`conv`, `s`) и рабочие буферы остаются резидентными в VRAM;
  - слои `K..n_layer-1` упакованы в RAM (`Vec<u8>`) с выравниванием `STREAM_ALIGN = 256` байт (с конвертацией `F16 -> F32` в `pack_tensor_bytes`, аналогично `Backend::upload`);
  - выделен **один** переиспользуемый GPU-буфер (`stream_buf`) по размеру максимального потокового слоя; `GpuTensor` потоковых слоёв ссылаются на смещения внутри `stream_buf`.
- **Проверки границ, арифметики и конфигурации (M3):** в `pack_dense_stream_layers`, `pack_tensor_bytes`, `build_dense_stream` и `stage_stream_layer` применена проверяемая арифметика (`checked_next_multiple_of`, `checked_mul`, `checked_add`, `checked_sub`), проверка выравнивания и границ буфера, безопасная индексация `.get()`, явный отказ для неподдерживаемых конфигураций (`MoE`, `HC/mHC`, `PLE`, `attn_sinks`, `QSA`, looped `phys_layer`, неполный `range`, `ns != 1`) и запрет тихого отката в `lt` для потоковых слоёв.
- **Синхронная передача (`stage_stream_layer`):** перед выполнением каждого потокового слоя в decode ([src/gpu_model.rs](../../src/gpu_model.rs)) и prefill ([src/gpu_model/prefill.rs](../../src/gpu_model/prefill.rs#L861)) выполняются `gpu.sync()` → `gpu.htod()` → `gpu.sync()`, с учётом объёма переданных байт и числа передач (`stream_stats()`).
- **Отключение CUDA Graphs (M1):** все вызовы `gpu.graph(...)` в `GpuModel` защищены через `graph_allowed()` (`!self.lora_host && self.stream.is_none()`), явно отключая захват и запуск CUDA Graphs при активном стриминге независимо от бэкенда.

### Выполненные правки по [RS07-A-REVIEW.md](RS07-A-REVIEW.md) §6

| Пункт | Статус | Что изменено |
|---|---|---|
| **H1** | Выполнено | `check_non_pascal_cmd` в `run()` ([src/main.rs](../../src/main.rs#L2240)) + негативный тест `rs07_a_rejects_streaming_flag_without_opt_in` |
| **H2** | Выполнено | Добавлен CPU-тест `rs07_a_pack_dense_stream_layout_alignment_and_bounds` (выравнивание, границы, размеры, `F16→F32`); усилен `rs07_a_dense_streaming_profiles` (допуск `1e-6 / 1e-5`, 16 greedy-токенов, `prefill_cached` на 2 репликах, `reset()` + split chunk, `assert` на снижение VRAM и точные `stream_stats()`, лог `VmRSS`/`VmHWM`) |
| **M1** | Выполнено | `GpuModel::graph_allowed()` (`!self.lora_host && self.stream.is_none()`) на всех 7 вызовах `.graph(...)` в [src/gpu_model.rs](../../src/gpu_model.rs) |
| **M3** | Выполнено | Checked-арифметика, проверки `end <= buf.len()` и `% 256 == 0`, `.get()` в `stage_stream_layer`, отказ на `attn_sinks`/`QSA`/looped `phys_layer`/`ns != 1`, fail-closed `lt` |

Отложенные пункты ревью (`M2`, `M4`, `M5`, `L1–L3`) намеренно не затрагивались.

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

## 3. Подготовленные тесты и результаты проверок

### Проверено на Acer
- `CARGO_TARGET_DIR=/opt/rust/target/RustingStrata nice -n 15 cargo check --locked --tests -j 2`: **PASS (`8.01s`, 0 ошибок, 0 предупреждений)**.
- Запуск бинарников `cargo test` на Acer не выполнялся (по политике `AGENTS.md`).

### Ожидает выполнения на Lenovo
1. **Целевые CPU unit-тесты (`fast`):**
   ```bash
   cargo test --locked --lib gpu_model::pascal::tests::rs07_a_streaming_rejects_resident_layers_over_n_layer -- --exact
   cargo test --locked --lib gpu_model::pascal::tests::rs07_a_pack_dense_stream_layout_alignment_and_bounds -- --exact
   cargo test --locked --bin rustingstrata flag_tests::rs07_a_pascal_streaming_flag_parses -- --exact
   cargo test --locked --bin rustingstrata flag_tests::rs07_a_rejects_streaming_flag_without_opt_in -- --exact
   ```
2. **Аппаратное сравнение трёх профилей (Baseline 24, Streaming A 18/6, Streaming B 12/12):**
   ```bash
   STRATA_EXPERIMENTAL_PASCAL=1 RS05_B_GGUF="$MODEL" \
     cargo test --locked --lib gpu_model::pascal::tests::rs07_a_dense_streaming_profiles -- --exact --include-ignored --nocapture
   ```
   Проверяет: паритет логитов (`rel L2 <= 1e-6, max abs <= 1e-5`), совпадение последовательности из 16 greedy-токенов, `save_state`/`restore_state`, `reset()` + альтернативные границы чанков (`17 + 48`), многоходовой `prefill_cached` (2 реплики с переиспользованием 24 токенов), монотонное снижение VRAM (`used_18 < used_24`, `used_12 < used_18` с порогами `>= 64 MiB` и `>= 150 MiB`), точный учёт H2D-передач (`29 × 6 = 174` / `29 × 12 = 348` передач; `29 × 97,099,776 B` / `29 × 196,328,448 B`) и `VmRSS`/`VmHWM`.
3. **Интерактивный многоходовой `chat` и диагностика:** запуск команд из §2, негативные проверки CLI и `compute-sanitizer --tool memcheck`/`synccheck` по чек-листу [RS07-A-REVIEW.md](RS07-A-REVIEW.md#L130-L157).

## 4. Оставшиеся блокеры и рекомендация по Bonsai 9B

- **Блокер RS07-A:** не выполнены целевые CPU-тесты и аппаратная валидация на Lenovo (GTX 1050 Mobile, SM 6.1, 2 GiB VRAM).
- **Связанный блокер RS05:** открыт прерванный `Racecheck` Bonsai 2B ([RS05-FINAL.md](RS05-FINAL.md)).
- **RS07-A:** `IMPLEMENTED — PENDING HARDWARE VALIDATION` (готов к передаче на Lenovo после выполнения условий `CONDITIONAL GO` из `RS07-A-REVIEW.md`).
- **Bonsai 9B:** **`NO-GO`** до получения аппаратного PASS на Lenovo для RS07-A, закрытия RS05/RS06 и аудита точного GGUF/бюджета Bonsai 9B.
