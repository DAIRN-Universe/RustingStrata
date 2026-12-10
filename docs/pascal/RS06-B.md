# RS06-B — Реализация практической эксплуатации Bonsai 2B (RS06)

**Статус: `IMPLEMENTED — PENDING VALIDATION`**

Разработка функциональности RS06 завершена по разрешению владельца до закрытия RS05. Статус аппаратной приёмки RS05 в [RS05-FINAL.md](RS05-FINAL.md) не изменён и остаётся `NO-GO` до прохождения Racecheck Bonsai. На Acer выполнена лёгкая проверка компиляции (`cargo check --locked --tests -j 2`, `12.04s`, 0 ошибок); запуск CPU-тестов и аппаратные испытания перенесены в единый план RS06-FINAL на Lenovo.

## 1. Реализованные изменения

| Область | Что сделано | Файл |
|---|---|---|
| **Политика совместимости SM 6.1** | Убрана привязка к `general.name` и точному размеру `546_689_504` B; сохранена проверка `arch == "qwen35"`, геометрии, SSM/Hadamard, расписания слоёв `0..24` и 320 тензоров (`check_inventory`) | [src/gpu_model/pascal.rs](../../src/gpu_model/pascal.rs#L4-L87) |
| **Контекст 512–4096 и бюджет VRAM** | Диапазон контекста расширен с `<= 256` до `4..=4096` (регрессионный `ctx = 256` сохранён, поддерживаются `512, 1024, 2048, 4096`); добавлены расчёт FP16 KV (`kv_bytes`, 12 KiB/токен = 3 MiB при 256, 48 MiB при 4096) и явная проверка бюджета VRAM (`check_vram_budget`) до и после загрузки | [src/gpu_model/pascal.rs](../../src/gpu_model/pascal.rs#L4-L53), [src/gpu_model.rs](../../src/gpu_model.rs#L861-L871) |
| **Командные гейты `chat`, `interface`, `serve`** | При `STRATA_EXPERIMENTAL_PASCAL=1` допущены текстовые `chat`, `serve` (`host.parallel <= 1`, `--gpu --backend cuda`) и `interface`. `bench`, `stats`, `update`, `info` и мультимодальный ввод (`--image`, `--video`) по-прежнему отклоняются явно. В `Cmd::Interface` при выборе GPU автоматически подставляется `--backend cuda`. В `Cmd::Chat` и `load_serve_model` добавлен `check_pascal_arch(&g)` | [src/main.rs](../../src/main.rs#L2210-L2229), [src/main.rs](../../src/main.rs#L2712-L2746), [src/main.rs](../../src/main.rs#L5390-L5395) |
| **Запуск без аргументов vs явный `serve`** | При `STRATA_EXPERIMENTAL_PASCAL=1` запуск без аргументов (`start()` -> `serve --gpu --open` + `cpu_fallback = true`) отклоняется в `check_pascal_cmd` до обращения к `cpu_fallback`. Без opt-in поведение upstream не изменено | [src/main.rs](../../src/main.rs#L2186-L2195) |
| **Многоходовой диалог и chat template** | `Cmd::Chat` и `serve` используют `Template::Xml` (`<|im_start|>`, `<|im_end|>`, `<think>`) и `Runner::Gpu` -> `prefill_cached` (`save_state` / `restore_state` DeltaNet + Attn KV, уже проверенные на Pascal в `rs05_b_bonsai_cuda`); при переполнении контекста старые пары реплик сбрасываются, генерация ограничивается `room` | [src/chat.rs](../../src/chat.rs#L473-L530), [src/main.rs](../../src/main.rs#L2854-L2922) |
| **Подготовленные unit-тесты** | Добавлены CPU-тесты совместимости (`rs06_a_allows_compatible_profile_with_other_name_and_size`, `rs06_a_rejects_incompatible_arch_geometry_and_tensors`), контекста/VRAM (`rs06_b_allows_ctx_512_to_4096_and_checks_vram_budget`) и командных гейтов (`rs06_a_pascal_gate_blocks_unapproved_commands`, `rs06_b_pascal_gate_allows_chat_serve_interface_and_rejects_invalid_modes`) | [src/gpu_model/pascal.rs](../../src/gpu_model/pascal.rs#L455-L523), [src/main.rs](../../src/main.rs#L6450-L6492) |

CUDA-ядра (`pascal_prefill.cu`, `kernels.cu`), MoE, Dense Layer Streaming и архитектуры кроме Bonsai 2B не изменялись.

## 2. Известные технические ограничения (до проверки на Lenovo)

- **Запуск тестов на Acer не выполнялся:** компиляция с тестами проверена (`cargo check --locked --tests -j 2`, `12.04s`), но прогон CPU-тестов и аппаратных проверок перенесён на Lenovo.
- **Контекст >256 (`512..=4096`):** `pascal_prefill.cu` и `GpuModel::load_part` не содержат жёстких ограничений на `256`, а 48 MiB KV при `ctx = 4096` укладываются в 2 GiB VRAM, однако численная корректность и отсутствие переполнений при `ctx = 512..=4096` на GTX 1050 ещё не подтверждены аппаратно.
- **Перезапуск `serve` с опциями клиента:** запросы к API, передающие неподдерживаемые параметры (`ctx > 4096`, `kv != f16`, `mtp > 0`, `parallel > 1`), отклоняются `check_pascal_options` / `check_bonsai` при переконфигурации движка.

## 3. Единый план комплексного тестирования RS06-FINAL (Lenovo)

Тесты выполняются однократно без дублирования по политике [RS-TEST.md](RS-TEST.md):

1. **Fast + целевые CPU-тесты (один прогон сборки):**
   ```bash
   tools/pascal-test.sh fast
   cargo test --locked --lib gpu_model::pascal::tests::rs06_a_allows_compatible_profile_with_other_name_and_size -- --exact
   cargo test --locked --lib gpu_model::pascal::tests::rs06_a_rejects_incompatible_arch_geometry_and_tensors -- --exact
   cargo test --locked --lib gpu_model::pascal::tests::rs06_b_allows_ctx_512_to_4096_and_checks_vram_budget -- --exact
   cargo test --locked --bin rustingstrata flag_tests::rs06_a_pascal_gate_blocks_unapproved_commands -- --exact
   cargo test --locked --bin rustingstrata flag_tests::rs06_b_pascal_gate_allows_chat_serve_interface_and_rejects_invalid_modes -- --exact
   ```
2. **Аппаратная регрессия и закрытие RS05 (в одном acceptance-прогоне):**
   - `tools/pascal-test.sh hardware` (включает `rs05_b_bonsai_cuda` при `ctx = 256`).
   - Недостающий `compute-sanitizer --tool racecheck` на `rs05_b_bonsai_cuda` (закрытие блокера RS05).
3. **Валидация контекста 512–4096 и бюджета VRAM (`STRATA_EXPERIMENTAL_PASCAL=1`):**
   - Последовательные запуски `generate` с `Ternary-Bonsai-2-2B-Q2_0.gguf` при `--ctx 512`, `1024`, `2048`, `4096` (с фиксацией пика VRAM и скорости).
   - Негативная проверка бюджета VRAM (например, завышенный `--vram-margin`) — явный отказ `Pascal VRAM budget exceeded`.
4. **Валидация практических режимов (`STRATA_EXPERIMENTAL_PASCAL=1`):**
   - `chat`: многоходовой диалог (3+ реплики, проверка chat template `<|im_start|>`/`<|im_end|>`, сохранения/восстановления состояния и сброса старых реплик у границы `--ctx`).
   - `interface`: интерактивный выбор Bonsai 2B + GPU + `chat` / `serve` (проверка автоподстановки `--backend cuda` и явного отказа при выборе CPU или `bench`).
   - `serve`: запуск `--gpu --backend cuda --ctx 4096`, проверка `/v1/chat/completions` (локально и по LAN), проверка явного отказа на несовместимом GGUF и при попытке `--parallel 2` или запуске без аргументов.
5. **Совместимость метаданных:**
   - Один запуск `generate` на копии Bonsai GGUF с изменённым `general.name` / безвредными метаданными и один негативный запуск на несовместимом GGUF (отказ до CUDA).
