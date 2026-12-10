# RS06-A — Политика совместимости SM 6.1 и инвентаризация CLI-гейтов

Статус: **локальный патч выполнен** (исключение владельца только для RS06-A; статус аппаратной приёмки RS05 в [RS05-FINAL.md](RS05-FINAL.md) не изменён и остаётся `NO-GO` до прохождения Racecheck Bonsai). Сборка и тесты на Acer не запускались (отсутствуют `cargo` и GPU); требуется прогон на Lenovo.

## 1. Разделение ограничений

| Категория | Что относится | Где проверяется |
|---|---|---|
| **Аппаратные ограничения SM 6.1** | Явный `--gpu --backend cuda`, одно устройство, без silent fallback; запрет Tensor Core / `mma.sync` и `ATTN_F16X2`; 48 KiB shared memory; CUDA Graph отключён | `check_pascal_options` ([src/main.rs](../../src/main.rs#L791)), `cuda::mod` / ядра |
| **Требования совместимости модели** | Архитектура `qwen35`; геометрия `(24, 2048, 6144, 248320)`, `(8, 2, 256, 64)`; `rope_base = 10_000_000.0`, `eps = 1e-6`, `mrope_sections = [11, 11, 10, 0]`, `q_gate`, `!k_interleave`; параметры SSM/DeltaNet `(16, 16, 128, 128, 4)`, `ssm_d_inner = 2048`; Hadamard (`dense`, `block = 512`, `version = 2`, `sign_mode = "explicit"`); расписание слоёв `0..24` (каждый 4-й `Attn`, остальные `Delta`); ровно 320 тензоров (`file == 0`) с точными именами, формами и типами (`42` / `0`) | `check_bonsai` и `check_inventory` ([src/gpu_model/pascal.rs](../../src/gpu_model/pascal.rs#L4-L87)) |
| **Временные запреты до аппаратной проверки** | Команды `chat`, `serve`, `interface`; `ctx > 256`; `--chunk` вне `4..=32` / не кратный 4 / `dynamic`; `--kv` кроме `f16`; `--llama-numerics`; `--image`/`--video`; draft/MTP/ngram/adapters/caches; `prefill_cpu`, `cpu_frac`, `host_share`, `tail_skip`, `short`; MoE/mHC/PLE/SWA | `check_pascal_cmd` ([src/main.rs](../../src/main.rs#L2210)), `check_pascal_options`, `check_bonsai` |

## 2. Матрица изменений в загрузчике (`src/gpu_model/pascal.rs`)

| Проверка | Было | Стало (RS06-A) |
|---|---|---|
| `general.name == "Ternary-Bonsai-2-2B"` | обязательна | **убрана** |
| Размер файла GGUF `== 546_689_504` B | обязателен | **убрана** |
| `arch == "qwen35"` + геометрия + SSM + Hadamard | обязательна | **оставлена** |
| Расписание слоёв `0..24` без MoE/mHC/PLE/SWA/адаптеров | обязательна | **оставлена** |
| `check_inventory`: 320 тензоров, формы, типы (`42`/`0`), `file == 0` | обязательна | **оставлена** |
| `ctx <= 256`, `chunk` кратен 4 в `4..=min(32, ctx)` | обязательна | **оставлена** |

## 3. Командные гейты, явный `serve` и запуск без аргументов

- **При `STRATA_EXPERIMENTAL_PASCAL=1`:** `run()` вызывает `check_pascal_cmd` до открытия модели и до `Engine::runner`. Разрешены только текстовые `generate` и `score`. `chat`, `serve`, `interface` и запуск без аргументов (который строит `Cmd::Serve`) **отклоняются явно** с ошибкой `experimental Bonsai CUDA is available only for generate and score`; перехода на CPU нет.
- **Без `STRATA_EXPERIMENTAL_PASCAL=1`:** обычное поведение upstream сохранено без изменений:
  - **Явный `serve`:** `cpu_fallback = false`, на SM 6.1 обычный CUDA-бэкенд завершается ошибкой `min_arch_error` без отката на CPU.
  - **Запуск без аргументов (`start()`, [L2172](../../src/main.rs#L2172)):** строит `serve --gpu --open` и выставляет `engine.cpu_fallback = true`, поэтому на SM 6.1 без opt-in печатает `no GPU backend (...), running on the CPU` и запускает сервер на CPU. Отдельная аппаратная проверка на Lenovo запланирована в RS06-F.

## 4. Изменённые файлы

- [src/gpu_model/pascal.rs](../../src/gpu_model/pascal.rs) — удалены проверки `general.name` и размера файла `546_689_504` B в `check_bonsai`; добавлены синтетические CPU unit-тесты `rs06_a_allows_compatible_profile_with_other_name_and_size` и `rs06_a_rejects_incompatible_arch_geometry_and_tensors`.
- [src/main.rs](../../src/main.rs) — добавлен unit-тест `rs06_a_pascal_gate_blocks_unapproved_commands` в `flag_tests`.
- [docs/pascal/RS06-A.md](RS06-A.md) — данный отчёт.

CUDA-ядра, лимит `ctx <= 256`, `chat`/`interface`/`serve`, MoE и Bonsai 9B не изменялись.

## 5. Команды и статус проверок

На Acer отсутствуют `cargo`/`rustc` и GPU, поэтому компиляция и запуск тестов здесь не выполнялись (`NOT RUN`).

Команды для запуска на Lenovo (по `tools/pascal-test.sh` и `--exact`):

```bash
tools/pascal-test.sh fast
cargo test --locked --lib gpu_model::pascal::tests::rs06_a_allows_compatible_profile_with_other_name_and_size -- --exact
cargo test --locked --lib gpu_model::pascal::tests::rs06_a_rejects_incompatible_arch_geometry_and_tensors -- --exact
cargo test --locked --bin rustingstrata flag_tests::rs06_a_pascal_gate_blocks_unapproved_commands -- --exact
```

## 6. Что осталось проверить на Lenovo

1. Выполнить команды из §5 (проверка сборки, `fast` и 3 новых CPU-теста).
2. Проверить регрессионный эталон `rs05_b_bonsai_cuda` (`tools/pascal-test.sh hardware` при необходимости).
3. Проверить CLI `generate` с `STRATA_EXPERIMENTAL_PASCAL=1` на копии GGUF с изменёнными безвредными метаданными (другое `general.name` и размер) и негативный отказ на несовместимом GGUF до CUDA-вычислений.
4. Для закрытия самого RS05 по-прежнему требуется только незавершённый `compute-sanitizer --tool racecheck` для `rs05_b_bonsai_cuda` ([RS05-FINAL.md](RS05-FINAL.md#L112-L115)).
