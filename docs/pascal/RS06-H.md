# RS06-H — Complete Pascal Attention Geometry Support

**GO к запуску аппаратных испытаний на Lenovo после ревью. NO-GO для аппаратной приёмки новых геометрий и расширенного контекста.** RS05 остаётся **NO-GO** до завершения Racecheck Bonsai. RS06 остаётся **IMPLEMENTED — PENDING VALIDATION**. База локального патча — `a8b7d97e275b175d1e53e9ae38845cc6cbac2982` в `experimental/cuda-pascal`. [Критерии RS06-H](https://github.com/DAIRN-Universe/RustingStrata/issues/2#issuecomment-7583932728) · [RS05-FINAL](RS05-FINAL.md) · [RS06-B](RS06-B.md)

## Матрица допуска

| HD | FP32 tiled prefill на Lenovo, RS04-C | Однотокенный decode и merge | Допуск модели |
| --- | --- | --- | --- |
| 64 | PASS, Q×KV 32×32, 16 512 Б dynamic shared | Существуют one-head и grouped ядра. Матрица RS06-H подготовлена, результаты Lenovo ожидаются | Явный отказ до открытия CUDA |
| 128 | PASS, Q×KV 32×32, 28 800 Б dynamic shared | Существуют one-head и grouped ядра. Матрица RS06-H подготовлена, результаты Lenovo ожидаются | Явный отказ до открытия CUDA |
| 256 | PASS, Q×KV 16×32, 34 944 Б dynamic shared | RS03-E и RS04-C проверили отдельные one-head и grouped маршруты, RS05-B/U3 проверили gated 8 Q / 2 KV через `attn_decode_256` + `attn_merge`. Расширенная матрица ожидается | Compatible при 8 Q / 2 KV и выполнении всех контрактов модели |

RS04-C проверил на GTX 1050 Mobile (SM 6.1, 2048 MiB, NVRTC 12.9.86) по 56 сценариев prefill на HD с двумя KV-головами, G=1/2/4/8, в том числе ненулевой префикс, gate и частичные плитки. Ресурсный лимит устройства — 49 152 Б shared memory. HD=512 и SM 6.0 отклоняются. [RS04-C](RS04-C.md) · [RS03-E](RS03-E.md)

## Статусы моделей

| Статус | Условие |
| --- | --- |
| Compatible | Конфигурация использует допущенные вычислительные маршруты, inventory соответствует проверкам форм, типов и размеров, модель загружена в доступную VRAM с заданным запасом. CLI сообщает этот статус для экспериментального запуска. |
| Validated | Конкретный SHA-256 GGUF, ревизия и параметры запуска прошли аппаратную приёмку с сохранёнными логами. Загрузчик этот статус не назначает. Данные Bonsai 2B при ctx 256 — обязательный регрессионный эталон. Формальное закрытие RS05 и RS06 определяется их отдельными отчётами. |
| Unsupported | Конфигурация требует неподтверждённой геометрии или неподдерживаемых операций, тензоров либо форматов. Загрузчик возвращает причину отказа. При нехватке VRAM запуск завершается явной ошибкой бюджета. |

RS06-H оставляет допущенный attention-маршрут 8/2/256. После приёмки новых комбинаций обновляется проверка геометрии CUDA. Проверки Dense-модели применяются к каждой допущенной конфигурации по тем же правилам. Любой новый GGUF получает статус Validated только после собственного прогона. [Политика CUDA](../../src/cuda/mod.rs) · [Проверка модели](../../src/gpu_model/pascal.rs)

## Проверенные контракты

- **Устройство и численная политика.** Требуются opt-in `STRATA_EXPERIMENTAL_PASCAL=1`, SM 6.1 и соответствующие лимиты блока. Драйверные проверки учитывают static/dynamic shared memory и число потоков для всех трёх плиток, decode и merge. Сохраняются FP16 K/V, DP4A GEMV, FP32 FMA GEMM и запуск без CUDA Graph. CLI требует CUDA, одно устройство и один слот. Ошибка проверки или загрузки возвращается вызывающему коду без перехода на CPU/Vulkan. [CUDA backend](../../src/cuda/mod.rs) · [CLI](../../src/main.rs)
- **Загрузчик и inventory.** Поддерживается существующий dense `qwen35` forward. Проверяются допущенная геометрия decode, равная ширина K/V, gated attention, параметры текстового RoPE, линейное расписание и параметры DeltaNet при наличии таких слоёв. Число слоёв, размеры FFN и словаря берутся из конфигурации. Путь CUDA Hadamard использует общий буфер и знаки ширины embedding, поэтому входы проекций attention output и ssm_out должны совпадать с этой шириной. Проверка выполняется до открытия CUDA. Inventory выводит имена, формы и типы из операций каждого слоя и отклоняет посторонние тензоры. В порядке осей GGUF при `q = nh × HD` и `kv = nkv × HD` формы Q/K/V/O составляют `[embd, 2q]`, `[embd, kv]`, `[embd, kv]`, `[q, embd]`. Поддерживаются один файл GGUF, Q2_0 с малыми тензорами FP32 и tied Hadamard v2 с явными знаками, блоком 512, проверкой кратности проекций и shared memory для GEMV. Для DeltaNet сохраняются подтверждённые SSM-размеры и convolution width 4. MoE, адаптеры, draft/MTP, индексированный attention, sinks, скользящий и host KV отклоняются. [Политика загрузки](../../src/gpu_model/pascal.rs) · [RS05-A](RS05-A.md)
- **Prefill и GQA.** План запуска выбирает плитку по HD. Контракт prefill для модельного пути допускает две KV-головы и G=1/2/4/8, требует gate, плотное causal attention и линейный FP16 KV. Проверяются выравнивание, Q/out/gate, два слова `step` и весь префикс K/V. Тот же предел 4096 применяется в загрузчике и планировщике. Раньше планировщик отклонял позицию после 256 при большем выделенном контексте. Проверка фактического контекста модели и размеров K/V выполняется до записи по слоям. Аппаратный результат RS04-C для отдельного ядра включает префикс длиной 4097. Интегрированный профиль выше 256 ожидает валидации. [Планировщик](../../src/cuda/pascal_prefill.rs) · [Prefill модели](../../src/gpu_model/prefill.rs)
- **Decode и RoPE.** При 8/2/256 отношение G равно 4. Decode использует 16 split-ов на Q-голову и `attn_merge` с выходным gate. Маршрут принудительно выбирает один блок на Q-голову, с 8192 Б dynamic shared memory для decode. Исторические прогоны `attn_decode_gqa_256` проверяли отдельное ядро. Для текста prefill применяет `rope_neox` после Q/K RMSNorm, decode использует fused RMSNorm/RoPE с записью FP16 K/V. В профиле вращаются 64 из 256 компонент, base 10 000 000, M-RoPE для изображений не входит в допуск. [Dispatch и RoPE](../../src/cuda/mod.rs) · [Путь модели](../../src/gpu_model.rs) · [RS05-FINAL](RS05-FINAL.md)
- **Буферы и VRAM.** Строка каждой FP16 K/V-матрицы содержит `nkv × HD` элементов, в профиле это 512 элементов или 1024 Б. Шесть attention-слоёв требуют 3 MiB KV при ctx 256 и 48 MiB при ctx 4096. Prefill slab выделяет регионы на `2q` для gated Q, `q` для нормализованного Q и выхода, `3kv` для raw K, нормализованного K и V на строку. Decode выделяет `nh × 32 × (HD + 2)` FP32 partials и использует первые 16 split-ов на голову. Каждый DeltaNet-слой выделяет FP32 FIFO `3 × 6144` и состояние `16 × 128 × 128` на слот. VRAM-проверка перед загрузкой учитывает байты весов из проверенного inventory, KV, рекуррентное состояние и запас пользователя. CUDA выделяет фактические буферы, включая scratch. После загрузки проверяется остаток VRAM. Эти расчёты задают нижние границы и размеры буферов. Пик VRAM на 2 GiB для расширенного контекста предстоит измерить. [Аллокации модели](../../src/gpu_model.rs) · [Scratch prefill](../../src/gpu_model/prefill.rs)

## Границы контекста Bonsai 2B

| Контекст | FP16 KV, 6 слоёв | CPU-контракт патча | Аппаратные данные для полной модели |
| ---: | ---: | --- | --- |
| 256 | 3 MiB | Последний токен и чанк на границе, отказ за границей | Регрессионный профиль RS05, повтор патча ожидается |
| 512 | 6 MiB | Те же границы | Ожидаются |
| 1024 | 12 MiB | Те же границы | Ожидаются |
| 2048 | 24 MiB | Те же границы | Ожидаются |
| 4096 | 48 MiB | Те же границы | Ожидаются |

CPU-тесты проверяют конец диапазона, короткий K и V отдельно, пустой диапазон, overflow позиции и сброшенные строки KV. В аппаратных тестах причинность проверяется сравнением каждого запроса с его префиксом и подменой будущих строк. Ядро prefill использует `step[0]` и проверенный `end`, ограничивает каждый запрос его позицией. У ядра сохранилась проверка согласованности `step[0] + queries == end`. [Контракт prefill](../../src/cuda/pascal_prefill.rs) · [CUDA-ядро](../../src/cuda/pascal_prefill.cu)

## Вычислительные маршруты и тестовая матрица

| HD | One-head decode, 16 split-ов | Grouped decode, 32 split-а |
| ---: | --- | --- |
| 64 | `attn_decode_64`, 2048 Б dynamic shared | `attn_decode_gqa_64`, 2048 Б |
| 128 | `attn_decode_128`, 4096 Б | `attn_decode_gqa_128`, 36 864 Б для G=1/2/8. `attn_decode_gqa4_128`, 20 480 Б для G=4 |
| 256 | `attn_decode_256`, 8192 Б | `attn_decode_gqa_256`, 8192 Б |

На SM 6.1 HD128 grouped staging копирует FP16 K и V синхронно через регистры. G=4 использует один staging-буфер, остальные указанные варианты используют два. HD64 и HD256 grouped читают KV через регистры без shared staging. Диспетчер и аппаратный стенд используют общие расчёты имени grouped-ядра и dynamic shared. `attn_merge` читает stride `HD + 2` на split, объединяет FP32 partials и умножает на sigmoid из второй половины Q-gate. Зафиксированный маршрут Bonsai использует one-head decode при G=4. Таблица описывает маршруты вычислительных ядер, статус допуска модели указан отдельно выше. [CUDA dispatch](../../src/cuda/mod.rs) · [Ядра](../../src/cuda/kernels.cu)

`kv_store` адресует FP16-элемент по `position × (nkv × HD) + offset`. Для двух KV-голов строка K или V занимает 256, 512 или 1024 Б при HD=64, 128 или 256. Эти шаги сохраняют выравнивание векторных загрузок. У `rope_neox` шаг головы и число вращаемых компонент задаются раздельно. В fused `rms_norm_rope` шаг gated Q равен `2 × HD`, шаг K и нормализованных Q/K — `HD`. Fused K/V запись использует тот же шаг токена, что и `kv_store`. Для всех трёх HD статически выполняются требования кратности HD 32 и чётного `n_rot ≤ HD`. Численная приёмка RoPE в составе модели с HD64/128 остаётся частью проверки конкретного GGUF. [RoPE и KV](../../src/cuda/mod.rs) · [CUDA-реализации](../../src/cuda/kernels.cu)

- `rs06_h_checks_decode_geometry_matrix` использует общий стенд RS03-E для HD=64/128/256, двух KV-голов, G=1/2/4/8 и префиксов 1, 31, 32, 33, 128, 256, 512, 1024, 4096. Он проверяет обе схемы decode/merge, драйверные лимиты, relative L2 ≤ 1e-5 на голову относительно независимого CPU FP64 по фактическим FP16 битам KV, конечность, активные и пустые partials, canary и NaN в первой будущей строке.
- `rs06_h_checks_prefill_then_decode` расширяет стенд RS04-C для той же матрицы. Чанк prefill дописывает KV в подготовленный префикс. Следующий токен дописывается в ту же аллокацию и проверяется через обе схемы decode. При длине 1 prefill и decode проверяются по отдельности. Исторические проверки RS04-C сохраняют сравнение full/chunked на чанках 17+16+32, подмену будущих K/V и исходные пороги prefill, включая max abs. Новый переход проверяет биты записи KV, canary и CPU FP64.
- `rs06_h_checks_bonsai_dispatch_extended_context` использует штатный backend при 8/2/256 и позициях 257, 512, 1024, 2048 и 4096. Чанк из трёх строк, заканчивающийся на 257, пересекает прежний лимит 256. Проверка 256 остаётся в точном тесте RS05-B. Все три теста RS06-H скомпилированы. [RS03-E и decode](../../src/cuda/pascal_attention_test.rs) · [RS04-C и переход prefill → decode](../../src/cuda/pascal_prefill/hardware.rs)

## Команды Lenovo после ревью

Зафиксировать ревизию и SHA GGUF. Перед запуском задать `STRATA_NVRTC` на проверенную библиотеку Lenovo, `RS05_B_GGUF` на эталон из RS05-A и `RS05_CONTROL_LOGITS` на сохранённый контрольный файл из RS05-FINAL. Запускать из корня дерева проверяемой ревизии. Новый каталог кеша нужен для пробы RS03-A, остальные команды переиспользуют его и один каталог сборки.

```bash
set -euo pipefail
: "${STRATA_NVRTC:?}" "${RS05_B_GGUF:?}" "${RS05_CONTROL_LOGITS:?}"
rs06_run=$(mktemp -d "$PWD/rs06-h.XXXXXXXX")
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
export XDG_CACHE_HOME="$rs06_run/cache"
export STRATA_EXPERIMENTAL_PASCAL=1
export RS_TEST_LOG="$rs06_run/times.log"
export RS05_B_LOGITS="$rs06_run/cuda-logits.f32"
git rev-parse HEAD > "$rs06_run/revision.txt"
git status --short > "$rs06_run/worktree.txt"
git ls-files -z --cached --others --exclude-standard -- src Cargo.toml Cargo.lock tools/pascal-test.sh |
  sort -zu | xargs -0 sha256sum > "$rs06_run/sources.sha256"
rustc -Vv > "$rs06_run/rustc.log"
sha256sum "$STRATA_NVRTC" > "$rs06_run/nvrtc.sha256"
sha256sum "$RS05_B_GGUF" > "$rs06_run/gguf.sha256"
printf '%s  %s\n' c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650 "$RS05_B_GGUF" |
  sha256sum --check
printf '%s  %s\n' 2f386873be30bd84916e0876316db86b28959eeed6d5b1b4b4c4a421a1cb2c6b "$RS05_CONTROL_LOGITS" |
  sha256sum --check
nvidia-smi > "$rs06_run/nvidia-smi.log"

cargo test --locked --lib cuda::tests::rs03_a_loads_pascal_module -- --exact --ignored --nocapture 2>&1 | tee "$rs06_run/module.log"
grep -Eq '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$rs06_run/module.log"
tools/pascal-test.sh rs06-h 2>&1 | tee "$rs06_run/geometry.log"
tools/pascal-test.sh hardware 2>&1 | tee "$rs06_run/regression.log"
cmp "$RS05_B_LOGITS" "$RS05_CONTROL_LOGITS"
sha256sum --check "$rs06_run/sources.sha256"
```

Для уровня `acceptance` в новом каталоге прогона заменить три запуска тестов и проверку `module.log` на `tools/pascal-test.sh acceptance 2>&1 | tee "$rs06_run/acceptance.log"`, сохранив `cmp` и проверку исходников. Сценарий сначала прогревает свежий кеш в RS03-A, затем переиспользует его. Базовый прогон и каждый sanitizer записывают отдельный файл логитов. Точный тест считается пройденным, когда в логе ровно один успешный тест. Сравнение с llama.cpp и отрицательные CLI-проверки выполняются по разделам 6.6 и 6.7 [RS05-U2](RS05-U2.md).

Различие логитов, превышение порога, повреждение буфера или пропущенный обязательный тест дают NO-GO для приёмки. Аппаратная приёмка полного Bonsai при ctx выше 256 включает отдельные прогоны RS06-B с измерением VRAM. Racecheck Bonsai закрывается отдельно по RS05-FINAL. [RS05-FINAL](RS05-FINAL.md) · [RS06-B](RS06-B.md)

## Проверка Acer и условия Lenovo

- `CARGO_TARGET_DIR=/opt/rust/target/RustingStrata nice -n 15 cargo check --locked --tests -j 2` — **PASS**, 6,69 с. Использованы установленные Cargo и Rustup из `/opt/rust`. `git diff --check` и `bash -n tools/pascal-test.sh` — **PASS**.
- Целевые CPU-тесты включены в `tools/pascal-test.sh fast` с `--exact`. Они проверяют допуск синтетической модели с другой глубиной и размерами FFN и словаря, вариант без DeltaNet, а также отказы по HD, KV-головам, ширине V, gate, RoPE и MoE, а также выбор плитки и decode-ядра, shared memory, границы линейного KV и размеры буферов для 256/512/1024/2048/4096. На Acer тесты только скомпилированы.
- Регрессионный эталон — `Ternary-Bonsai-2-2B-Q2_0.gguf` из RS05-A, ctx 256, chunk 32, 65 токенов prefill и четыре шага decode. При отдельном разрешении на Lenovo требуется повторить точные тесты dispatch и полной модели, сравнить контрольные логиты и проверить prefill, пересекающий позицию 256, а также decode и VRAM при ctx 512/1024/2048/4096. Аппаратных запусков для RS06-H пока нет. [RS05-FINAL](RS05-FINAL.md) · [RS06-B](RS06-B.md)
- Допуск HD=64/128 требует отдельного прогона decode/merge с FP16 KV, gate, целевой GQA и проверкой границ буферов, затем проверки конкретного GGUF с RoPE, проекциями, рекуррентными слоями при их наличии и итоговыми логитами. Bonsai 9B требует собственной проверки GGUF и RAM/VRAM после приёмок RS05/RS06 и RS07-A.

## Финальное ревью

До открытия CUDA теперь проверяется общий контракт ширин Hadamard. Путь с чистым attention обрабатывает отсутствие SSM без деления на ноль. Некорректный счётчик голов, ранг embedding, диапазон draft-слоёв и переполнение перевода VRAM-запаса в байты дают ошибки. MoE по `expert_count` отклоняется на входе CLI до загрузки модели.

Порядок `acceptance`, раздельные файлы логитов и отказ при нуле тестов проверены с подменой Cargo и Compute Sanitizer. Проверка синтаксиса сценария и блока команд Lenovo прошла. Аппаратные результаты остаются ожидаемыми.

Локальные upstream refs просмотрены на `main=88c7ec0b00d6fbedc8f7900dba0661735db84b38` и `upstream/main=93ee4e24b940a0b0c7434ede49fbe6da7dbfa251`, включая изменения CUDA VRAM margin и QSA. Источник tiled prefill закреплён в RS04-C и Issue #2. Патч переиспользует существующие CUDA-ядра. RS07 остаётся отдельной веткой.
