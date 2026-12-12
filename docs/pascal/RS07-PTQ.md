# RS07-PTQ · распаковка PTQ1_0 → Q2_0

**Исходный вывод Astra — GO для отдельной проверки на Lenovo. Эффективность ожидает замеров.** На блок из 128 весов можно сэкономить 8 из 36 передаваемых байтов (22,22%). При одинаковой пропускной способности PCIe и последовательном исполнении выигрыш требует, чтобы распаковка занимала меньше времени, чем передача этих 8 байтов на блок. При 1 048 576 блоках это 8 MiB экономии H2D ценой 28 MiB дополнительной VRAM. Неизменяемые веса других типов в экономию не входят.

## Устройство

База эксперимента — `experimental/cuda-pascal` в `16d8a1d8e2f268a69978988a59a99257062e5859`. Отдельный пример Cargo использует [интерфейс Rust](../../examples/rs07_ptq/device.rs) и [ядро](../../examples/rs07_ptq/unpack.cu). Вызывающая сторона выделяет два буфера один раз. Метод `unpack` проверяет контекст и ёмкость и ставит конверсию первых N блоков в очередь. Для чтения из другого потока требуется синхронизация. Один warp формирует 32 байта кодов. Группы входных тритов охватывают 80, 40 и 8 весов. В каждом выходном байте младшие два бита соответствуют первому весу. Обе копии FP16 scale переносятся как байты. Имеются пустой запуск и цикл по сетке для больших N. Ядро использует целочисленные операции, без общей памяти и барьеров в исходнике.

Отдельный модуль компилируется через существующий загрузчик NVRTC для SM 6.1 с NVRTC 12.9. Исходник, версия API и архитектура входят в имя cubin внутри `CACHE/rs07-ptq/`. Для точной идентификации сборки сохраняются SHA библиотеки и cubin. Архитектурные референсы — послойная распаковка DFloat11 и передача сжатых CPU-весов с распаковкой на GPU в FlexFlow Serve. Численный референс — две функции из ggml-quants.c PrismML. [DFloat11](https://github.com/LeanModels/DFloat11/tree/457733886ce6ebc6d8dda1621fad1ffa2661e028) · [FlexFlow Serve](https://github.com/flexflow/flexflow-serve/tree/dd7bee0e9d6e43b1aaf9355a4d2091fdae2b6942) · [PrismML](https://github.com/PrismML-Eng/llama.cpp/blob/cefef7c9d1415814ef2d00ca721ee1b8a6984d55/ggml/src/ggml-quants.c)

## Acer

PASS для cargo check с тестами и примером, переносимой сборки, точного L1 и независимой проверки PrismML. Rust/Cargo 1.100.1, locked cudarc 0.19.10, переносимый dev-профиль x86-64-v3. Финальная инкрементальная сборка примера заняла 1,41 с, тестового файла — 1,26 с, L1 — менее секунды. В каждой позиции входного байта перебраны все 243 пятитритные или 81 четырёхтритная комбинация. Генератор выводит ожидаемые байты из цифр троичного числа и независимо сверяет декодированные веса через Rust. Скрипт компилирует обе исходные C-функции из файла с проверенным SHA-256, сравнивает FP32 побитово и исполняет код ядра с эмуляцией индексов на CPU. Получено точное совпадение 31 104 весов и 8748 выходных байтов.

```bash
export CARGO_TARGET_DIR="$HOME/rust/target/RustingStrata"
export RUSTFLAGS="-C target-cpu=x86-64-v3"
nice -n 15 cargo build --locked --example rs07_ptq -j 2
nice -n 15 cargo test --locked --profile dev --example rs07_ptq -j 2 --no-run
# TEST_BIN — путь после Executable unittests в выводе Cargo
tools/pascal-test.sh L1 --group rs07-ptq --lib-bin "$TEST_BIN"
work=$(mktemp -d)
"$CARGO_TARGET_DIR/debug/examples/rs07_ptq" fixture "$work"
curl -fsSL https://raw.githubusercontent.com/PrismML-Eng/llama.cpp/cefef7c9d1415814ef2d00ca721ee1b8a6984d55/ggml/src/ggml-quants.c -o "$work/ggml-quants.c"
python3 examples/rs07_ptq/check_prism.py "$work" "$work/ggml-quants.c"
```

Локальные логи — `/tmp/rs07-ptq-evidence/L1`. SHA-256 примера — `9574e851643506bb3e5741540847128653c35ff7d73fcf49e893a8057cff5af9`, тестового файла — `8abfb20c23e64ef2f17208e6a6d334f13e47f8b98894dce1623e662da3c49119`.

## Отдельный запуск Lenovo

L2, L3, регистры, static shared/local bytes, фактическая VRAM и времена — **NOT RUN**. Для измерений собрать пример на Acer той же командой с `--release`, перенести исполняемые файлы и точную копию исходников с runner, сверить SHA-256. Указать `TEST_BIN`, `BENCH_BIN` (release) и абсолютный `STRATA_NVRTC` для libnvrtc.so.12.9.86. Для первого запуска выбрать новый каталог, далее использовать тот же. Сохранить журналы с моделью GPU, драйвером, NVRTC и контрольными суммами.

```bash
export XDG_CACHE_HOME=$(mktemp -d)
sha256sum "$TEST_BIN" "$BENCH_BIN" "$STRATA_NVRTC"
nvidia-smi
tools/pascal-test.sh L2 --group rs07-ptq --lib-bin "$TEST_BIN"
tools/pascal-test.sh L3 --group rs07-ptq --lib-bin "$TEST_BIN" --sanitizer memcheck
tools/pascal-test.sh L3 --group rs07-ptq --lib-bin "$TEST_BIN" --sanitizer initcheck
for n in 1 4096 262144 1048576 1800000; do
  "$BENCH_BIN" bench "$XDG_CACHE_HOME" "$n" || break
done
```

Бенчмарк сверяет весь результат до измерений. Оба варианта H2D используют заранее заполненную pinned RAM. Время PCIe-пути включает синхронизацию до готовности выходного буфера. После двух прогревов берётся медиана 20 запусков с чередованием порядка. Для распаковки отдельно выводится время по CUDA events за серию 100 запусков и пропускная способность в выходных GB/s. Разность свободной памяти по драйверу измеряется после добавления PTQ-буфера к существующему Q2-буферу при загруженном модуле. Это инкрементальная стоимость staging. При принятии решения учитывать также запас VRAM потокового слоя RS07 и отличие готовой pinned RAM от полного пути загрузчика.

L4/L5 и регрессии математических ядер вне эксперимента. Используется прежнее свидетельство для существующего пути модели. Распаковщик в нём не вызывается. Решение о практической целесообразности требует чистых L2/L3 и воспроизводимого выигрыша PTQ H2D + unpack над Q2 H2D для размеров потокового слоя на GTX 1050 Mobile.

## Объединённый кандидат RS07

В рабочую ветку `experimental/cuda-pascal` перенесены четыре файла примера Astra, независимое сравнение с PrismML и выборки L1–L3. У обоих worktree база `16d8a1d8e2f268a69978988a59a99257062e5859`. Astra содержал незакоммиченный runner и новые файлы эксперимента. Они сохранены в исходном worktree вместе с результатами. В объединённом дереве ядро `unpack.cu` совпадает побайтово с Astra. Загрузчик модуля и конфигурация запуска общие для примера и RS07. Временные файлы записи cubin уникальны для параллельных загрузок. Архитектурные референсы закреплены выше. Контракты сверены с RS06-H, RS07-REVIEW и Issue #2. [RS06-H](RS06-H.md) · [RS07-REVIEW](RS07-REVIEW.md) · [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2)

Интегрированный путь использует основной CUDA-поток DenseStream. Кэш распаковщика остаётся в `$XDG_CACHE_HOME/rs07-ptq`, кэш основного модуля — в `$XDG_CACHE_HOME/rusting_strata`. Сохраняйте оба манифеста cubin для каждого прогона. Вычислительные ядра Q2_0 и численная политика прежние. Для полного inference требуется новая аппаратная проверка, поскольку адреса весов, lifetime и путь PTQ embedding отличаются. [Устройство и бюджет](RS07.md#9-опциональная-распаковка-ptq1_0-в-densestream)

### Lenovo

Пакет для ревью содержит один CLI `rustingstrata`, `lib-tests`, `ptq-tests`, независимый микробенчмарк `rs07_ptq`, runner и общий diff. Запускать после ревью из каталога пакета. Указать абсолютный `STRATA_NVRTC` для библиотеки 12.9.86, проверенный `RS05_B_GGUF` и отдельный каталог `results`. Для проверки module-load начните с пустого revision cache. Последующие запуски используют тот же каталог.

```bash
set -euo pipefail
sha256sum -c SHA256SUMS
sha256sum "$STRATA_NVRTC" "$RS05_B_GGUF"
nvidia-smi
export XDG_CACHE_HOME=$(mktemp -d)
mkdir -p results
tools/pascal-test.sh L2 --group module --out results/module
tools/pascal-test.sh L2 --group rs07-ptq --out results/unpack-L2
tools/pascal-test.sh L3 --group rs07-ptq --out results/unpack-L3
export STRATA_PASCAL_VALIDATE_GEOMETRY=1
for segment in 256 64 128; do
  export STRATA_PASCAL_ATTN_SEGMENT=$segment
  tools/pascal-test.sh L2 --group rs07-ptq-integration --out "results/combined-$segment-L2"
  tools/pascal-test.sh L3 --group rs07-ptq-integration --out "results/combined-$segment-L3"
done
unset STRATA_PASCAL_ATTN_SEGMENT STRATA_PASCAL_VALIDATE_GEOMETRY
tools/pascal-test.sh L4 --group bonsai --out results/bonsai-L4
tools/pascal-test.sh L4 --group rs07-q2 --out results/rs07-q2-L4
```

Сквозной синтетический тест прогоняет те же веса через Q2_0 и через смешанный PTQ1_0/Q2_0/F32 с допусками rel L2 ≤ 1e-6 и max abs ≤ 1e-5. Проверяются связанный и отдельный LM head, prefill, decode, потоковый и смешанный профили, полностью резидентный штатный профиль и reset после ошибки между H2D и unpack. В каждом сегментированном прогоне эталон Q2_0 использует тот же сегмент. Для сравнения 64/128 с 256 на реальной 16/4/256 модели сохраняются пороги и команды §8 RS07.

Если доступен подходящий Bonsai 2B PTQ1_0, сначала подтвердите геометрию и инвентарь через `info` и запуск штатных проверок загрузчика. Сохраните SHA GGUF и прогоните `score` с IDs 33–97 и продолжением 100–103 с `--ctx 256 --chunk 32 --kv f16 --mtp 0 --cache-ram 0 --vram-margin 128`. Запустите PTQ1_0 с флагом на допущенном полностью резидентном профиле и с `--pascal-resident-layers 0`; сопоставьте top-1 и top-5. Проверка без флага должна отклонить PTQ1_0. При наличии Q2_0 из тех же весов добавьте контроль `score` с теми же IDs, затем сравните скорость `generate` по протоколу §8 при одинаковых параметрах, токенах и n. Для GGUF из разных источников зафиксируйте происхождение и сравнивайте скорость отдельно от численной эквивалентности весов. Измеряйте пиковую VRAM, H2D, prefill и decode и сохраняйте сырые журналы. Микробенчмарк Astra измеряет стоимость собственно переноса и распаковки.

Пример запуска для допущенного штатного профиля 2B. Переменная `RS07_2B_PTQ_GGUF` указывает на существующий файл. Если полностью резидентный профиль превышает бюджет, сохраните отказ и запустите потоковый профиль отдельно.

```bash
export STRATA_EXPERIMENTAL_PASCAL=1
sha256sum "$RS07_2B_PTQ_GGUF" > results/2b-ptq.gguf.sha256
./rustingstrata info --model "$RS07_2B_PTQ_GGUF" > results/2b-ptq.info
python3 -c 'import json; print(json.dumps(dict(prompt=list(range(33, 98)), continuation=list(range(100, 104)))))' > results/score-tokens.json
flags=(--model "$RS07_2B_PTQ_GGUF" --input results/score-tokens.json
       --gpu --backend cuda --device 0 --ctx 256 --chunk 32 --kv f16 --mtp 0 --cache-ram 0 --vram-margin 128)
if ./rustingstrata score "${flags[@]}" > results/2b-ptq-denied.json 2> results/2b-ptq-denied.log; then
  exit 1
fi
grep -F -- 'PTQ1_0 requires --pascal-ptq-unpack' results/2b-ptq-denied.log
./rustingstrata score "${flags[@]}" --pascal-ptq-unpack \
  > results/2b-ptq-resident.json 2> results/2b-ptq-resident.log
./rustingstrata score "${flags[@]}" --pascal-ptq-unpack --pascal-resident-layers 0 \
  > results/2b-ptq-streamed.json 2> results/2b-ptq-streamed.log
```

Bonsai 9B и уже скачанный 27B PTQ1_0 проверяются на соответствие действующим геометрии, инвентарю и бюджету. Для 27B сначала сохраните вывод `info` и SHA существующего файла. При отказе по геометрии зафиксируйте отказ и завершите этот прогон. При отказе по VRAM допустим повтор с меньшим числом резидентных слоёв или контекстом в установленном диапазоне. Порядок реальных проверок и требования §§5–8 RS07 сохраняются. Функциональные результаты и эффективность оформляются раздельно.

### Результаты объединённого кандидата на Acer

| Проверка | Статус |
| --- | --- |
| L1 через `tools/pascal-test.sh` | PASS. 28 точных host-тестов и Cargo check за 26 с. Включены текущие регрессии политики, выравнивания и бюджета Q2_0, новый смешанный инвентарь и проверки CLI. |
| L1 Astra и независимый PrismML | PASS. Точная фикстура и побитовая сверка 31 104 весов на примере из итоговой release-сборки. |
| Переносимый release CLI и пример | PASS. Одна сборка с Rust/Cargo 1.100.1, `--locked -j 2` и `RUSTFLAGS="-C target-cpu=x86-64-v3"` за 361,81 с. Пересборка оптимизированных lib-тестов с финальной фикстурой за 253,76 с. |
| Перенос кэша Acer | PASS. Кэш сверен по содержимому и метаданным до удаления старой копии. После удаления `cargo check --locked --tests --example rs07_ptq -j 2` и release-сборка повторно прошли через `$HOME/rust/target/RustingStrata`. |
| L2, L3, L4, GGUF 2B/9B/27B и производительность | NOT RUN. На Acer нет доступного SM 6.1 и отсутствует `nvidia-smi`. Аппаратная проверка требует Lenovo. |

Журналы Acer находятся в `/tmp/rs07-combined.rugb0OYO`. В пакет Lenovo входят контрольные суммы, базовая ревизия, общий diff и точный список тестов. **GO к ревью и аппаратной проверке. NO-GO для статуса Validated и заявления о выигрыше производительности.**

### Индикация компиляции NVRTC

При компиляции основного модуля Pascal и распаковщика PTQ1_0 на терминале stderr отображается общий индикатор с прошедшим временем. В перенаправленном stderr сообщения о ходе операции идут с настроенным интервалом статуса или каждые 2 с по умолчанию. Завершающая строка содержит итог и длительность. Чтение готового cubin из кэша обходится без индикатора компиляции. Ключи обоих cubin-кэшей сохранены.

На Acer прошли Cargo check с тестами и примером, 9 терминальных тестов, 28 проверок Pascal L1 и L1 Astra. Псевдотерминал и перенаправленный stderr проверены на блокирующей host-операции с успехом и ошибкой. NVRTC-компиляция на SM 6.1 остаётся к подтверждению на Lenovo. Журналы Acer находятся в `/tmp/rs07-progress.lvn83D1H`.
