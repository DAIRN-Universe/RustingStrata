# RS05-FINAL — Завершение этапа RS05

**Вердикт — GO. Аппаратная приёмка RS05-U3 на Lenovo завершена.** Полный Racecheck Bonsai завершился без замечаний, а его логиты побайтово совпали с архивным контролем 1.7.0 и обычным прогоном RS05-U3. Результат относится к зафиксированному бинарнику U3 (§2, §6).

Проверены локальные архивы `RS05-U3-results.tar.gz` (SHA-256 `48a017b3a0af86586b0ab46113d0ae1fa11ab6fb27771cf85f18ee8becb17545`) и `RS05-C-results.tar.gz` (SHA-256 `2fb2594c94a158eeb0e00c8a92e620a9476139b202cb68d1f9cfa7c7bb76691e`). Критерии взяты из [RS05-C](RS05-C.md), [RS05-U2 §6](RS05-U2.md#6-rs05-u3--команды-для-lenovo) и AGENTS.md. [Issue #2](https://github.com/DAIRN-Universe/RustingStrata/issues/2) фиксирует исходную цель аппаратной приёмки Bonsai.

## 1. Выполненные этапы RS05

| Этап | Итог | Отчёт |
|---|---|---|
| RS05-A / U1 | анализ и подготовка | `RS05-A.md`, `RS05-U1.md` |
| RS05-B / C | реализация и независимая приёмка, GO для U2; контроль `761c9330` | `RS05-B.md`, `RS05-C.md` |
| RS05-D1 | анализ архитектуры | `RS05-D1.md` |
| RS05-U2 | интеграция upstream v1.8.1, исправления D1–D3, статический GO | `RS05-U2.md` |
| RS05-U3 | аппаратные испытания Lenovo (этот отчёт) | архив логов |

## 2. Контрольные SHA

| Объект | SHA |
|---|---|
| Кандидат RS05-U3 | `fdda7373f11798ab37d183efc90b53e574f6fa33` (в `src/` менялся только `src/main.rs`) |
| HEAD в исходном отчёте U3 | `635f0a59a57c869a94b164dbb632a0133edb93b2` (поверх кандидата изменены только `docs/pascal/`: `git diff --stat fdda7373 HEAD` показывает два файла документации) |
| Контроль 1.7.0 | `761c9330dcb5529415853053be04a3098fc90b17` |
| Upstream v1.8.1 | `02322fccfd09a2e841cc6b982864d7524eced4d9` |
| Тестовый бинарник lib (запись U3) | `792c72e9edec8f2a8e0b81d5c55c99887e0522963b61b98456b879e1951af326` |
| Release `rustingstrata` (запись U3) | `7732ef00d894d68c4946c083ab531f9416d3784f07bb94a974d2ae05d73205f6` |
| cubin sm_61 (15 876 560 B) | `24a94d25e710486ac9a235d0936f8d8e23be84e47c5b60cc3422d4ab58061fbf` |
| Логиты CUDA (`cuda-logits.f32`, 4 966 400 B) | `2f386873be30bd84916e0876316db86b28959eeed6d5b1b4b4c4a421a1cb2c6b` |

**Соответствие бинарника исходникам.** Сборка шла в `rs05-u3-20261209-232335/src` и собрала `rusting_strata v1.8.1`. Архив не содержит `git rev-parse` и `sha256sum` дерева исходников. Коммит `fdda7373` существует в истории Pascal-ветки и отличается от `730c2d53` только `src/main.rs`. Версия и тесты D1–D3 (`dynamic-chunk`, `video-guard`) дают косвенную привязку сборки. Хэши бинарников и cubin взяты из записей архива, сами файлы U3 отсутствуют. В итоговом пакете Racecheck строка SHA-256 и путь тестового бинарника полностью совпадают с `logs/binaries.sha256` U3. Эта проверка привязывает Racecheck к ранее принятому артефакту U3. Прямой записи ревизии исходного дерева при сборке нет.

## 3. Подтверждённые аппаратные результаты (GTX 1050, sm_61, 2 GiB)

| Проверка | Результат |
|---|---|
| Сборка release 1.8.1 | OK (4 мин 24 с) |
| CPU-политики: `rs02_kernel_policy`, `min_arch_error_rejects_pascal_and_older` (SM70), `mtp_draft_budget` | OK |
| Загрузка модуля (`rs03_a_loads_pascal_module`) | OK, 523 CUDA-функции. Первый запуск в `module-cache.log` упал из-за не очищенного кеша (`use a fresh cache directory`) — ошибка запуска, не кода. Повтор в `module.log` пройден |
| RS03 B/C/D/E (add, DP4A GEMV, FMA GEMM, FP16 KV + decode) | OK |
| RS04-B tiled prefill, launch contract | OK |
| RS05-B attention dispatch, prefill boundary | OK, decode rel. L2 1.05e-7 |
| `rs05_b_bonsai_cuda` (полная модель) | OK, 84.14 с (`numerical.log`) |
| Memcheck / Synccheck / Initcheck (Bonsai) | 0 errors |
| Полный Racecheck (Bonsai) | 0 hazards, 0 errors, 0 warnings, один Rust-тест прошёл, код возврата 0 (§6–7) |
| RS04 memcheck / initcheck / synccheck | 0 errors |
| RS04 racecheck | 0 hazards |
| Отрицательные проверки (6) | В журналах есть все ожидаемые сообщения отказа (opt-in, backend, KV, speculation, dynamic chunk, video). Коды завершения не сохранены |

### Численная корректность (пороги RS05-C)

Для RS05-U3 максимумы относительного L2 и абсолютного отклонения пересчитаны по `logs/numerical.log`. Все 86 строк сравнений из `racecheck.test.log` совпадают с обычным U3, включая четыре строки decode и проверки всех 18 рекуррентных слоёв в каждой фазе (0–2, 4–6, 8–10, 12–14, 16–18, 20–22).

| Метрика | Макс. rel L2 / max abs | Порог (rel / abs) |
|---|---|---|
| Prefill logits vs CPU | 2.932076e-3 / 5.180424e-2 | 0.05 / 1.0 |
| Decode logits vs CPU | 7.789039e-3 / 1.915786e-1 | 0.05 / 1.0 |
| Conv FIFO, prefill | 5.978475e-4 / 6.862879e-3 | 0.08 / 0.8 |
| Conv FIFO, decode | 1.215374e-2 / 2.220459e-1 | 0.08 / 0.8 |
| DeltaNet state, prefill | 5.602269e-4 / 1.369238e-3 | 0.10 / 0.3 |
| DeltaNet state, decode | 6.705967e-3 / 9.747326e-3 | 0.10 / 0.3 |
| Restore/replay | 0 / 0 | 1e-6 / 1e-5 |
| Другие границы prefill (17 + 48 токенов) | 0 / 0 | 1e-4 / 0.002 |
| Decode после других границ prefill | 0 / 0 | 0.005 / 0.1 |
| Hadamard CUDA vs CPU (входы для двух Q2_0 матриц) | 0 / 0 | 1e-6 / 1e-5 |
| DP4A GEMV (`attn_qkv`, `ffn_down`) | 1.136559e-7 / 2.384186e-7 | 1e-4 / 1e-4 |
| FP32 FMA GEMM (те же матрицы) | 1.187495e-6 / 4.291534e-6 | 1e-4 / 1e-4 |

Деквантизация Q2_0 проверяется в составе DP4A GEMV и FP32 FMA GEMM через независимое CPU-декодирование блоков в `q2_dot`. Отдельного сравнения деквантизованных буферов в архиве нет. Строки с нулевой ошибкой под именами двух матриц относятся к Hadamard.

### Сравнение с llama.cpp (5 строк)

Сравнение повторено по сохранённым файлам с эталоном llama.cpp `0541e50e2fd463b376a3332fd891243aa5ce9c6a`. Argmax CUDA и llama.cpp равен 198 во всех пяти строках. Максимальный rel L2 — 0.0129388 при пороге 0.05, max abs — 0.228492 при пороге 1.0. Результат совпадает с `reference-comparison.log`.

### Воспроизводимость

Логиты обычного U3 и четырёх прогонов под memcheck, synccheck, initcheck и racecheck побайтово совпадают с контрольными логитами RS05-C (§6.1). Для RS04 все четыре инструментированных Rust-теста прошли, а их вывод совпал с обычным тестом после удаления временных меток и длительности.

### Производительность и VRAM

| Сборка | prefill, tok/s (23 ток.) | decode, tok/s (128 ток.) |
|---|---|---|
| Кандидат 1.8.1, 3 прогона | 120.79 / 120.78 / 120.69 | 63.33 / 63.20 / 63.25 |
| Контроль 1.7.0, 3 прогона | 97.91* / 120.63 / 119.50 | 63.29 / 63.29 / 62.92 |

\* первый запуск контроля, выброс. Регрессии нет: decode различается менее 0.5 %, prefill эквивалентен.

VRAM: полная модель (веса + состояние) 560 МБ по логу загрузки; по выборке `numerical.vram.csv` исходное потребление 0 MiB, зарегистрированный максимум 669 MiB при свободных 1327 MiB из ≈1995 MiB. Запаса достаточно. Измерено при ctx 256, 1 слоте.

## 4. Регрессионный эталон Bonsai 2B

Модель `Ternary-Bonsai-2-2B-Q2_0.gguf` (521 МБ), ctx 256, chunk 32, FP16 KV, DP4A GEMV, FP32 FMA GEMM, CUDA Graph выключен, 65 токенов prefill + 4 decode. Эталон: числа таблицы §3 и `cuda-logits.f32` (SHA выше). Промпт ChatML — 23 токена; ответ начинается с «The sky is blue because of a phenomenon called **scattering**.»

## 5. Известные ограничения экспериментального CLI

Разрешён только `--gpu --backend cuda`, одно устройство и слот, FP16 KV, фиксированный `--chunk`, текстовый промпт, без drafts/MTP, prompt/lookup-кешей и адаптеров, без Video и динамического chunk. Требуется `STRATA_EXPERIMENTAL_PASCAL=1`. Без него обычный CUDA-бэкенд отклоняет sm_61. CUDA Graph отключён. Контекст проверен только 256. Это явные отказы, молчаливого отката на CPU/Vulkan нет.

## 6. Сверка итогового пакета Racecheck

Использован `~/rs05-results/racecheck-final-20261210-234005/`. Шесть более ранних попыток в соседних каталогах записали код 255. Архив U3 сохраняет исходный незавершённый Racecheck. Итог приёмки основан на завершённом прогоне в указанном каталоге.

| Проверка | Результат и источник |
|---|---|
| Полный отчёт Racecheck | `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` в `racecheck.sanitizer.log` |
| Rust-тест и процесс | `racecheck.test.log` содержит один запуск `gpu_model::pascal::tests::rs05_b_bonsai_cuda` и итог 1 passed, 0 failed, 0 ignored. `exit-code.txt` содержит 0 |
| Кандидат и тестовый бинарник | Коммит `fdda7373f11798ab37d183efc90b53e574f6fa33` доступен в истории Pascal-ветки. Запись SHA-256 и путь бинарника в `sha256.txt` совпадают с U3 (§2) |
| GGUF | Запись SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650` совпадает с `model-sha256.txt` RS05-A и `identity.txt` RS05-C |
| Логиты | `racecheck-logits.f32` (4 966 400 байт) побайтово совпадает с U3 и контролем 1.7.0 (§6.1) |
| CUDA cache | Журнал фиксирует попадание в кеш для `7bdb1721c3c0c9ed.cubin`, 15 876 560 байт, как в U3. Путь кеша отличается, файл cubin итогового прогона в пакет не входит |

SHA-256 локальных итоговых файлов. Хэши бинарника и модели проверены по сохранённым записям (§2), сами артефакты в пакете отсутствуют.

| Файл | SHA-256 |
|---|---|
| `racecheck.sanitizer.log` | `91dbb142f8feb8786cd6fde6ac035e816b67db14e4b7b400a01386ec106b75c4` |
| `racecheck.test.log` | `db3cfdf27e3c5b9d32d765fd670a787f14a8e9586a87648ec7e068f650495dda` |
| `exit-code.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `sha256.txt` | `40e5e20d79c954568f8b99ce0eff4e079d090aeb0bbd57aea667e5462e9b31d5` |
| `racecheck-logits.f32` | `2f386873be30bd84916e0876316db86b28959eeed6d5b1b4b4c4a421a1cb2c6b` |

### 6.1 Побайтовое сравнение с архивным контролем 1.7.0

Выполнен прямой `cmp` каждой из четырёх выгрузок U3 с `rs05-b.Ce71cT/cuda-logits.f32` из RS05-C (контроль `761c9330`). Все файлы по 4 966 400 байт, SHA-256 `2f386873be30bd84916e0876316db86b28959eeed6d5b1b4b4c4a421a1cb2c6b`. Проверены также все семь файлов из `reference-artifacts.sha256` в RS05-C. Сравнение использует архивный контроль, для которого подтверждены байты и хэш.

Воспроизведение проверки по сохранённым файлам:

```bash
set -euo pipefail
evidence=$(mktemp -d)
sha256sum "$HOME/RS05-U3-results.tar.gz" "$HOME/RS05-C-results.tar.gz"
tar -xzf "$HOME/RS05-U3-results.tar.gz" -C "$evidence"
tar -xzf "$HOME/RS05-C-results.tar.gz" -C "$evidence"
cd "$evidence"
control=rs05-b.Ce71cT
bundle="$HOME/rs05-results/racecheck-final-20261210-234005"
sha256sum "$bundle"/*
diff -u <(head -n 1 logs/binaries.sha256) <(head -n 1 "$bundle/sha256.txt")
diff -u "$HOME/rs05-a-logs/model-sha256.txt" <(tail -n 1 "$bundle/sha256.txt")
test "$(cat "$bundle/exit-code.txt")" = 0
rg -x '========= RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)' "$bundle/racecheck.sanitizer.log"
rg -x 'running 1 test' "$bundle/racecheck.test.log"
rg 'test result: ok\. 1 passed; 0 failed; 0 ignored; .*finished in 2369\.64s' "$bundle/racecheck.test.log"
diff -u <(rg 'relative L2' logs/numerical.log) <(rg 'relative L2' "$bundle/racecheck.test.log")
cmp "$bundle/racecheck-logits.f32" logs/cuda-logits.f32
(cd "$control" && sha256sum --check --strict reference-artifacts.sha256)
for logits in logs/{cuda,memcheck,synccheck,initcheck}-logits.f32 "$bundle/racecheck-logits.f32"; do
  cmp "$logits" "$control/cuda-logits.f32"
  sha256sum "$logits"
done
python3 "$control/reference-compare.py" logs/cuda-logits.f32 "$control/reference-logits.f32" |
  diff -u logs/reference-comparison.log -
rg 'SUMMARY|test result:' logs -g '*.sanitizer.log' -g '*.test.log'
```

## 7. Полный Racecheck и базовый замер для Issue #6

Тест `gpu_model::pascal::tests::rs05_b_bonsai_cuda` с `Ternary-Bonsai-2-2B-Q2_0.gguf` выполнен на Lenovo IdeaPad 330 (Intel Core i5-8300H, GTX 1050 Mobile, SM 6.1, 2 GiB VRAM). Длительности и численные результаты сверены с журналом. RSS и условия охлаждения сообщены оператором Lenovo.

| Показатель | Результат |
|---|---:|
| Полная длительность Rust-теста под Racecheck | 2369.64 с (~39 мин 30 с) |
| Prefill, 65 токенов | 1051.455375 с |
| Decode, 4 токена | 67.783458 с |
| Rust-тесты, успешно / неуспешно | 1 / 0 |
| Код возврата процесса | 0 |
| Restore/replay, rel L2 | 0 |
| Другие границы prefill, rel L2 | 0 |
| Decode после других границ, rel L2 | 0 |
| Наблюдавшийся RSS процесса | ≈8.6 GiB |

Turbo Boost отключили во время прогона после наблюдения температуры CPU около 93 °C. После отключения наблюдалась температура около 65 °C. Эти значения и RSS являются отдельными наблюдениями. Замеров пиковых RSS, температуры и VRAM завершённого Racecheck в доступных материалах нет. Максимальный объём занятой памяти GPU среди контрольных точек Rust-лога составляет 694 450 511 байт после decode. Численные сравнения совпали с U3 (§3).

Измеренная длительность 2369.64 с служит базовым замером полного модельного Racecheck для [Issue #6 — Pascal Hardware Test Optimization and Incremental Validation](https://github.com/DAIRN-Universe/RustingStrata/issues/6). При будущих сравнениях учитывать изменение режима CPU в ходе прогона. Предложенная в Issue #6 выборочная валидация применяется к будущим этапам после утверждения и сохраняет действующие пороги RS05.

## 8. Решение о закрытии

**GO для RS05-U3.** Полный Racecheck закрыл последний обязательный пункт исходного отчёта RS05-FINAL. Контрольные логиты, ранее принятые по совпадению SHA-256, теперь сверены напрямую с архивом 1.7.0. Принятый профиль указан в §4–5.

Ограничения исторического пакета U3 сохраняются. В нём отсутствуют свежие логиты контроля из той же сессии, отдельные коды возврата старых вызовов sanitizer и отрицательных CLI-проверок, отдельная сверка 32-токенного ответа и CLI-выборки VRAM для обеих сборок из RS05-U2 §6.7. Vulkan, HIP и обычный CUDA на SM70+ не проходили аппаратную проверку в этом пакете (RS05-U2 §6.8).

## 9. Переносимая сборка 1.8.1

Отдельно сообщено об успешном smoke-тесте более поздней RustingStrata 1.8.1, собранной на Acer с CPU baseline `x86-64-v3` и запущенной на Lenovo. Ревизия, SHA-256 этого бинарника и журнал запуска локально недоступны. Кандидат RS05-U3 и его бинарники перечислены в §2. Статус smoke-теста относится только к переносу сборки Acer → Lenovo.

RS05-U2 сохраняет исходный статический вердикт и программу испытаний. Позднейшие результаты D1–D3 отражены в §3.

## 10. Архитектурное решение от 2026-12-10: MoE на Pascal исключён

Решено исключить дальнейшую адаптацию и аппаратное тестирование MoE-моделей на NVIDIA Pascal из программы ветки `experimental/cuda-pascal`. Основные направления: Dense-модели, послойная загрузка весов, оптимизация CPU/GPU и эффективное использование 2 GiB VRAM.

- Общий код поддержки MoE не удаляется, совместимость с upstream сохраняется.
- На вердикт RS05 решение не влияет: Bonsai 2B не MoE, MoE на Pascal в RS05 и не проверялся.
- Раздел «Hybrid MoE» в `RS05-U1.md` и MoE-упоминания в `RS05-D1.md` считать историческими.
- Обновлена дорожная карта: [ROADMAP.md](ROADMAP.md).
