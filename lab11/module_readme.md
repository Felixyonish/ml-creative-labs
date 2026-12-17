# Модуль очереди: установка и запуск

Модуль `aml_queue` ставит транзакции закрытого периода в очередь проверки по оценке риска и объясняет каждую позицию. Контракт в [contract.md](contract.md), сложные случаи в [cases.md](cases.md).

## Что нужно

- Python 3.10 или новее. Проверено на Python 3.13.9 (Windows 11).
- Сторонних библиотек модуль не требует, только стандартная библиотека Python, поэтому `pip install` не нужен. Ключей, паролей и платных сервисов нет.
- Рабочая папка: `lab11`. Все команды ниже выполняются из нее.
- Набор данных Elliptic для запуска не нужен: модель лежит в [model/model_v1.json](model/model_v1.json), примеры запросов синтетические и лежат в [examples](examples).

## Команды

Тесты модуля (25 тестов, около 2 секунд):

```powershell
python -m unittest aml_queue.test_aml_queue -v
```

Ожидаемый результат: строка `Ran 25 tests` и `OK`.

Сложные случаи и примеры запуска (около 5 секунд):

```powershell
python -m aml_queue run
```

Команда поднимает модуль отдельным процессом на свободном порту и отправляет ему 25 запросов сложных случаев по HTTP. Ожидаемый результат: 25 строк, которые начинаются с «да», и последняя строка `Совпало 25 из 25`. Файлы появятся или обновятся: [examples/normal.json](examples/normal.json), [examples/out_of_range.json](examples/out_of_range.json), [examples/empty.json](examples/empty.json), [results/api_examples.json](results/api_examples.json), [results/cases_results.json](results/cases_results.json), [results/cases_results.md](results/cases_results.md). Повторный запуск дает те же файлы.

Очередь одного периода без сервера:

```powershell
python -m aml_queue queue examples\normal.json
```

Ожидаемый результат: JSON с `"status": "ok"`, пятью карточками в `queue` и `"human_decision_required": true`. Первое место у транзакции 9000000002 с оценкой риска 0,959347.

Локальный HTTP API:

```powershell
python -m aml_queue.server --port 8765
```

Сервер напишет строку `Модуль очереди: http://127.0.0.1:8765 | режим ok ...` и будет ждать запросов. Остановить: Ctrl+C. В другом окне PowerShell из той же папки:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8765/queue' -Method Post -ContentType 'application/json; charset=utf-8' -InFile examples\normal.json
```

```powershell
$body = @{period='demo-1'; txId=9000000001; decision='подозрительная'; actor='analyst01'} | ConvertTo-Json
```

```powershell
$bytes = [Text.Encoding]::UTF8.GetBytes($body)
```

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8765/decision' -Method Post -ContentType 'application/json; charset=utf-8' -Body $bytes
```

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8765/health'
```

Первая команда вернет очередь (status ok, пять карточек), вторая и третья готовят запись решения в UTF-8, четвертая запишет решение (status recorded, запись появится в runtime/decisions.jsonl), пятая покажет состояние модуля. На ответ с кодом 400 PowerShell выдает исключение, текст ответа модуля виден в его сообщении. После записи решения карточка транзакции 9000000002 в очереди покажет соседа с решением «подозрительная».

## Конфигурация

Все настройки в [config.json](config.json), секретов в нем нет. Таблица полей:

| Поле | Значение | Что задает |
|---|---|---|
| config_version | 1.0 | версия конфигурации; любое изменение параметров записывается как новая версия |
| model_file, model_sha256 | model/model_v1.json, 4030dc52... | файл модели и его sha256; при несовпадении модуль работает в резервном режиме |
| journal_file | runtime/decisions.jsonl | журнал решений, создается при первой записи; папка runtime в .gitignore, при загрузке на GitHub перетаскиванием ее не брать |
| k_default, k_max | 640, 5 000 | мест в очереди по умолчанию и наибольшее k в запросе |
| max_transactions | 25 000 | транзакций в периоде |
| max_body_bytes | 134 217 728 | 128 МБ: запрос настоящего периода 31-35 занимает 63,5 МБ |
| max_period_chars, max_actor_chars, max_comment_chars | 64, 64, 500 | длина строк |
| top_features | 3 | признаков в объяснении |
| explanation_template | 1.0 | версия шаблона текста объяснения |
| host, port | 127.0.0.1, 8765 | адрес сервера; другой адрес, кроме 127.0.0.1, модуль не принимает |

Другую конфигурацию можно указать ключом `--config` или переменной окружения `AML_QUEUE_CONFIG`. Пути в конфигурации считаются от папки, где лежит сам файл конфигурации.

## Модель и проверка на настоящих данных

Эти два скрипта нужны только автору или тому, кто хочет пересобрать модель. Для запуска модуля они не нужны. Им нужны исходные CSV Elliptic (переменная `AML_DATA_DIR`), массивы v2 из ЛР 6 (`AML_PREPARED_DIR`), папки lab06-lab09 этого репозитория и библиотеки numpy, pandas, scikit-learn из [requirements.txt](requirements.txt).

- `python tools/build_model.py` собирает model/model_v1.json: обучает логистическую регрессию ЛР 7 тем же кодом, сверяет признаки с версией v2 и коэффициенты с ЛР 7 и печатает sha256 файла. Этот sha256 записывается в config.json.
- `python tools/check_real.py` отправляет модулю настоящий период 31-35 напрямую и по HTTP и сверяет оценки с ЛР 7. В [results/real_check.json](results/real_check.json) пишутся только сводные числа. Полный ответ с оценками отдельных транзакций Elliptic публиковать нельзя (R4), поэтому он пишется вне папки lab11: в папку из переменной `AML_LR11_OUTPUT` или в lr11_output рядом с массивами v2.

## Проверка этой инструкции

16.12.2026 вся инструкция выполнена в отдельной копии папки lab11, рядом с которой не было папок других лабораторных, чистым Python 3.13.9 без единой сторонней библиотеки:

- тесты: `Ran 25 tests`, `OK`;
- `python -m aml_queue run`: `Совпало 25 из 25`, все шесть файлов в results и examples совпали с файлами репозитория побайтно;
- `python -m aml_queue queue examples\normal.json`: status ok, 5 карточек, первое место у 9000000002 с risk 0,959347;
- сервер и пять команд в Windows PowerShell 5.1: очередь (5 карточек), запись решения (recorded), состояние (1 запись в журнале), повторная очередь (у первого места 1 сосед с решением «подозрительная»); неверный запрос `[1, 2]` дал исключение с текстом ответа object_required. В журнале сервера только метод, путь и код ответа.
