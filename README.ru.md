🌐 [English](README.md) | [Русский](README.ru.md) | [中文](README.zh.md)

# ДИСКЛЕЙМЕР
ДАННЫЙ БОТ ПРЕДНАЗНАЧЕН ДЛЯ ЛИЧНОГО ИСПОЛЬЗОВАНИЯ И НЕ НЕСЁТ ЦЕЛИ ИСПОЛЬЗОВАТЬСЯ ВО ЗЛО, ОН БЫЛ СОЗДАН ДЛЯ ИЗУЧЕНИЯ ВОЗМОЖНОСТЕЙ ПИТОНА И ТЕЛЕГРАММА, ЧТО БЫ ПОНЯТЬ НА ЧТО СПОСОБЕН ЛИЧНО Я. НА КОДЕ БОТА МОЖНО УЧИТЬ, НО ЗАПРЕЩЕННО ИСПОЛЬЗОВАТЬ ВО ЗЛО.


# TG AI Userbot (актуальная версия)

Проект для Telegram userbot с двумя backend-режимами:
- `GGUF` через `llama-cpp-python` (Qwen/Mistral/Llama).
- `MiniGPT` (локальная модель `model.pt`, обучение в этом репозитории).

## Что обновлено относительно старого README

- Убраны устаревшие шаги с `parse_dataset.py` (файла в проекте нет).
- Добавлен актуальный экспорт истории через `export_history.py`.
- Добавлен режим выбора backend: `auto | gguf | minigpt`.
- Добавлены `TurboQuant` функции для GGUF и MiniGPT.
- Добавлены скрипты автозапуска: `start_autoreply.ps1` и `stop_autoreply.ps1`.
- Добавлено описание `settings.env` из GUI (`config_ui_py` / `config_ui_cpp`).
- Обновлены команды тест-чата и команды управления из Telegram.

## Структура проекта

- `bot.py` — основной Telegram userbot.
- `test_chat.py` — локальный чат без Telegram API.
- `config.py` — безопасные настройки по умолчанию + override из локального `settings.env` и env-переменных.
- `llm_engine.py` — GGUF движок на `llama-cpp-python`.
- `train.py` — обучение MiniGPT на датасетах из `DATASETS`.
- `export_history.py` — выгрузка пар диалогов из Telegram в `chat_history.txt`.
- `convert_dataset.py` — конвертер CSV/JSON/JSONL/Parquet/TXT в формат `<USER>/<BOT>`.
- `whitelist.py` / локальный `whitelist.json` — правила ответа по пользователям.
- `logger.py` — периодический отчёт в Telegram-канал и локальный `activity.jsonl`.
- `quant_utils.py` — выбор квантов GGUF и TurboQuant-помощники.
- `start_autoreply.ps1` / `stop_autoreply.ps1` — запуск/остановка в Windows.

## Требования

- Python 3.11+ (в проекте используется `.venv311`).
- Windows PowerShell (для `.ps1` скриптов), либо macOS/Linux с аналогичными командами.

Минимум:

```powershell
pip install -r requirements.txt
```

Опционально:

```powershell
pip install -r requirements-optional.txt
```

`pandas + pyarrow` нужны для `convert_dataset.py` (CSV/Parquet). `transformers`, `peft`, `accelerate` нужны для `finetune_lora.py`.

## Быстрый старт (Windows)

1. Создай и активируй окружение:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

2. Установи зависимости:

```powershell
pip install -r requirements.txt
```

3. Настрой Telegram-креды:
- Скопируй `config_ui_py\settings.env.example` в `config_ui_py\settings.env`.
- Заполни `API_ID`, `API_HASH`, `PHONE`.
- При необходимости заполни `LOG_CHANNEL` для отчётов логгера.

Можно также открыть GUI:

```powershell
python .\config_ui_py\app.py
```

4. Положи GGUF-модель в папку `models/` (если используешь GGUF режим).

5. Запусти локальный тест:

```powershell
python test_chat.py --mode gguf
```

6. Запусти бота:

```powershell
python bot.py
```

## Конфиг: приоритет источников

Значения подхватываются в таком порядке:

1. `config.py` (база).
2. `config_ui_py/settings.env` (если существует), иначе `config_ui_cpp/settings.env`.
3. Переменные окружения (имеют наивысший приоритет):
- `TG_API_ID`
- `TG_API_HASH`
- `TG_PHONE`
- `TG_SESSION_NAME`
- `LOG_CHANNEL`
- `MODEL_BACKEND`
- `GGUF_MODEL_PATH`
- `GGUF_MMPROJ_PATH`
- `GGUF_N_CTX`
- `GGUF_CONTEXT_TURNS`
- `ENABLE_TURBOQUANT`

## Режимы модели

`MODEL_BACKEND` или флаг `--mode`:
- `auto` — автоматически выбирает GGUF, если есть `*.gguf`.
- `gguf` — только GGUF.
- `minigpt` — только локальная `model.pt`.

Примеры:

```powershell
python bot.py --mode auto
python bot.py --mode gguf
python bot.py --mode gguf --model models\Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ3_M.gguf ##указывайте свою модель
python bot.py --mode minigpt
```

## Подготовка данных и обучение MiniGPT (не обязательно)

1. Экспорт диалогов из Telegram:
1. Экспорт диалогов из Telegram:

```bash
python export_history.py
```

Скрипт теперь экспортирует данные в папку `tg_dataset/`. Он создаёт по одному JSONL-файлу на чат и несколько агрегатов:

- `tg_dataset/<type>_<name>_<chat_id>.jsonl` — файл по чату (группированные реплики).
- `tg_dataset/full_dataset.jsonl` — все записи подряд.
- `tg_dataset/finetune_pairs.jsonl` — пары «контекст → ответ» для дообучения.

Управление экспортом:

- `--select` — интерактивный выбор чатов.
- `--match "подстрока"` — фильтрация по подстроке в названии.
- `--chat-id "id1,id2"` — экспорт только указанных id чатов.
- `--limit N` — переопределяет `LIMIT_PER_CHAT` (максимум сообщений на чат).

Дополнительно можно заранее задать `NAMED_CHATS` и управлять набором экспорта через `SPECIFIC_CHATS` (см. комментарии в начале `export_history.py`). Примеры приведены в файле.

2. Конвертация внешних датасетов:

```powershell
python convert_dataset.py --input tg_dataset --output tg_dataset.txt
python convert_dataset.py --input dataset\train.json --qcol "question" --acol "answer" --output qa.txt
python convert_dataset.py --input dataset --preview
```

3. Пропиши датасеты в `config.py` (`DATASETS`), затем обучи:

```powershell
python train.py
```

После обучения появятся/обновятся `model.pt` и `tokenizer.json`.

## Локальный тест без Telegram

```powershell
python test_chat.py
python test_chat.py --mode gguf
python test_chat.py --mode minigpt
python test_chat.py --mode gguf --train
```

Команды в тест-чате:
- `/temp 0.9`
- `/topk 50`
- `/tokens 200`
- `/reset`
- `/style ...` (GGUF)
- `/stats` (GGUF)
- `/выход`

## Запуск в фоне (Windows)

Скрипт запуска:

```powershell
.\start_autoreply.ps1
.\start_autoreply.ps1 -Detached
```

Скрипт остановки:

```powershell
.\stop_autoreply.ps1
```

Логи фонового запуска пишутся в локальную папку `logs/`.

## Команды управления в Telegram (отправлять от своего аккаунта)

- `!stats` — отчёт по активности.
- `!pause` / `!resume` — пауза и возобновление ответов.
- `!wait 5` — ожидание тишины перед ответом (сек).
- `!retrain` — сохранить GGUF-буфер или дообучить MiniGPT.
- `!wl` — показать whitelist.
- `!wl add <id> <имя>`
- `!wl remove <id>`
- `!wl prefix <id> <prefix>`
- `!wl mode whitelist`
- `!wl mode blacklist`

## TurboQuant (работает плохо или вообще не работает, не советую использовать)

Включается через `ENABLE_TURBOQUANT=true`.

Что делает:
- Для GGUF пытается выбрать/создать более лёгкий квант (например `tq2_0`).
- Для MiniGPT включает dynamic int8 quantization.

Примечание: если квантование для конкретной GGUF несовместимо, код автоматически откатывается к исходной модели.

## GUI для настройки (не работает)

Python GUI:

```powershell
python .\config_ui_py\app.py
```

C++ GUI (после сборки):

```powershell
cd .\config_ui_cpp
cmake -S . -B build
cmake --build build --config Release
.\build\Release\config_ui.exe
```

GUI сохраняет параметры в `settings.env`, а `config.py` читает их автоматически.

## LoRA: текущее состояние

- `finetune_lora.py` обучает LoRA-адаптер из `style_data.jsonl` и сохраняет в `lora_adapter/`.
- В текущем runtime GGUF бот прежде всего накапливает пары в `style_data.jsonl`.
- Если используешь `--train` в `test_chat.py` (GGUF), сначала запускается `finetune_lora.py`.

## Частые проблемы

- `Telegram user login requires your own API credentials`:
  заполни `API_ID`, `API_HASH`, `PHONE` в `config_ui_py/settings.env` или через env.
- `GGUF найден, но не хватает runtime: llama-cpp-python`:
  установи `llama-cpp-python`.
- `model.pt / tokenizer.json не найдены`:
  сначала запусти `python train.py`.
- Бот не отвечает:
  проверь `REPLY_IN_PRIVATE`, `REPLY_IN_GROUPS`, `!wl mode` и правила в `whitelist.json`.
- OOM на больших GGUF:
  используй более лёгкий квант (Q4/Q3/IQ/TQ) или включи `ENABLE_TURBOQUANT`.

## Полезные утилиты

- `rebuild_cuda.cmd` — переустановка `llama-cpp-python` с CUDA (`GGML_CUDA=ON`) в Windows.
- `adversarial_chat.py` — интерактивный стресс-тест для MiniGPT.

## Безопасность

- Не коммить реальные `settings.env`, `whitelist.json`, `activity.jsonl`, `style_data.jsonl`, `chat_history.txt`, `tg_dataset/`, модели и Telegram-сессии.
- Для продакшн-запуска можно использовать env-переменные вместо локального `settings.env`.
- `SESSION_NAME` создаёт локальный файл Telegram-сессии — храни его приватно.
- Публичный репозиторий должен содержать только `.example`-файлы с пустыми или демонстрационными значениями.

## Лицензия

Проект распространяется под [GNU General Public License v3.0](LICENSE) (copyleft).

Производные работы и распространение кода должны сохранять ту же лицензию и предоставлять исходники получателям на условиях GPL-3.0.
