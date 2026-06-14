# My Project

🌐 [English](PROJECT_MAP.md) | [Русский](PROJECT_MAP-RU.md) 

# Project Map

Краткая карта проекта для новых разработчиков и ревью перед релизом.

## Назначение

Проект представляет собой локальный Telegram userbot с двумя режимами генерации:

- `GGUF` через `llama-cpp-python` для локальных LLM-моделей.
- `MiniGPT` через PyTorch для собственной небольшой Transformer-модели.

Основной интерфейс пользователя - Telegram. Для настройки есть локальные GUI-утилиты и CLI-скрипты.

## Стек

- Python 3.11+
- Telethon
- llama-cpp-python
- PyTorch
- Tkinter для Python GUI
- C++ / WinAPI для альтернативного GUI
- PowerShell и BAT-скрипты для Windows-запуска

## Основные модули

- `bot.py` - главный Telegram userbot: обработка сообщений, команд, whitelist/blacklist, задержек, медиа, выбора backend и генерации ответов.
- `config.py` - безопасные настройки по умолчанию и загрузка локальных override из `settings.env` и env-переменных.
- `llm_engine.py` - GGUF backend на `llama-cpp-python`, контекст диалога, генерация и накопление style-пар.
- `model.py` - локальная MiniGPT/Transformer модель.
- `train.py` - обучение MiniGPT на датасетах в формате `<USER>:` / `<BOT>:`.
- `tokenizer.py` - простой tokenizer для MiniGPT.
- `test_chat.py` - локальный чат без Telegram API.
- `whitelist.py` - whitelist/blacklist и per-user параметры генерации.
- `logger.py` - периодическая статистика и локальный runtime-лог.
- `reply_utils.py` - чистка reasoning-блоков и выделение видимого ответа.
- `quant_utils.py` - выбор GGUF-кванта, TurboQuant helpers и dynamic int8 для MiniGPT.
- `convert_dataset.py` - конвертер CSV/JSON/JSONL/Parquet/TXT в формат `<USER>:` / `<BOT>:`.
- `export_history.py` - экспорт истории Telegram в обучающий формат.
- `finetune_lora.py` - заготовка LoRA-дообучения через HuggingFace/PEFT.
- `adversarial_chat.py` - интерактивный стресс-тест MiniGPT.
- `telegram_auth_only.py` - отдельная проверка Telethon-авторизации без загрузки модели.

## GUI и запуск 

GUI настройки:

- `config_ui_py/app.py` - Python/Tkinter GUI.           `GUI не работает`
- `config_ui_cpp/src/main.cpp` - C++ WinAPI GUI.

Windows-скрипты:

- `start_bot.bat` - меню запуска.
- `start_autoreply.ps1` - запуск бота, включая detached-режим.
- `start_autoreply_dual.ps1` - запуск в двух окнах.
- `run_bot_console.ps1` - консольный запуск с UTF-8 и записью в лог.
- `stop_autoreply.ps1` - остановка запущенного бота.
- `watch_bot_log.ps1` - просмотр логов.
- `rebuild_cuda.cmd` - переустановка `llama-cpp-python` с CUDA.

Локальный тест:

```powershell
python test_chat.py --mode gguf       ##зависит от выбранной модели 
python test_chat.py --mode minigpt    ##зависит от выбранной модели 
```

Запуск бота:

```powershell
python bot.py --mode auto
```

## Конфигурация

Приоритет источников настроек:

1. Значения по умолчанию в `config.py`.
2. Локальный `config_ui_py/settings.env` или `config_ui_cpp/settings.env`.
3. Env-переменные.

Основные env-переменные:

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

## Авторизация и API

Внешний API в проекте - Telegram API через Telethon.

Telethon используется в:

- `bot.py`
- `export_history.py`
- `telegram_auth_only.py`

`logger.py` отправляет отчеты через уже созданный Telethon client, если `LOG_CHANNEL` настроен.

Сетевых OpenAI/Anthropic API в проекте нет. LLM-инференс выполняется локально.

## Потоки данных

Telegram runtime:

1. `bot.py` получает сообщение через Telethon.
2. Whitelist/blacklist и настройки ответа проверяются через `whitelist.py`.
3. Backend выбирается по `MODEL_BACKEND` или CLI-флагу.
4. GGUF-ответ генерируется через `llm_engine.py`, MiniGPT-ответ - через `model.py`.
5. `reply_utils.py` чистит reasoning-блоки и служебные фрагменты.
6. Ответ отправляется обратно в Telegram.
7. `logger.py` пишет локальную статистику и при настройке отправляет отчет в `LOG_CHANNEL`.

Обучение MiniGPT:

1. `export_history.py` или `convert_dataset.py` готовит данные.
2. `train.py` читает пары `<USER>:` / `<BOT>:`.
3. `model.py` обучается и сохраняет локальные артефакты.

LoRA-ветка:

1. `llm_engine.py` может накапливать пары в `style_data.jsonl`.
2. `finetune_lora.py` использует эти пары для LoRA-дообучения.
3. LoRA-артефакты остаются локальными и не коммитятся.

## Известные ограничения

- MiniGPT-ветка и GGUF-ветка развиваются независимо; перед изменениями нужно проверять оба режима.
- Датасеты должны быть приведены к формату, который ожидает `train.py`.
- LoRA-дообучение подготовлено отдельным скриптом, но runtime GGUF требует отдельной проверки совместимости с выбранной моделью.
- Большие GGUF-модели и `GGUF_N_CTX` требуют осторожной настройки RAM/VRAM.
- GUI может не покрывать все низкоуровневые GGUF-настройки.
- Проекту полезны автоматические тесты и CI для базовой проверки импортов, конвертации данных и post-processing ответов.

