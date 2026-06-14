# My Project

🌐 [English](PROJECT_MAP.md) | [Русский](PROJECT_MAP-RU.md) 

# Project Map

A brief project roadmap for new developers and pre-release review.

## Purpose

The project is a local Telegram userbot with two generation modes:

- GGUF via llama-cpp-python for local LLM models.
- MiniGPT via PyTorch for a custom small Transformer model.

The primary user interface is Telegram. Local GUI utilities and CLI scripts are available for configuration.

## Stack

- Python 3.11+
- Telethon
- llama-cpp-python
- PyTorch
- Tkinter for Python GUI
- C++ / WinAPI for an alternative GUI
- PowerShell and BAT scripts for Windows launch

## Main Modules

- `bot.py` - the main Telegram userbot: handling messages, commands, whitelist/blacklist, delays, media, backend selection, and response generation.
- `config.py` - secure default settings and loading local overrides from `settings.env` and env variables.
- `llm_engine.py` - GGUF backend on `llama-cpp-python`, dialog context, generation and accumulation of style pairs.
- `model.py` - local MiniGPT/Transformer model.
- `train.py` - MiniGPT training on datasets in the `<USER>:` / `<BOT>:` format.
- `tokenizer.py` - A simple tokenizer for MiniGPT.
- `test_chat.py` - Local chat without the Telegram API.
- `whitelist.py` - Whitelist/blacklist and per-user generation parameters.
- `logger.py` - Periodic statistics and local runtime log.
- `reply_utils.py` - Reasoning block cleaning and visible response highlighting.
- `quant_utils.py` - Selecting a GGUF quant, TurboQuant helpers, and dynamic int8 for MiniGPT.
- `convert_dataset.py` - Converter for CSV/JSON/JSONL/Parquet/TXT to the `<USER>:` / `<BOT>:` format. - `export_history.py` - Telegram history export to a training format.
- `finetune_lora.py` - LoRA pretraining template using HuggingFace/PEFT.
- `adversarial_chat.py` - MiniGPT interactive stress test.
- `telegram_auth_only.py` - Telegram authentication test without loading the model.

## GUI and Launch

GUI settings:

- `config_ui_py/app.py` - Python/Tkinter GUI. `GUI not working`
- `config_ui_cpp/src/main.cpp` - C++ WinAPI GUI.

Windows scripts:

- `start_bot.bat` - launch menu.
- `start_autoreply.ps1` - bot launch, enabling detached mode. - `start_autoreply_dual.ps1` - Run in two windows.
- `run_bot_console.ps1` - Console launch with UTF-8 and logging.
- `stop_autoreply.ps1` - Stop a running bot.
- `watch_bot_log.ps1` - View logs.
- `rebuild_cuda.cmd` - Reinstall `llama-cpp-python` with CUDA.

Local test:

```Powershell
python test_chat.py --mode gguf ##depends on the selected model
python test_chat.py --mode minigpt ##depends on the selected model
```

Running the bot:

```Powershell
python bot.py --mode auto
```

## Configuration

Settings source priority:

1. Default values ​​in `config.py`.
2. Local `config_ui_py/settings.env` or `config_ui_cpp/settings.env`.
3. Env variables.

Main environment variables:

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

## Authorization and API

The external API in the project is the Telegram API via Telethon.

Telethon is used in:

- `bot.py`
- `export_history.py`
- `telegram_auth_only.py`

`logger.py` sends reports through an already created Telethon client if `LOG_CHANNEL` is configured.

There are no OpenAI/Anthropic network APIs in the project. LLM inference is performed locally.

## Data Streams

Telegram runtime:

1. `bot.py` receives a message via Telethon.
2. Whitelist/blacklist and response settings are checked via `whitelist.py`.
3. The backend is selected using `MODEL_BACKEND` or a CLI flag.
4. The GGUF response is generated via `llm_engine.py`, and the MiniGPT response is generated via `model.py`.
5. `reply_utils.py` cleans up reasoning blocks and service fragments.
6. The response is sent back to Telegram.
7. `logger.py` writes local statistics and, when configured, sends a report to `LOG_CHANNEL`.

MiniGPT Training:

1. `export_history.py` or `convert_dataset.py` prepares the data.
2. `train.py` reads `<USER>:` / `<BOT>:` pairs.
3. `model.py` trains and saves local artifacts.

LoRA Branch:

1. `llm_engine.py` can accumulate pairs in `style_data.jsonl`.
2. `finetune_lora.py` uses these pairs for LoRA retraining.
3. LoRA artifacts remain local and are not committed.

## Known Limitations

- The MiniGPT branch and the GGUF branch are developed independently; both modes should be tested before making changes.
- Datasets must be converted to the format expected by `train.py`. - LoRA pretraining is prepared by a separate script, but the GGUF runtime requires a separate compatibility check with the selected model.
- Large GGUF models and `GGUF_N_CTX` require careful RAM/VRAM configuration.
- The GUI may not cover all low-level GGUF settings.
- The project would benefit from automated tests and CI for basic import validation, data conversion, and post-processing.