🌐 [English](README.md) | [Русский](README.ru.md) | [中文](README.zh.md)

# DISCLAIMER
THIS BOT IS INTENDED FOR PERSONAL USE AND IS NOT INTENDED TO BE USED FOR Evil. IT WAS CREATED TO EXPLORE THE CAPABILITIES OF PYTHON AND TELEGRAM, TO UNDERSTAND WHAT I AM PERSONALLY CAPABLE OF. YOU CAN LEARN FROM THE BOT'S CODE, BUT IT IS PROHIBITED FROM USE FOR Evil.

# TG AI Userbot (current version)

A Telegram userbot project with two backend modes:
- GGUF via llama-cpp-python (Qwen/Mistral/Llama).
- MiniGPT (local model model.pt, training in this repository).

## What's updated relative to the old README

- Removed obsolete steps from `parse_dataset.py` (the file is not in the project).
- Added up-to-date history export via `export_history.py`.
- Added backend selection mode: `auto | gguf | minigpt`.
- Added `TurboQuant` functions for GGUF and MiniGPT.
- Added autostart scripts: `start_autoreply.ps1` and `stop_autoreply.ps1`.
- Added `settings.env` description from the GUI (`config_ui_py` / `config_ui_cpp`).
- Updated test chat commands and control commands from Telegram.

## Project Structure

- `bot.py` — the main Telegram userbot.
- `test_chat.py` — local chat without the Telegram API.
- `config.py` — secure default settings + override from local `settings.env` and env variables.
- `llm_engine.py` — GGUF engine based on `llama-cpp-python`.
- `train.py` — MiniGPT training on datasets from `DATASETS`.
- `export_history.py` — exporting conversation pairs from Telegram to `chat_history.txt`.
- `convert_dataset.py` — CSV/JSON/JSONL/Parquet/TXT converter to `<USER>/<BOT>` format.
- `whitelist.py` / local `whitelist.json` — response rules for users.
- `logger.py` — periodic reporting to a Telegram channel and local `activity.jsonl`. - `quant_utils.py` — GGUF quant selection and TurboQuant helpers.
- `start_autoreply.ps1` / `stop_autoreply.ps1` — start/stop on Windows.

## Requirements

- Python 3.11+ (the project uses `.venv311`).
- Windows PowerShell (for `.ps1` scripts), or macOS/Linux with similar commands.

Minimum:

```powershell
pip install -r requirements.txt
```

Optional:

```powershell
pip install -r requirements-optional.txt
```

`pandas + pyarrow` are required for `convert_dataset.py` (CSV/Parquet). `transformers`, `peft`, and `accelerate` are required for `finetune_lora.py`.

## Quick Start (Windows)

1. Create and activate the environment:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Set up Telegram credentials:
- Copy `config_ui_py\settings.env.example` to `config_ui_py\settings.env`.
- Fill in `API_ID`, `API_HASH`, and `PHONE`.
- Optionally, fill in `LOG_CHANNEL` for logger reports.

You can also open the GUI:

```powershell
python .\config_ui_py\app.py
```

4. Place the GGUF model in the `models/` folder (if you're using GGUF mode).

5. Run a local test:

```powershell
python test_chat.py --mode gguf
```

6. Run the bot:

```powershell
python bot.py
```

## Config: Source Priority

Values ​​are picked up in the following order:

1. `config.py` (base).
2. `config_ui_py/settings.env` (if it exists), otherwise `config_ui_cpp/settings.env`. 3. Environment variables (highest priority):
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

## Model modes

`MODEL_BACKEND` or `--mode` flag:
- `auto` — automatically selects GGUF if `*.gguf` exists.
- `gguf` — only GGUF.
- `minigpt` — only local `model.pt`.

Examples:

```Powershell
python bot.py --mode auto
python bot.py --mode gguf
python bot.py --mode gguf --model models\Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ3_M.gguf ##specify your model
python bot.py --mode minigpt
```

## Preparing data and training MiniGPT (optional)

1. Exporting conversations from Telegram:
1. Exporting conversations from Telegram:

```bash
python export_history.py
```

The script now exports conversations into the `tg_dataset/` folder. It writes one JSONL file per chat plus aggregated files:

- `tg_dataset/<type>_<name>_<chat_id>.jsonl` — per-chat records (grouped turns).
- `tg_dataset/full_dataset.jsonl` — all records combined.
- `tg_dataset/finetune_pairs.jsonl` — context → response pairs for fine-tuning.

You can control which chats are exported via CLI options or in-script settings:

- `--select` — interactively choose chats from the list.
- `--match "substring"` — filter chats by substring in title.
- `--chat-id "id1,id2"` — export only these chat ids.
- `--limit N` — override `LIMIT_PER_CHAT` (max messages per chat).

Advanced: you may predefine named chats in the script using `NAMED_CHATS` and control export set with `SPECIFIC_CHATS` (see comments at the top of `export_history.py`). Examples are in the file header.

2. Converting external datasets:

```Powershell
python convert_dataset.py --input tg_dataset --output tg_dataset.txt
python convert_dataset.py --input dataset\train.json --qcol "question" --acol "answer" --output qa.txt
python convert_dataset.py --input dataset --preview
```

3. Add the datasets to `config.py` (`DATASETS`), then train:

```Powershell
python train.py
```

After training, `model.pt` and `tokenizer.json` will appear/be updated.

## Local test without Telegram

```powershell
python test_chat.py
python test_chat.py --mode gguf
python test_chat.py --mode minigpt
python test_chat.py --mode gguf --train
```

Test chat commands:
- `/temp 0.9`
- `/topk 50`
- `/tokens 200`
- `/reset`
- `/style ...` (GGUF)
- `/stats` (GGUF)
- `/exit`

## Run in background (Windows)

Startup script:

```powershell
.\start_autoreply.ps1
.\start_autoreply.ps1 -Detached
```

Script Stops:

```powershell
.\stop_autoreply.ps1
```

Background logs are written to the local area `logs/` folder.

## Telegram control commands (send from your account)

- `!stats` — activity report.
- `!pause` / `!resume` — pause and resume responses.
- `!wait 5` — wait for silence before response (sec).
- `!retrain` — save GGUF buffer or retrain MiniGPT.
- `!wl` — show whitelist.
- `!wl add <id> <name>`
- `!wl remove <id>`
- `!wl prefix <id> <prefix>`
- `!wl mode whitelist`
- `!wl mode blacklist`

## TurboQuant (works poorly or not at all, I don't recommend using it)

Enabled with `ENABLE_TURBOQUANT=true`.

What it does:
- For GGUF, attempts to select/create a lighter quantum (e.g., `tq2_0`).
- For MiniGPT, enables dynamic int8 quantization.

Note: If the quantization for a particular GGUF is incompatible, the code automatically falls back to the original model.

## Configuration GUI (not working)

Python GUI:

```powershell
python .\config_ui_py\app.py
```

C++ GUI (post-build):

```powershell
cd .\config_ui_cpp
cmake -S . -B build
cmake --build build --config Release
.\build\Release\config_ui.exe
```

The GUI stores the settings in `settings.env`, and `config.py` reads them automatically.

## LoRA: Current Status

- `finetune_lora.py` trains the LoRA adapter from `style_data.jsonl` and stores it in `lora_adapter/`.
- In the current GGUF runtime, the bot first accumulates pairs in `style_data.jsonl`.
- If you use `--train` in `test_chat.py` (GGUF), `finetune_lora.py` runs first.

## Common Issues

- `Telegram user login requires your own API credentials`:
fill `API_ID`, `API_HASH`, `PHONE` in `config_ui_py/settings.env` or via env.
- `GGUF found, but missing runtime: llama-cpp-python`:
install `llama-cpp-python`.
- `model.pt / tokenizer.json not found`:
first run `python train.py`.
- Bot not responding:
check `REPLY_IN_PRIVATE`, `REPLY_IN_GROUPS`, `!wl mode`, and rules in `whitelist.json`.
- OOM on large GGUFs:
use a lighter quantum (Q4/Q3/IQ/TQ) or enable `ENABLE_TURBOQUANT`.

## Useful utilities

- `rebuild_cuda.cmd` — reinstalling `llama-cpp-python` with CUDA (`GGML_CUDA=ON`) on Windows.
- `adversarial_chat.py` — interactive stress test for MiniGPT.

## Security

- Don't commit real `settings.env`, `whitelist.json`, `activity.jsonl`, `style_data.jsonl`, `chat_history.txt`, `tg_dataset/`, models, and Telegram sessions.
- For production runs, you can use env variables instead of the local `settings.env`.
- `SESSION_NAME` creates a local Telegram session file — keep it private.
- The public repository should only contain `.example` files with empty or demo values.

## License

This project is distributed under the [GNU General Public License v3.0](LICENSE) (copyleft).

Derivative works and distribution of the code must retain the same license, and the source code must be provided to recipients under the terms of the GPL-3.0.