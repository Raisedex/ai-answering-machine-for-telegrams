"""
Тестирование ИИ в терминале — без Telegram, без API.

Режимы:
  python3 test_chat.py                  — автовыбор (GGUF если есть, иначе MiniGPT)
  python3 test_chat.py --mode gguf      — GGUF модель (Qwen/Mistral/Llama)
  python3 test_chat.py --mode minigpt   — своя обученная модель
  python3 test_chat.py --mode gguf --train  — сначала обучить LoRA, потом чат
  python3 test_chat.py --model models/mistral-7b.gguf  — указать конкретный файл
"""

import os
import sys
import random
import argparse
from glob import glob

from config import ENABLE_TURBOQUANT
from quant_utils import (
    apply_minigpt_turboquant,
    ensure_turboquant_gguf,
    is_heavy_gguf,
    pick_preferred_gguf,
)
from reply_utils import split_reasoning_blocks


# ════════════════════════════════════════════════════════════════
#  Определение доступных режимов
# ════════════════════════════════════════════════════════════════
def detect_mode() -> str:
    """Автоматически выбирает режим в зависимости от того что есть."""
    gguf_files = glob("models/*.gguf")
    if gguf_files:
        try:
            from llama_cpp import Llama # type: ignore
            return "gguf"
        except ImportError:
            return "gguf_missing_runtime"
    if os.path.exists("model.pt") and os.path.exists("tokenizer.json"):
        return "minigpt"
    return "none"


def find_gguf(hint: str = None) -> str | None:
    """Находит GGUF файл — конкретный или первый доступный."""
    if hint:
        value = hint.strip()
        candidates = [value]
        if not os.path.isabs(value):
            candidates.append(os.path.join("models", value))
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    files = sorted(glob("models/*.gguf"))
    return pick_preferred_gguf(files, turboquant_enabled=ENABLE_TURBOQUANT)


# ════════════════════════════════════════════════════════════════
#  Загрузка движков
# ════════════════════════════════════════════════════════════════
def load_gguf(model_path: str):
    from llm_engine import LLMEngine, ENGINE_CONFIG
    cfg = dict(ENGINE_CONFIG)
    cfg["model_path"] = model_path
    engine = LLMEngine(cfg)
    return engine


def load_minigpt():
    from tokenizer import Tokenizer
    from model import MiniGPT

    if not os.path.exists("tokenizer.json"):
        print("[ERROR] tokenizer.json не найден! Запусти: python3 train.py")
        sys.exit(1)
    if not os.path.exists("model.pt"):
        print("[ERROR] model.pt не найден! Запусти: python3 train.py")
        sys.exit(1)

    tok = Tokenizer()
    tok.load("tokenizer.json")
    model = MiniGPT(vocab_size=len(tok))
    model.load("model.pt")
    model.eval()
    if ENABLE_TURBOQUANT:
        model, quant_msg = apply_minigpt_turboquant(model)
        print(quant_msg)
    print(f"[OK] MiniGPT загружен ({sum(p.numel() for p in model.parameters()):,} параметров)")
    return model, tok


# ════════════════════════════════════════════════════════════════
#  Генераторы ответов
# ════════════════════════════════════════════════════════════════
def _legacy_reply_gguf(engine, user_text: str, params: dict) -> str:
    return engine.generate(
        user_text=user_text,
        user_id=0,
        temperature=params["temperature"],
        top_k=params["top_k"],
        top_p=params["top_p"],
        max_tokens=params["max_tokens"],
    )


def _legacy_reply_minigpt(model, tok, user_text: str, params: dict) -> str:
    from config import MAX_NEW_TOKENS, TEMPERATURE, TOP_K, TOP_P
    bos  = tok.vocab["<BOS>"]
    user = tok.vocab["<USER>"]
    sep  = tok.vocab["<SEP>"]
    bot  = tok.vocab["<BOT>"]

    prompt = [bos, user] + tok.encode(user_text) + [sep, bot]
    gen_ids = model.generate(
        prompt_ids=prompt,
        max_new=params["max_tokens"],
        temperature=params["temperature"],
        top_k=params["top_k"],
        top_p=params["top_p"],
        eos_id=tok.vocab["<EOS>"],
    )
    reply = tok.decode(gen_ids).strip()
    return reply or random.choice(["хм", "окей", "ладно"])


# ════════════════════════════════════════════════════════════════
#  Основной чат
# ════════════════════════════════════════════════════════════════
def reply_gguf(engine, user_text: str, params: dict) -> tuple[str, list[str]]:
    reply = engine.generate(
        user_text=user_text,
        user_id=0,
        temperature=params["temperature"],
        top_k=params["top_k"],
        top_p=params["top_p"],
        max_tokens=params["max_tokens"],
    )
    thoughts = list(getattr(engine, "last_thoughts", []) or [])
    return reply, thoughts


def reply_minigpt(model, tok, user_text: str, params: dict) -> tuple[str, list[str]]:
    from config import MAX_NEW_TOKENS, TEMPERATURE, TOP_K, TOP_P
    bos = tok.vocab["<BOS>"]
    user = tok.vocab["<USER>"]
    sep = tok.vocab["<SEP>"]
    bot = tok.vocab["<BOT>"]

    prompt = [bos, user] + tok.encode(user_text) + [sep, bot]
    gen_ids = model.generate(
        prompt_ids=prompt,
        max_new=params["max_tokens"],
        temperature=params["temperature"],
        top_k=params["top_k"],
        top_p=params["top_p"],
        eos_id=tok.vocab["<EOS>"],
    )
    raw_reply = tok.decode(gen_ids).strip()
    thoughts, reply = split_reasoning_blocks(raw_reply)
    return reply or random.choice(["хм", "окей", "ладно"]), thoughts


def run_chat(reply_fn, mode: str, engine=None):
    from config import TEMPERATURE, TOP_K, TOP_P, MAX_NEW_TOKENS

    params = {
        "temperature": TEMPERATURE,
        "top_k":       TOP_K,
        "top_p":       TOP_P,
        "max_tokens":  MAX_NEW_TOKENS,
    }

    mode_label = "GGUF" if mode == "gguf" else "MiniGPT"
    print("\n" + "-"*55)
    print(f"  Тест-чат  [{mode_label}]")
    print("-"*55)
    print("  Команды:")
    print("    /temp 0.9   — креативность (0.1–1.5)")
    print("    /topk 50    — разнообразие слов")
    print("    /tokens 200 — длина ответа")
    print("    /reset      — сбросить историю диалога")
    print("    /style      — поменять системный промт (GGUF)")
    print("    /stats      — статистика модели")
    print("    /выход      — выйти")
    print("-"*55 + "\n")

    while True:
        try:
            user_input = input("Ты: ").strip()
        except (KeyboardInterrupt, EOFError):
            if engine:
                engine.flush()
            print("\nПока!")
            break

        if not user_input:
            continue

        # ── команды ─────────────────────────────────────────────
        if user_input in ("выход", "/выход", "exit", "quit"):
            if engine:
                engine.flush()
            print("Пока!")
            break

        if user_input.startswith("/temp "):
            try:
                params["temperature"] = float(user_input.split()[1])
                print(f"  [SET] temperature = {params['temperature']}\n")
            except:
                print("  Формат: /temp 0.85\n")
            continue

        if user_input.startswith("/topk "):
            try:
                params["top_k"] = int(user_input.split()[1])
                print(f"  [SET] top_k = {params['top_k']}\n")
            except:
                print("  Формат: /topk 50\n")
            continue

        if user_input.startswith("/tokens "):
            try:
                params["max_tokens"] = int(user_input.split()[1])
                print(f"  [SET] max_tokens = {params['max_tokens']}\n")
            except:
                print("  Формат: /tokens 200\n")
            continue

        if user_input == "/reset":
            if engine:
                engine.context.reset(0)
            print("  [OK] История диалога сброшена\n")
            continue

        if user_input.startswith("/style ") and engine:
            new_style = user_input[7:].strip()
            engine.set_style(new_style)
            print("  [OK] Системный промт обновлён\n")
            continue

        if user_input == "/stats":
            if engine:
                s = engine.stats()
                print(f"  [STATS] Модель:       {s['model']}")
                print(f"  [STATS] Накоплено пар: {s['style_pairs']}")
                print(f"  [STATS] В буфере:     {s['buffer']}\n")
            continue

        # ── генерация ────────────────────────────────────────────
        try:
            print("  [WAIT] ...", end="\r")
            reply, thoughts = reply_fn(user_input, params)
        except Exception as e:
            print(f"  [ERROR] {e}\n")
            continue

        print(f"ИИ: {reply}\n")

        # собираем диалог для будущего LoRA обучения
        if thoughts:
            print("[THINK]")
            for idx, thought in enumerate(thoughts, start=1):
                print(f"  --- think {idx} ---")
                print(thought)
            print()

        if engine:
            engine.collect(user_input, reply)


# ════════════════════════════════════════════════════════════════
#  Точка входа
# ════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Тест-чат с ИИ")
    parser.add_argument("--mode",    choices=["gguf", "minigpt", "auto"],
                        default="auto")
    parser.add_argument("--model",   default=None,
                        help="Путь к GGUF файлу (если несколько моделей)")
    parser.add_argument("--train",   action="store_true",
                        help="Сначала обучить LoRA, потом запустить чат")
    args = parser.parse_args()

    # ── авто-определение режима ──────────────────────────────────
    mode = args.mode
    if mode == "auto":
        mode = detect_mode()
        if mode == "gguf_missing_runtime":
            print("[ERROR] GGUF найден, но не хватает runtime: llama-cpp-python")
            print("   Установи llama-cpp-python или запусти MiniGPT (нужен model.pt)")
            sys.exit(1)
        if mode == "none":
            print("[ERROR] Ничего не найдено!")
            print("   Для GGUF: положи .gguf файл в папку models/")
            print("   Для MiniGPT: запусти python3 train.py")
            sys.exit(1)
        print(f"[Auto] выбран режим: {mode}")

    # ── LoRA дообучение если запрошено ──────────────────────────
    if args.train and mode == "gguf":
        print("Запускаю LoRA дообучение...\n")
        from finetune_lora import finetune
        finetune()
        print()

    # ── загрузка модели ──────────────────────────────────────────
    engine = None

    if mode == "gguf":
        gguf_path = find_gguf(args.model)
        if not gguf_path:
            print("[ERROR] GGUF файл не найден в папке models/")
            print("   Скачай модель: см. README.md шаг 2")
            sys.exit(1)
        if ENABLE_TURBOQUANT and not args.model:
            print("[TurboQuant] включен: выбран наиболее лёгкий GGUF-квант из models/.")
        if ENABLE_TURBOQUANT and is_heavy_gguf(gguf_path):
            print("[TurboQuant] предупреждение: найден только тяжёлый квант (Q8/F16/F32). Для слабого ПК лучше Q4/Q3/IQ.")
        if ENABLE_TURBOQUANT:
            print("[TurboQuant] проверяю/создаю TurboQuant-версию GGUF (TQ2_0)...")
            gguf_path, tq_msg = ensure_turboquant_gguf(gguf_path, prefer="tq2_0")
            print(tq_msg)
        engine    = load_gguf(gguf_path)
        reply_fn  = lambda text, params: reply_gguf(engine, text, params)

    else:  # minigpt
        model, tok = load_minigpt()
        reply_fn   = lambda text, params: reply_minigpt(model, tok, text, params)

    run_chat(reply_fn, mode, engine)


if __name__ == "__main__":
    main()
