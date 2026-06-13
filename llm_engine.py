"""
Р”РІРёР¶РѕРє РЅР° Р±Р°Р·Рµ GGUF РјРѕРґРµР»Рё + LoRA Р°РґР°РїС‚РµСЂ РґР»СЏ СЃС‚РёР»СЏ.

РџРѕРґРґРµСЂР¶РёРІР°РµС‚:
  - Р›СЋР±С‹Рµ GGUF РјРѕРґРµР»Рё (Qwen, Mistral, Llama Рё РґСЂ.)
  - LoRA Р°РґР°РїС‚РµСЂ РїРѕРІРµСЂС… СЃС‚РёР»СЏ
  - РљРѕРЅС‚РµРєСЃС‚ РґРёР°Р»РѕРіР° (РїРѕРјРЅРёС‚ РїРѕСЃР»РµРґРЅРёРµ N СЃРѕРѕР±С‰РµРЅРёР№)
  - РђРІС‚РѕСЃР±РѕСЂ РґР°РЅРЅС‹С… РґР»СЏ РґРѕРѕР±СѓС‡РµРЅРёСЏ
"""

import os
import json
from pathlib import Path
from typing import Any, List, Tuple

from reply_utils import split_reasoning_blocks


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  Р—Р°РіСЂСѓР·РєР° llama-cpp
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
try:
    from llama_cpp import Llama # type: ignore
    try:
        from llama_cpp.llama_chat_format import ( # type: ignore
            Llava15ChatHandler,
            Qwen25VLChatHandler,
        )
    except Exception:
        Llava15ChatHandler = None
        Qwen25VLChatHandler = None
    HAS_LLAMA = True
except ImportError:
    HAS_LLAMA = False
    Llava15ChatHandler = None
    Qwen25VLChatHandler = None
    print("[WARN] llama-cpp-python РЅРµ СѓСЃС‚Р°РЅРѕРІР»РµРЅ.")
    print("   РЈСЃС‚Р°РЅРѕРІРё: CMAKE_ARGS='-DLLAMA_METAL=on' pip3 install llama-cpp-python")


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  РљРѕРЅС„РёРі РґРІРёР¶РєР°
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
ENGINE_CONFIG = {
    # РїСѓС‚СЊ Рє GGUF С„Р°Р№Р»Сѓ
    "model_path":    "models/qwen2.5-7b-instruct-q4_k_m.gguf",
    # optional multimodal projection file for vision models
    "mmproj_path":   "",

    # СЃРєРѕР»СЊРєРѕ СЃР»РѕС‘РІ РІС‹РіСЂСѓР¶Р°С‚СЊ РЅР° GPU (Metal)
    # -1 = РІСЃС‘ РЅР° GPU, 0 = С‚РѕР»СЊРєРѕ CPU
    "n_gpu_layers":  -1,

    # РґР»РёРЅР° РєРѕРЅС‚РµРєСЃС‚Р° (С‚РѕРєРµРЅРѕРІ)
    "n_ctx":         2048,

    # С„РѕСЂРјР°С‚ С‡Р°С‚Р° РґР»СЏ llama.cpp (РЅР°РїСЂРёРјРµСЂ: "chatml", "qwen")
    "chat_format":   "chatml",

    # СЃРєРѕР»СЊРєРѕ РїРѕСЃР»РµРґРЅРёС… РѕР±РјРµРЅРѕРІ РїРѕРјРЅРёС‚СЊ РІ РґРёР°Р»РѕРіРµ
    "context_turns": 4,

    # СЃРёСЃС‚РµРјРЅС‹Р№ РїСЂРѕРјС‚ вЂ” РѕРїРёСЃС‹РІР°РµС‚ СЃС‚РёР»СЊ РѕР±С‰РµРЅРёСЏ
    "system_prompt": (
        "РўС‹ РѕР±С‰Р°РµС€СЊСЃСЏ РІ Telegram. "
        "РћС‚РІРµС‡Р°Р№ РєРѕСЂРѕС‚РєРѕ Рё РЅРµС„РѕСЂРјР°Р»СЊРЅРѕ, РєР°Рє РІ Р¶РёРІРѕРј С‡Р°С‚Рµ. "
        "Р‘РµР· Р»РёС€РЅРёС… РѕР±СЉСЏСЃРЅРµРЅРёР№, Р±РµР· РїСЂРёРІРµС‚СЃС‚РІРёР№ РєР°Р¶РґС‹Р№ СЂР°Р·. "
        "РџРёС€Рё РєР°Рє Р¶РёРІРѕР№ С‡РµР»РѕРІРµРє: РѕР±С‹С‡РЅРѕ 1-2 РєРѕСЂРѕС‚РєРёС… РїСЂРµРґР»РѕР¶РµРЅРёСЏ, РїРѕ СЃСѓС‚Рё Рё Р±РµР· РїР°С„РѕСЃР°. "
        "Р•СЃР»Рё СЃРѕРѕР±С‰РµРЅРёРµ РЅРµ С‚СЂРµР±СѓРµС‚ РѕС‚РІРµС‚Р°, РІРµСЂРЅРё С‚РѕР»СЊРєРѕ <skip>. "
        "Output only the final chat reply text. "
        "Never print Thinking Process, Analysis, Reasoning, steps, or internal notes."
    ),

    # РїР°РїРєР° РґР»СЏ СЃРѕС…СЂР°РЅРµРЅРёСЏ LoRA Р°РґР°РїС‚РµСЂР°
    "lora_path":     "lora_adapter",

    # С„Р°Р№Р» РґР»СЏ РЅР°РєРѕРїР»РµРЅРёСЏ РѕР±СѓС‡Р°СЋС‰РёС… РґР°РЅРЅС‹С…
    "style_data":    "style_data.jsonl",

    # Р°РІС‚РѕСЃРѕС…СЂР°РЅРµРЅРёРµ РєР°Р¶РґС‹Рµ N РґРёР°Р»РѕРіРѕРІ
    "autosave_every": 20,
}


def _gpu_layer_attempt_order(base_n_gpu_layers: int, model_size_gib: float) -> List[int]:
    """
    Build GPU-first fallback order for llama.cpp `n_gpu_layers`.
    Goal: keep as many layers on GPU as possible and spill the rest to RAM/CPU.
    """
    if base_n_gpu_layers == 0:
        return [0]

    if base_n_gpu_layers > 0:
        attempts = [base_n_gpu_layers]
        for ratio in (0.85, 0.70, 0.55, 0.40, 0.30, 0.20, 0.10):
            attempts.append(max(1, int(base_n_gpu_layers * ratio)))
        attempts.append(0)
    else:
        # Auto mode (-1): full offload first, then progressively lower partial offload.
        if model_size_gib <= 8:
            attempts = [-1, 64, 48, 32, 24, 16, 8, 4, 0]
        elif model_size_gib <= 16:
            attempts = [-1, 96, 80, 64, 48, 32, 24, 16, 8, 4, 0]
        else:
            attempts = [-1, 128, 112, 96, 80, 64, 48, 32, 24, 16, 8, 4, 0]

    ordered: List[int] = []
    seen: set[int] = set()
    for value in attempts:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _build_load_attempts(
    base_n_gpu_layers: int,
    base_n_ctx: int,
    model_size_gib: float,
) -> List[Tuple[int, int]]:
    gpu_candidates = _gpu_layer_attempt_order(base_n_gpu_layers, model_size_gib)

    ctx_candidates = [base_n_ctx]
    if base_n_ctx > 1536:
        ctx_candidates.append(1536)
    if base_n_ctx > 1024:
        ctx_candidates.append(1024)

    attempts: List[Tuple[int, int]] = []
    for n_ctx in ctx_candidates:
        for n_gpu_layers in gpu_candidates:
            attempts.append((n_gpu_layers, n_ctx))

    unique: List[Tuple[int, int]] = []
    seen: set[Tuple[int, int]] = set()
    for item in attempts:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def _build_chat_handler(model_path: str, mmproj_path: str) -> tuple[Any | None, str]:
    path = (mmproj_path or "").strip()
    if not path:
        return None, ""

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"mmproj С„Р°Р№Р» РЅРµ РЅР°Р№РґРµРЅ: {path}\n"
            f"РџСЂРѕРІРµСЂСЊ GGUF_MMPROJ_PATH РёР»Рё РїРѕР»РѕР¶Рё mmproj РІ models/"
        )

    model_name = Path(model_path).name.lower()
    if Qwen25VLChatHandler is not None and "qwen" in model_name and ("-vl" in model_name or "vision" in model_name):
        return Qwen25VLChatHandler(clip_model_path=path, verbose=False), "Qwen25VLChatHandler"

    if Llava15ChatHandler is not None:
        return Llava15ChatHandler(clip_model_path=path, verbose=False), "Llava15ChatHandler"

    return None, ""


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  РСЃС‚РѕСЂРёСЏ РґРёР°Р»РѕРіР° (РєРѕРЅС‚РµРєСЃС‚ РЅР° РїРѕР»СЊР·РѕРІР°С‚РµР»СЏ)
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
class DialogContext:
    def __init__(self, max_turns: int = 4):
        self.max_turns = max_turns
        self._history: dict[int, list[dict]] = {}  # user_id в†’ messages

    def add(self, user_id: int, role: str, text: str):
        if user_id not in self._history:
            self._history[user_id] = []
        self._history[user_id].append({"role": role, "content": text})
        # РѕСЃС‚Р°РІР»СЏРµРј С‚РѕР»СЊРєРѕ РїРѕСЃР»РµРґРЅРёРµ max_turns РѕР±РјРµРЅРѕРІ (Г—2 = user+assistant)
        if len(self._history[user_id]) > self.max_turns * 2:
            self._history[user_id] = self._history[user_id][-(self.max_turns * 2):]

    def get(self, user_id: int) -> list[dict]:
        return self._history.get(user_id, [])

    def reset(self, user_id: int = None):
        if user_id:
            self._history.pop(user_id, None)
        else:
            self._history.clear()


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  РћСЃРЅРѕРІРЅРѕР№ РґРІРёР¶РѕРє
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
class LLMEngine:
    def __init__(self, config: dict = None):
        self.cfg     = config or ENGINE_CONFIG
        self.context = DialogContext(self.cfg["context_turns"])
        self._buffer: list[dict] = []
        self._llm    = None
        self.last_thoughts: list[str] = []
        self.multimodal_enabled = False
        self._warned_media_fallback = False

        if not HAS_LLAMA:
            raise RuntimeError("llama-cpp-python РЅРµ СѓСЃС‚Р°РЅРѕРІР»РµРЅ!")

        model_path = self.cfg["model_path"]
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"GGUF С„Р°Р№Р» РЅРµ РЅР°Р№РґРµРЅ: {model_path}\n"
                f"РЎРєР°С‡Р°Р№ РјРѕРґРµР»СЊ Рё РїРѕР»РѕР¶Рё РІ РїР°РїРєСѓ models/"
            )

        print(f"[LLM] Р·Р°РіСЂСѓР¶Р°СЋ: {Path(model_path).name} ...")
        base_n_ctx = int(self.cfg.get("n_ctx", 2048))
        base_n_gpu_layers = int(self.cfg.get("n_gpu_layers", -1))
        chat_format = self.cfg.get("chat_format", "chatml")
        mmproj_path = str(self.cfg.get("mmproj_path", "") or "").strip()
        chat_handler, chat_handler_name = _build_chat_handler(model_path, mmproj_path)
        self.multimodal_enabled = chat_handler is not None
        if self.multimodal_enabled:
            print(f"[LLM] multimodal: enabled via {chat_handler_name} ({Path(mmproj_path).name})")
        elif mmproj_path:
            print("[LLM] multimodal: mmproj specified but chat handler is unavailable in this llama-cpp build")
        model_size_gib = os.path.getsize(model_path) / (1024 ** 3)

        attempts = _build_load_attempts(
            base_n_gpu_layers=base_n_gpu_layers,
            base_n_ctx=base_n_ctx,
            model_size_gib=model_size_gib,
        )
        print(
            f"[LLM] СЃС‚СЂР°С‚РµРіРёСЏ: GPU-first offload (С‡С‚Рѕ РЅРµ РІР»РµР·РµС‚ вЂ” РІ RAM/CPU). "
            f"РџРѕРїС‹С‚РѕРє: {len(attempts)}"
        )

        tried: set[tuple[int, int]] = set()
        last_error: Exception | None = None

        for idx, (n_gpu_layers, n_ctx) in enumerate(attempts, start=1):
            key = (n_gpu_layers, n_ctx)
            if key in tried:
                continue
            tried.add(key)
            print(
                f"[LLM] РїРѕРїС‹С‚РєР° {idx}/{len(attempts)}: n_gpu_layers={n_gpu_layers}, n_ctx={n_ctx}"
            )
            try:
                load_kwargs: dict[str, Any] = {
                    "model_path": model_path,
                    "n_ctx": n_ctx,
                    "n_gpu_layers": n_gpu_layers,
                    "verbose": False,
                }
                if self.multimodal_enabled:
                    load_kwargs["chat_handler"] = chat_handler
                else:
                    load_kwargs["chat_format"] = chat_format
                self._llm = Llama(**load_kwargs)
                self.cfg["n_gpu_layers"] = n_gpu_layers
                self.cfg["n_ctx"] = n_ctx
                if key != (base_n_gpu_layers, base_n_ctx):
                    print(
                        f"[LLM] fallback: n_gpu_layers={n_gpu_layers}, n_ctx={n_ctx}"
                    )
                if n_gpu_layers == 0:
                    print("[LLM] СЂРµР¶РёРј: CPU-only (РІСЃСЏ РјРѕРґРµР»СЊ РІ RAM/CPU)")
                elif n_gpu_layers == -1:
                    print("[LLM] СЂРµР¶РёРј: full GPU offload (РµСЃР»Рё С…РІР°С‚Р°РµС‚ VRAM)")
                else:
                    print(
                        f"[LLM] СЂРµР¶РёРј: hybrid offload ({n_gpu_layers} СЃР»РѕС‘РІ РЅР° GPU, РѕСЃС‚Р°Р»СЊРЅРѕРµ РІ RAM/CPU)"
                    )
                print("[LLM] РјРѕРґРµР»СЊ Р·Р°РіСЂСѓР¶РµРЅР°")
                break
            except Exception as exc:
                last_error = exc
                print(
                    f"[LLM] Р·Р°РіСЂСѓР·РєР° РЅРµ СѓРґР°Р»Р°СЃСЊ (n_gpu_layers={n_gpu_layers}, n_ctx={n_ctx}): {exc}"
                )
        else:
            raise RuntimeError(
                "РќРµ СѓРґР°Р»РѕСЃСЊ Р·Р°РіСЂСѓР·РёС‚СЊ GGUF РјРѕРґРµР»СЊ. "
                "РџСЂРѕРІРµСЂСЊ СЃРѕРІРјРµСЃС‚РёРјРѕСЃС‚СЊ С„РѕСЂРјР°С‚Р° Рё РѕР±СЉС‘Рј РїР°РјСЏС‚Рё. "
                "Р”Р»СЏ Р±РѕР»СЊС€РёС… Q8/F16 РјРѕРґРµР»РµР№ Р»СѓС‡С€Рµ РёСЃРїРѕР»СЊР·РѕРІР°С‚СЊ TurboQuant/Q4 РёР»Рё n_gpu_layers=0."
            ) from last_error

    # в”Ђв”Ђ РіРµРЅРµСЂР°С†РёСЏ в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
    def _run_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        top_k: int,
        top_p: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        return self._llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=["<|im_end|>", "<|endoftext|>", "\n\n\n"],
        )

    @staticmethod
    def _build_context_user_text(
        user_text: str,
        media_notes: str,
        media_images: list[dict[str, str]],
    ) -> str:
        parts: list[str] = []
        clean_text = (user_text or "").strip()
        clean_notes = (media_notes or "").strip()

        if clean_text:
            parts.append(clean_text)
        if media_images:
            parts.append(f"[media images: {len(media_images)}]")
        if clean_notes:
            parts.append(clean_notes)

        return "\n\n".join(parts).strip()

    @staticmethod
    def _build_user_content(
        user_text: str,
        media_notes: str,
        media_images: list[dict[str, str]],
    ) -> str | list[dict[str, Any]]:
        clean_text = (user_text or "").strip()
        clean_notes = (media_notes or "").strip()

        if not media_images:
            return "\n\n".join([part for part in [clean_text, clean_notes] if part]).strip()

        content: list[dict[str, Any]] = []
        if clean_text:
            content.append({"type": "text", "text": clean_text})

        for item in media_images:
            url = (item or {}).get("url", "").strip()
            if not url:
                continue
            content.append({"type": "image_url", "image_url": {"url": url}})

        if clean_notes:
            content.append({"type": "text", "text": clean_notes})

        if not content:
            return clean_text
        return content

    # в”Ђв”Ђ РіРµРЅРµСЂР°С†РёСЏ в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
    def generate(
        self,
        user_text: str,
        user_id: int = 0,
        conversation_id: int | None = None,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.92,
        max_tokens: int = 150,
        media_images: list[dict[str, str]] | None = None,
        media_notes: str = "",
        context_user_text: str | None = None,
    ) -> str:
        ctx_id = int(conversation_id) if conversation_id is not None else int(user_id)
        images = list(media_images or [])
        can_use_multimodal = bool(images) and self.multimodal_enabled
        messages = [
            {"role": "system", "content": self.cfg["system_prompt"]}
        ]

        # РґРѕР±Р°РІР»СЏРµРј РёСЃС‚РѕСЂРёСЋ РґРёР°Р»РѕРіР°
        messages.extend(self.context.get(ctx_id))

        # РґРѕР±Р°РІР»СЏРµРј С‚РµРєСѓС‰РёР№ РІРѕРїСЂРѕСЃ
        if can_use_multimodal:
            user_content = self._build_user_content(
                user_text=user_text,
                media_notes=media_notes,
                media_images=images,
            )
        else:
            user_content = self._build_context_user_text(
                user_text=user_text,
                media_notes=media_notes,
                media_images=images,
            )
            if images and not self._warned_media_fallback:
                print("[LLM] media received but multimodal is disabled; fallback to text-only media notes")
                self._warned_media_fallback = True
        messages.append({"role": "user", "content": user_content})

        reply = "<skip>"
        try:
            response = self._run_chat_completion(
                messages=messages,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            reply = response["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if can_use_multimodal:
                print(f"[LLM] multimodal generate failed, fallback to text-only: {e}")
                fallback_messages = list(messages[:-1])
                fallback_text = self._build_context_user_text(
                    user_text=user_text,
                    media_notes=media_notes,
                    media_images=images,
                )
                fallback_messages.append({"role": "user", "content": fallback_text})
                try:
                    response = self._run_chat_completion(
                        messages=fallback_messages,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        max_tokens=max_tokens,
                    )
                    reply = response["choices"][0]["message"]["content"].strip()
                except Exception as inner_e:
                    print(f"[LLM] РѕС€РёР±РєР° РіРµРЅРµСЂР°С†РёРё: {inner_e}")
                    reply = "<skip>"
            else:
                print(f"[LLM] РѕС€РёР±РєР° РіРµРЅРµСЂР°С†РёРё: {e}")
                reply = "<skip>"

        if not reply:
            reply = "<skip>"

        # СЃРѕС…СЂР°РЅСЏРµРј РІ РєРѕРЅС‚РµРєСЃС‚
        thoughts, reply = split_reasoning_blocks(reply)
        self.last_thoughts = thoughts
        if not reply:
            reply = "<skip>"

        history_user_text = (
            context_user_text
            if context_user_text is not None
            else self._build_context_user_text(
                user_text=user_text,
                media_notes=media_notes,
                media_images=images,
            )
        )
        self.context.add(ctx_id, "user", history_user_text)
        if reply != "<skip>":
            self.context.add(ctx_id, "assistant", reply)

        return reply
    # в”Ђв”Ђ СЃР±РѕСЂ РґР°РЅРЅС‹С… РґР»СЏ РґРѕРѕР±СѓС‡РµРЅРёСЏ в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
    def collect(self, user_msg: str, bot_reply: str):
        _, bot_reply = split_reasoning_blocks(bot_reply)
        self._buffer.append({"user": user_msg, "bot": bot_reply})
        if len(self._buffer) >= self.cfg["autosave_every"]:
            self._flush_buffer()

    def _flush_buffer(self):
        if not self._buffer:
            return
        path = self.cfg["style_data"]
        with open(path, "a", encoding="utf-8") as f:
            for item in self._buffer:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[LLM] СЃРѕС…СЂР°РЅРµРЅРѕ {len(self._buffer)} РґРёР°Р»РѕРіРѕРІ -> {path}")
        self._buffer.clear()

    def flush(self):
        """РџСЂРёРЅСѓРґРёС‚РµР»СЊРЅРѕ СЃРѕС…СЂР°РЅРёС‚СЊ Р±СѓС„РµСЂ."""
        self._flush_buffer()

    # в”Ђв”Ђ СЃРјРµРЅР° СЃРёСЃС‚РµРјРЅРѕРіРѕ РїСЂРѕРјС‚Р° в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
    def set_style(self, prompt: str):
        self.cfg["system_prompt"] = prompt
        print(f"[LLM] СЃРёСЃС‚РµРјРЅС‹Р№ РїСЂРѕРјС‚ РѕР±РЅРѕРІР»С‘РЅ")

    # в”Ђв”Ђ СЃС‚Р°С‚РёСЃС‚РёРєР° в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
    def stats(self) -> dict:
        style_count = 0
        if os.path.exists(self.cfg["style_data"]):
            with open(self.cfg["style_data"]) as f:
                style_count = sum(1 for _ in f)
        return {
            "model":       Path(self.cfg["model_path"]).name,
            "style_pairs": style_count,
            "buffer":      len(self._buffer),
        }
