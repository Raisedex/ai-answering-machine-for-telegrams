"""
Telegram userbot вЂ” РіР»Р°РІРЅС‹Р№ РјРѕРґСѓР»СЊ.
РџРѕРґРґРµСЂР¶РёРІР°РµС‚ РґРІР° СЂРµР¶РёРјР°:
  GGUF    вЂ” СѓРјРЅР°СЏ РјРѕРґРµР»СЊ (Qwen/Mistral/Llama) + LoRA СЃС‚РёР»СЊ
  MiniGPT вЂ” СЃРІРѕСЏ Р»С‘РіРєР°СЏ РјРѕРґРµР»СЊ РѕР±СѓС‡РµРЅРЅР°СЏ СЃ РЅСѓР»СЏ

Р—Р°РїСѓСЃРє:
  python3 bot.py           вЂ” Р°РІС‚РѕРІС‹Р±РѕСЂ СЂРµР¶РёРјР°
  python3 bot.py --mode gguf --model models/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf
  python3 bot.py --gguf    вЂ” РїСЂРёРЅСѓРґРёС‚РµР»СЊРЅРѕ GGUF
  python3 bot.py --minigpt вЂ” РїСЂРёРЅСѓРґРёС‚РµР»СЊРЅРѕ MiniGPT

РљРѕРјР°РЅРґС‹ РІ Telegram (РѕС‚РїСЂР°РІСЊ СЃР°Рј СЃРµР±Рµ):
  !stats   вЂ” СЃС‚Р°С‚РёСЃС‚РёРєР°
  !pause   вЂ” РїСЂРёРѕСЃС‚Р°РЅРѕРІРёС‚СЊ РѕС‚РІРµС‚С‹
  !resume  вЂ” РІРѕР·РѕР±РЅРѕРІРёС‚СЊ РѕС‚РІРµС‚С‹
  !retrain вЂ” РґРѕРѕР±СѓС‡РёС‚СЊ (MiniGPT) РёР»Рё LoRA (GGUF)
  !wait 5  вЂ” РїР°СѓР·Р° РїРµСЂРµРґ РѕС‚РІРµС‚РѕРј 5 СЃРµРє
"""

import asyncio
import base64
import os
import random
import sys
import argparse
import re
import subprocess
from dataclasses import dataclass
from glob import glob
from pathlib import Path

from telethon import TelegramClient, events
from telethon.tl.types import User

from config import (
    API_ID, API_HASH, PHONE, SESSION_NAME, validate_telegram_config, MODEL_PATH,
    MODEL_BACKEND, GGUF_MODEL_PATH, GGUF_MMPROJ_PATH, GGUF_N_CTX, GGUF_CONTEXT_TURNS, ENABLE_TURBOQUANT,
    REPLY_IN_PRIVATE, REPLY_IN_GROUPS,
    REPLY_DELAY_SEC, ONLINE_LEARN, ONLINE_EVERY,
    MAX_NEW_TOKENS, TEMPERATURE, TOP_K, TOP_P,
)
from logger    import ActivityLogger
from quant_utils import (
    apply_minigpt_turboquant,
    ensure_turboquant_gguf,
    is_heavy_gguf,
    is_turboquantized_model,
    pick_preferred_gguf,
)
from reply_utils import split_reasoning_blocks
from whitelist import wl

# Keep console output robust on Windows terminals with legacy encodings.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_terminal_only_stream = None
_terminal_only_stream_ready = False


def _get_terminal_only_stream():
    global _terminal_only_stream
    global _terminal_only_stream_ready

    if _terminal_only_stream_ready:
        return _terminal_only_stream

    _terminal_only_stream_ready = True
    if os.name == "nt":
        try:
            _terminal_only_stream = open(
                "CONOUT$",
                "w",
                encoding="utf-8",
                errors="replace",
                buffering=1,
            )
        except OSError:
            _terminal_only_stream = None

    return _terminal_only_stream


def _terminal_only_print(text: str) -> None:
    stream = _get_terminal_only_stream()
    if stream is not None:
        print(text, file=stream, flush=True)
        return

    if getattr(sys.stdout, "isatty", lambda: False)():
        print(text, flush=True)


def _clean_display_name(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _display_sender_name(sender) -> str:
    sender_id = getattr(sender, "id", None)
    if sender_id is not None:
        cfg = wl.get(int(sender_id))
        saved_name = _clean_display_name(getattr(cfg, "name", None))
        if saved_name and saved_name.lower() != "unknown":
            return saved_name

    username = _clean_display_name(getattr(sender, "username", None))
    if username:
        return f"@{username.lstrip('@')}"

    name_parts = [
        _clean_display_name(getattr(sender, "first_name", None)),
        _clean_display_name(getattr(sender, "last_name", None)),
    ]
    full_name = " ".join(part for part in name_parts if part)
    if full_name:
        return full_name

    title = _clean_display_name(getattr(sender, "title", None))
    if title:
        return title

    return str(sender_id if sender_id is not None else "unknown")


def _display_chat_name(chat, sender_name: str) -> str:
    title = _clean_display_name(getattr(chat, "title", None))
    if title:
        return title

    username = _clean_display_name(getattr(chat, "username", None))
    if username:
        return f"@{username.lstrip('@')}"

    if isinstance(chat, User):
        return f"чат с {sender_name}"

    chat_id = getattr(chat, "id", None)
    return sender_name if sender_name != "unknown" else f"чат {chat_id or 'unknown'}"


def _print_model_thoughts(sender_name: str, thoughts: list[str]) -> None:
    if not thoughts:
        return

    lines = [f"[Think] [{sender_name}]"]
    for idx, thought in enumerate(thoughts, start=1):
        lines.append(f"--- think {idx} ---")
        lines.append(thought)
    _terminal_only_print("\n".join(lines) + "\n")


def _should_send_as_reply(event) -> bool:
    if not getattr(event, "is_group", False):
        return False

    message = event.message
    return bool(getattr(message, "reply_to", None) or getattr(message, "mentioned", False))


_SKIP_REPLY_RE = re.compile(
    r"^\s*(?:<\s*skip\s*>|\[\s*skip\s*\]|skip|<\s*no[-_\s]*reply\s*>|noreply)\s*$",
    re.IGNORECASE,
)


def _is_skip_reply(text: str) -> bool:
    return bool(_SKIP_REPLY_RE.match((text or "").strip()))

@dataclass(slots=True)
class MediaRef:
    chat_id: int
    message_id: int
    user_id: int
    kind: str
    mime_type: str = ""
    file_name: str = ""
    caption: str = ""


@dataclass(slots=True)
class PreparedMediaPayload:
    visual_images: list[dict[str, str]]
    notes_text: str


_VISUAL_MEDIA_KINDS = {"photo", "sticker", "video", "video_note", "document_image"}


def _extract_media_refs(event, sender_id: int) -> list[MediaRef]:
    msg = event.message
    if not getattr(msg, "media", None):
        return []

    media_kind: str | None = None
    file_obj = getattr(msg, "file", None)
    mime_type = (getattr(file_obj, "mime_type", "") or "").strip()
    file_name = (getattr(file_obj, "name", "") or "").strip()
    caption = (msg.text or "").strip()

    if getattr(msg, "photo", None):
        media_kind = "photo"
        if not mime_type:
            mime_type = "image/jpeg"
    elif getattr(msg, "sticker", None):
        media_kind = "sticker"
    elif getattr(msg, "video_note", None):
        media_kind = "video_note"
    elif getattr(msg, "video", None):
        media_kind = "video"
    elif getattr(msg, "voice", None):
        media_kind = "voice"
    elif getattr(msg, "audio", None):
        media_kind = "audio"
    elif getattr(msg, "document", None):
        if mime_type.lower().startswith("image/"):
            media_kind = "document_image"
        else:
            media_kind = "document"

    if not media_kind:
        return []

    chat_id = int(event.chat_id or 0)
    message_id = int(getattr(msg, "id", 0) or 0)
    if not chat_id or not message_id:
        return []

    return [
        MediaRef(
            chat_id=chat_id,
            message_id=message_id,
            user_id=int(sender_id),
            kind=media_kind,
            mime_type=mime_type,
            file_name=file_name,
            caption=caption,
        )
    ]


def _media_refs_marker(refs: list[MediaRef]) -> str:
    if not refs:
        return ""
    labels = [f"{ref.kind}#{ref.message_id}" for ref in refs]
    return "[media: " + ", ".join(labels) + "]"


def _compose_context_user_text(base_text: str, media_notes: str, image_count: int) -> str:
    parts: list[str] = []
    clean_base = (base_text or "").strip()
    clean_notes = (media_notes or "").strip()
    if clean_base:
        parts.append(clean_base)
    if image_count > 0:
        parts.append(f"[media images attached: {image_count}]")
    if clean_notes:
        parts.append(clean_notes)
    return "\n\n".join(parts).strip()


class InMemoryMediaContext:
    def __init__(
        self,
        *,
        max_refs_per_user: int = 4,
        max_visual_per_prompt: int = 2,
        max_bytes_per_media: int = 4 * 1024 * 1024,
        max_video_bytes: int = 64 * 1024 * 1024,
        max_video_frames: int = 4,
        video_decode_timeout_sec: int = 20,
    ):
        self.max_refs_per_user = max(1, int(max_refs_per_user))
        self.max_visual_per_prompt = max(1, int(max_visual_per_prompt))
        self.max_bytes_per_media = max(128 * 1024, int(max_bytes_per_media))
        self.max_video_bytes = max(1024 * 1024, int(max_video_bytes))
        self.max_video_frames = max(1, int(max_video_frames))
        self.video_decode_timeout_sec = max(3, int(video_decode_timeout_sec))
        self._pending: dict[tuple[int, int], list[MediaRef]] = {}
        self._history: dict[int, list[MediaRef]] = {}

    @staticmethod
    def _ref_key(ref: MediaRef) -> tuple[int, int]:
        return (int(ref.chat_id), int(ref.message_id))

    def add_pending(self, conversation_key: tuple[int, int], refs: list[MediaRef]) -> None:
        if not refs:
            return
        self._pending.setdefault(conversation_key, []).extend(refs)

    def pop_pending(self, conversation_key: tuple[int, int]) -> list[MediaRef]:
        return self._pending.pop(conversation_key, [])

    def _remember_and_get_recent(self, user_id: int, current_refs: list[MediaRef]) -> list[MediaRef]:
        history = list(self._history.get(user_id, []))
        seen = {self._ref_key(ref) for ref in history}

        for ref in current_refs:
            key = self._ref_key(ref)
            if key in seen:
                history = [item for item in history if self._ref_key(item) != key]
            history.append(ref)
            seen.add(key)

        if len(history) > self.max_refs_per_user:
            history = history[-self.max_refs_per_user :]

        self._history[user_id] = history
        return list(history)

    @staticmethod
    async def _download_media_bytes(message, thumb: int | None = None) -> bytes | None:
        kwargs = {"file": bytes}
        if thumb is not None:
            kwargs["thumb"] = thumb
        try:
            raw = await message.download_media(**kwargs)
        except Exception:
            return None

        if isinstance(raw, bytes):
            return raw
        if isinstance(raw, bytearray):
            return bytes(raw)
        return None

    async def _load_visual_bytes(self, message, ref: MediaRef) -> tuple[bytes | None, str, str]:
        if ref.kind == "sticker":
            thumb = await self._download_media_bytes(message, thumb=-1)
            if thumb:
                return thumb, "image/jpeg", "thumb"

        raw = await self._download_media_bytes(message)
        if not raw:
            return None, "", ""

        mime = (ref.mime_type or "").strip().lower()
        if not mime:
            mime = "image/jpeg"
        if not mime.startswith("image/"):
            return None, "", ""
        return raw, mime, "full"

    @staticmethod
    def _split_mjpeg_stream(payload: bytes) -> list[bytes]:
        frames: list[bytes] = []
        pos = 0
        while True:
            start = payload.find(b"\xff\xd8", pos)
            if start < 0:
                break
            end = payload.find(b"\xff\xd9", start + 2)
            if end < 0:
                break
            end += 2
            frames.append(payload[start:end])
            pos = end
        return frames

    def _extract_video_frames_sync(self, video_bytes: bytes) -> list[bytes]:
        try:
            import imageio_ffmpeg  # type: ignore
        except Exception:
            return []

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "fps=1,scale=640:-2",
            "-frames:v",
            str(self.max_video_frames),
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "4",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=video_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.video_decode_timeout_sec,
                check=False,
            )
        except Exception:
            return []

        if proc.returncode != 0 or not proc.stdout:
            return []
        return self._split_mjpeg_stream(proc.stdout)[: self.max_video_frames]

    async def _load_video_frames(self, message, ref: MediaRef) -> tuple[list[bytes], list[str]]:
        notes: list[str] = []
        raw = await self._download_media_bytes(message)
        if not raw:
            notes.append(f"[media {ref.message_id}] {ref.kind}: video RAM download failed")
            return [], notes

        raw_size_mb = len(raw) / (1024 * 1024)
        if len(raw) > self.max_video_bytes:
            notes.append(
                f"[media {ref.message_id}] {ref.kind}: skipped ({raw_size_mb:.1f} MB > {self.max_video_bytes // (1024 * 1024)} MB RAM cap)"
            )
            return [], notes

        notes.append(f"[media {ref.message_id}] {ref.kind}: downloaded to RAM ({raw_size_mb:.1f} MB)")
        frames = await asyncio.to_thread(self._extract_video_frames_sync, raw)
        if frames:
            notes.append(f"[media {ref.message_id}] {ref.kind}: extracted {len(frames)} RAM frame(s)")
            return frames, notes

        thumb = await self._download_media_bytes(message, thumb=-1)
        if thumb:
            notes.append(f"[media {ref.message_id}] {ref.kind}: frame decode failed, using preview frame")
            return [thumb], notes

        notes.append(f"[media {ref.message_id}] {ref.kind}: frame decode failed")
        return [], notes

    @staticmethod
    def _to_data_uri(payload: bytes, mime_type: str) -> str:
        encoded = base64.b64encode(payload).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    async def prepare_prompt_media(
        self,
        client: TelegramClient,
        user_id: int,
        conversation_key: tuple[int, int],
    ) -> PreparedMediaPayload:
        current_refs = self.pop_pending(conversation_key)
        refs = self._remember_and_get_recent(user_id, current_refs)
        if not refs:
            return PreparedMediaPayload(visual_images=[], notes_text="")

        visual_images: list[dict[str, str]] = []
        notes: list[str] = []

        for ref in refs:
            try:
                message = await client.get_messages(ref.chat_id, ids=ref.message_id)
            except Exception as e:
                notes.append(f"[media {ref.message_id}] reload failed: {e}")
                continue

            if message is None:
                notes.append(f"[media {ref.message_id}] not found")
                continue

            if ref.kind in {"video", "video_note"}:
                frames, frame_notes = await self._load_video_frames(message, ref)
                notes.extend(frame_notes)
                for frame_index, frame in enumerate(frames, start=1):
                    if len(visual_images) >= self.max_visual_per_prompt:
                        notes.append(f"[media {ref.message_id}] {ref.kind}: deferred (prompt image limit)")
                        break
                    if len(frame) > self.max_bytes_per_media:
                        notes.append(
                            f"[media {ref.message_id}] {ref.kind}: frame {frame_index} skipped (>{self.max_bytes_per_media // (1024 * 1024)} MB RAM cap)"
                        )
                        continue
                    visual_images.append(
                        {
                            "url": self._to_data_uri(frame, "image/jpeg"),
                            "kind": ref.kind,
                            "message_id": str(ref.message_id),
                            "frame": str(frame_index),
                        }
                    )
            elif ref.kind in _VISUAL_MEDIA_KINDS:
                payload, mime_type, source = await self._load_visual_bytes(message, ref)
                if not payload:
                    notes.append(f"[media {ref.message_id}] {ref.kind}: visual load unavailable")
                    continue
                if len(payload) > self.max_bytes_per_media:
                    notes.append(
                        f"[media {ref.message_id}] {ref.kind}: skipped (>{self.max_bytes_per_media // (1024 * 1024)} MB RAM cap)"
                    )
                    continue
                if len(visual_images) >= self.max_visual_per_prompt:
                    notes.append(f"[media {ref.message_id}] {ref.kind}: deferred (prompt image limit)")
                    continue

                visual_images.append(
                    {
                        "url": self._to_data_uri(payload, mime_type),
                        "kind": ref.kind,
                        "message_id": str(ref.message_id),
                    }
                )
                if source == "thumb":
                    notes.append(f"[media {ref.message_id}] {ref.kind}: analyzed via preview frame")
            elif ref.kind in {"voice", "audio"}:
                notes.append(f"[media {ref.message_id}] {ref.kind}: speech-to-text not configured")
            else:
                meta = ref.file_name or ref.mime_type or "binary"
                notes.append(f"[media {ref.message_id}] {ref.kind}: {meta}")

        notes_text = "\n".join(notes[:8]).strip()
        return PreparedMediaPayload(
            visual_images=visual_images,
            notes_text=notes_text,
        )

# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  РђРІС‚РѕРѕРїСЂРµРґРµР»РµРЅРёРµ Рё Р·Р°РіСЂСѓР·РєР° РґРІРёР¶РєР°
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
def _has_llama_cpp() -> bool:
    try:
        from llama_cpp import Llama  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def _pick_minigpt_class():
    import model as model_module

    if hasattr(model_module, "MiniGPT"):
        return model_module.MiniGPT
    if hasattr(model_module, "РґР¶Р°СЂРІРёСЃ"):
        return getattr(model_module, "РґР¶Р°СЂРІРёСЃ")

    raise RuntimeError(
        "РќРµ РЅР°Р№РґРµРЅ РєР»Р°СЃСЃ MiniGPT (РѕР¶РёРґР°Р»СЃСЏ MiniGPT РёР»Рё 'РґР¶Р°СЂРІРёСЃ' РІ model.py)."
    )


def _resolve_gguf_path(model_hint: str | None = None) -> str | None:
    gguf_files = sorted(glob("models/*.gguf"))

    if model_hint:
        hint = model_hint.strip()
        candidates = [hint]
        if not os.path.isabs(hint):
            candidates.append(os.path.join("models", hint))

        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    if GGUF_MODEL_PATH:
        cfg_path = _resolve_gguf_path(GGUF_MODEL_PATH)
        if cfg_path:
            return cfg_path
        print(f"[Bot] РїСЂРµРґСѓРїСЂРµР¶РґРµРЅРёРµ: GGUF_MODEL_PATH РЅРµ РЅР°Р№РґРµРЅ: {GGUF_MODEL_PATH}")

    return pick_preferred_gguf(gguf_files, turboquant_enabled=ENABLE_TURBOQUANT)


def _resolve_mmproj_path(
    mmproj_hint: str | None = None,
    *,
    model_path: str | None = None,
) -> str | None:
    def _resolve_hint(hint: str) -> str | None:
        value = hint.strip()
        if not value:
            return None
        candidates = [value]
        if not os.path.isabs(value):
            candidates.append(os.path.join("models", value))
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    if mmproj_hint:
        return _resolve_hint(mmproj_hint)

    model_dir = Path(model_path).resolve().parent if model_path else Path("models").resolve()
    if not model_dir.exists():
        return None

    discovered: list[Path] = []
    for pattern in ("*mmproj*.gguf", "*mmproj*.bin", "*mmproj*"):
        discovered.extend(p for p in model_dir.glob(pattern) if p.is_file())

    if not discovered:
        return None

    # Deduplicate while preserving deterministic order.
    unique: list[Path] = []
    seen: set[str] = set()
    for item in sorted(discovered):
        key = str(item).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)

    if not model_path:
        return str(unique[0])

    model_stem = Path(model_path).stem.lower()
    model_tokens = {token for token in re.split(r"[^a-z0-9]+", model_stem) if len(token) >= 3}

    def _score(path: Path) -> tuple[int, int, str]:
        stem = path.stem.lower()
        tokens = {token for token in re.split(r"[^a-z0-9]+", stem) if len(token) >= 3}
        token_overlap = len(model_tokens & tokens)

        score = token_overlap * 10
        if model_stem and model_stem in stem:
            score += 100
        if "qwen" in model_tokens and "qwen" in tokens:
            score += 25
        if "llava" in model_tokens and "llava" in tokens:
            score += 25
        return (score, token_overlap, str(path))

    best = max(unique, key=_score)
    return str(best)


def load_engine(force: str = "auto", model_hint: str | None = None):
    """
    Р’РѕР·РІСЂР°С‰Р°РµС‚ (mode, engine_or_model, tok_or_None)
    mode = "gguf" | "minigpt"
    """
    requested_mode = force if force in {"auto", "gguf", "minigpt"} else "auto"
    use_gguf = False

    hinted_gguf_path = None
    if model_hint:
        hinted_gguf_path = _resolve_gguf_path(model_hint)
        if not hinted_gguf_path:
            print(f"вќЊ GGUF С„Р°Р№Р» РїРѕ --model РЅРµ РЅР°Р№РґРµРЅ: {model_hint}")
            if requested_mode == "gguf":
                sys.exit(1)

    if requested_mode == "gguf":
        use_gguf = True
    elif requested_mode == "minigpt":
        use_gguf = False
    else:
        # Р°РІС‚Рѕ: GGUF РµСЃР»Рё РµСЃС‚СЊ С„Р°Р№Р» Рё Р±РёР±Р»РёРѕС‚РµРєР°
        auto_path = hinted_gguf_path or _resolve_gguf_path()
        if auto_path:
            if _has_llama_cpp():
                use_gguf = True
                print(f"[Bot] Р°РІС‚Рѕ-СЂРµР¶РёРј: GGUF ({Path(auto_path).name})")
            else:
                print("[Bot] Р°РІС‚Рѕ-СЂРµР¶РёРј: MiniGPT (llama-cpp РЅРµ СѓСЃС‚Р°РЅРѕРІР»РµРЅ)")
        else:
            print("[Bot] Р°РІС‚Рѕ-СЂРµР¶РёРј: MiniGPT (РЅРµС‚ GGUF С„Р°Р№Р»РѕРІ РІ models/)")

    if use_gguf:
        from llm_engine import LLMEngine, ENGINE_CONFIG
        gguf_path = hinted_gguf_path or _resolve_gguf_path()
        if not gguf_path:
            print("вќЊ РќРµС‚ GGUF С„Р°Р№Р»РѕРІ РІ РїР°РїРєРµ models/ Рё РЅРµ СѓРєР°Р·Р°РЅ РІР°Р»РёРґРЅС‹Р№ --model")
            sys.exit(1)
        if ENABLE_TURBOQUANT:
            print("[Bot] [TurboQuant] РІРєР»СЋС‡РµРЅ Р°РІС‚РѕРІС‹Р±РѕСЂ Р±РѕР»РµРµ Р»С‘РіРєРѕРіРѕ GGUF-РєРІР°РЅС‚Р°.")
            if is_heavy_gguf(gguf_path):
                print("[Bot] [TurboQuant] РІ models/ РЅРµС‚ Р»С‘РіРєРѕРіРѕ РєРІР°РЅС‚Р°. Р”Р»СЏ СЃР»Р°Р±РѕРіРѕ РџРљ Р»СѓС‡С€Рµ Q4/Q3/IQ.")
            print("[Bot] [TurboQuant] РїСЂРѕРІРµСЂСЏСЋ/СЃРѕР·РґР°СЋ TurboQuant-РІРµСЂСЃРёСЋ GGUF (TQ2_0)...")
            gguf_path, tq_msg = ensure_turboquant_gguf(gguf_path, prefer="tq2_0")
            print(tq_msg)
        gguf_n_ctx = max(256, int(GGUF_N_CTX))
        gguf_context_turns = max(1, int(GGUF_CONTEXT_TURNS))
        mmproj_hint = (GGUF_MMPROJ_PATH or "").strip()
        mmproj_path = _resolve_mmproj_path(mmproj_hint or None, model_path=gguf_path)
        if mmproj_hint and not mmproj_path:
            print(f"[Bot] РїСЂРµРґСѓРїСЂРµР¶РґРµРЅРёРµ: GGUF_MMPROJ_PATH РЅРµ РЅР°Р№РґРµРЅ: {mmproj_hint}")
        print(f"[Bot] GGUF РјРѕРґРµР»СЊ: {gguf_path}")
        if mmproj_path:
            print(f"[Bot] GGUF vision mmproj: {mmproj_path}")
        else:
            print("[Bot] GGUF vision: disabled (mmproj not found)")
        print(f"[Bot] GGUF context: n_ctx={gguf_n_ctx}, turns={gguf_context_turns}")
        engine = LLMEngine(
            {
                **ENGINE_CONFIG,
                "model_path": gguf_path,
                "mmproj_path": mmproj_path or "",
                "n_ctx": gguf_n_ctx,
                "context_turns": gguf_context_turns,
            }
        )
        return "gguf", engine, None

    else:
        from tokenizer import Tokenizer
        if not os.path.exists("tokenizer.json") or not os.path.exists(MODEL_PATH):
            print("вќЊ model.pt / tokenizer.json РЅРµ РЅР°Р№РґРµРЅС‹!")
            print("   Р—Р°РїСѓСЃС‚Рё СЃРЅР°С‡Р°Р»Р°: python3 train.py")
            sys.exit(1)
        tok = Tokenizer()
        tok.load("tokenizer.json")
        minigpt_cls = _pick_minigpt_class()
        model = minigpt_cls(vocab_size=len(tok))
        model.load(MODEL_PATH)
        model.eval()
        if ENABLE_TURBOQUANT:
            model, quant_msg = apply_minigpt_turboquant(model)
            print(quant_msg)
        print(f"[Bot] MiniGPT РјРѕРґРµР»СЊ: {MODEL_PATH}")
        return "minigpt", model, tok


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  Р“РµРЅРµСЂР°С†РёСЏ РѕС‚РІРµС‚Р° (РµРґРёРЅС‹Р№ РёРЅС‚РµСЂС„РµР№СЃ)
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
def _legacy_generate_reply(mode, engine_or_model, tok, user_text: str, user_id: int) -> str:
    params = wl.get_gen_params(user_id)

    if mode == "gguf":
        reply = engine_or_model.generate(
            user_text=user_text,
            user_id=user_id,
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            max_tokens=params["max_tokens"],
        )
    else:
        bos  = tok.vocab["<BOS>"]
        user = tok.vocab["<USER>"]
        sep  = tok.vocab["<SEP>"]
        bot  = tok.vocab["<BOT>"]
        prompt = [bos, user] + tok.encode(user_text) + [sep, bot]
        gen_ids = engine_or_model.generate(
            prompt_ids=prompt,
            max_new=params["max_tokens"],
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            eos_id=tok.vocab["<EOS>"],
        )
        reply = tok.decode(gen_ids).strip()

    if _is_skip_reply(reply):
        return ""
    if not reply:
        return ""

    reply = wl.process_reply(user_id, reply)
    return reply


def generate_reply(
    mode,
    engine_or_model,
    tok,
    user_text: str,
    user_id: int,
    conversation_id: int | None = None,
    media_images: list[dict[str, str]] | None = None,
    media_notes: str = "",
    context_user_text: str | None = None,
) -> tuple[str, list[str]]:
    params = wl.get_gen_params(user_id)
    thoughts: list[str] = []
    media_images = list(media_images or [])
    effective_context_text = (
        context_user_text
        if context_user_text is not None
        else _compose_context_user_text(user_text, media_notes, len(media_images))
    )

    if mode == "gguf":
        reply = engine_or_model.generate(
            user_text=user_text,
            user_id=user_id,
            conversation_id=conversation_id,
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            max_tokens=params["max_tokens"],
            media_images=media_images,
            media_notes=media_notes,
            context_user_text=effective_context_text,
        )
        thoughts = list(getattr(engine_or_model, "last_thoughts", []) or [])
    else:
        prompt_text = effective_context_text or user_text
        bos = tok.vocab["<BOS>"]
        user = tok.vocab["<USER>"]
        sep = tok.vocab["<SEP>"]
        bot = tok.vocab["<BOT>"]
        prompt = [bos, user] + tok.encode(prompt_text) + [sep, bot]
        gen_ids = engine_or_model.generate(
            prompt_ids=prompt,
            max_new=params["max_tokens"],
            temperature=params["temperature"],
            top_k=params["top_k"],
            top_p=params["top_p"],
            eos_id=tok.vocab["<EOS>"],
        )
        raw_reply = tok.decode(gen_ids).strip()
        thoughts, reply = split_reasoning_blocks(raw_reply)

    if _is_skip_reply(reply):
        return "", thoughts

    if not reply:
        return "", thoughts

    reply = wl.process_reply(user_id, reply)
    return reply, thoughts


def _online_train_step(model, tok, user_text: str, bot_text: str):
    from train import online_train_step

    return online_train_step(model, tok, user_text, bot_text)


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  Р‘СѓС„РµСЂ РґР»СЏ РѕРЅР»Р°Р№РЅ-РѕР±СѓС‡РµРЅРёСЏ
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
class ReplyBuffer:
    """Р—Р°РїРѕРјРёРЅР°РµС‚ РїРѕСЃР»РµРґРЅРёРµ СЃРѕРѕР±С‰РµРЅРёСЏ РґР»СЏ РґРѕРѕР±СѓС‡РµРЅРёСЏ."""
    def __init__(self):
        self._pending: list[tuple[str, str]] = []
        self._count = 0

    def add(self, user_msg: str, bot_reply: str):
        self._pending.append((user_msg, bot_reply))
        self._count += 1

    def should_train(self) -> bool:
        return self._count >= ONLINE_EVERY and ONLINE_LEARN

    def pop_all(self) -> list[tuple[str, str]]:
        data = list(self._pending)
        self._pending.clear()
        self._count = 0
        return data


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  Р“СЂСѓРїРїРёСЂРѕРІС‰РёРє СЃРѕРѕР±С‰РµРЅРёР№ вЂ” Р¶РґС‘С‚ РїР°СѓР·С‹ РјРµР¶РґСѓ СЃРѕРѕР±С‰РµРЅРёСЏРјРё
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
class MessageGrouper:
    """
    РЎРѕР±РёСЂР°РµС‚ СЃРѕРѕР±С‰РµРЅРёСЏ РѕРґРЅРѕРіРѕ С‡РµР»РѕРІРµРєР° РІ РѕРґРЅСѓ "РјС‹СЃР»СЊ".

    Р§РµР»РѕРІРµРє РїРёС€РµС‚:        Р‘РѕС‚ РїРѕР»СѓС‡Р°РµС‚:
      "РїСЂРё"         в”ђ
      "РєР°Рє РґРµР»?"    в”њв”Ђв”Ђв–є  "РїСЂРё РєР°Рє РґРµР»? РєР°Рє Р¶РёР·"  в†’  РѕРґРёРЅ РѕС‚РІРµС‚
      "РєР°Рє Р¶РёР·"     в”

    WAIT_SEC вЂ” СЃРєРѕР»СЊРєРѕ СЃРµРєСѓРЅРґ С‚РёС€РёРЅС‹ Р¶РґР°С‚СЊ РїРµСЂРµРґ РѕС‚РІРµС‚РѕРј.
    РњРµРЅСЏРµС‚СЃСЏ РєРѕРјР°РЅРґРѕР№ !wait 3
    """
    WAIT_SEC = 5.0
    EXTRA_WAIT_SEC = 3.0
    EXTRA_WAIT_AFTER_MESSAGES = 4

    def __init__(self):
        self._buffers: dict[tuple[int, int], list[str]] = {}
        self._timers:  dict[tuple[int, int], asyncio.Task] = {}
        self._callback = None

    def set_callback(self, fn):
        self._callback = fn

    async def push(self, conversation_key: tuple[int, int], text: str, event):
        # РѕС‚РјРµРЅСЏРµРј СЃС‚Р°СЂС‹Р№ С‚Р°Р№РјРµСЂ вЂ” С‡РµР»РѕРІРµРє РµС‰С‘ РїРёС€РµС‚
        if conversation_key in self._timers:
            self._timers[conversation_key].cancel()

        self._buffers.setdefault(conversation_key, []).append(text)
        parts_count = len(self._buffers[conversation_key])
        wait_sec = self.WAIT_SEC
        if parts_count >= self.EXTRA_WAIT_AFTER_MESSAGES:
            wait_sec += self.EXTRA_WAIT_SEC

        # Р·Р°РїСѓСЃРєР°РµРј РЅРѕРІС‹Р№ С‚Р°Р№РјРµСЂ РѕР¶РёРґР°РЅРёСЏ
        self._timers[conversation_key] = asyncio.create_task(
            self._fire(conversation_key, event, wait_sec)
        )

    async def _fire(self, conversation_key: tuple[int, int], event, wait_sec: float):
        await asyncio.sleep(wait_sec)

        parts = self._buffers.pop(conversation_key, [])
        self._timers.pop(conversation_key, None)

        if not parts or not self._callback:
            return

        combined = " ".join(parts)  # СЃРєР»РµРёРІР°РµРј РІСЃРµ С‡Р°СЃС‚Рё РІ РѕРґРЅСѓ РјС‹СЃР»СЊ
        await self._callback(combined, event)


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  Р‘СѓС„РµСЂ РіСЂСѓРїРїРёСЂРѕРІРєРё СЃРѕРѕР±С‰РµРЅРёР№ (Р¶РґС‘С‚ РїР°СѓР·Сѓ РїРµСЂРµРґ РѕС‚РІРµС‚РѕРј)
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
class ThoughtBuffer:
    """
    РљРѕРїРёС‚ СЃРѕРѕР±С‰РµРЅРёСЏ РѕС‚ РѕРґРЅРѕРіРѕ С‡РµР»РѕРІРµРєР° Рё РѕС‚РІРµС‡Р°РµС‚ РєРѕРіРґР° РѕРЅ Р·Р°РјРѕР»С‡Р°Р».
    РќР°РїСЂРёРјРµСЂ:
      "РїСЂРё"       в”Ђв”ђ
      "РІРµС‚"       в”Ђв”¤  в†’ Р¶РґС‘Рј РїР°СѓР·Сѓ 2.5 СЃРµРє в†’ РѕС‚РІРµС‡Р°РµРј РЅР° РІСЃС‘ С†РµР»РёРєРѕРј
      "РєР°Рє РґРµР»Р°?" в”Ђв”
    """
    def __init__(self, pause_seconds: float = 2.5):
        self.pause   = pause_seconds
        self._buffer: dict[int, list[str]]    = {}
        self._tasks:  dict[int, asyncio.Task] = {}

    async def add(self, chat_id: int, text: str, callback) -> None:
        if chat_id not in self._buffer:
            self._buffer[chat_id] = []
        self._buffer[chat_id].append(text)

        # СЃР±СЂР°СЃС‹РІР°РµРј С‚Р°Р№РјРµСЂ вЂ” С‡РµР»РѕРІРµРє РµС‰С‘ РїРёС€РµС‚
        if chat_id in self._tasks and not self._tasks[chat_id].done():
            self._tasks[chat_id].cancel()

        async def _fire():
            await asyncio.sleep(self.pause)
            combined = " ".join(self._buffer.pop(chat_id, []))
            self._tasks.pop(chat_id, None)
            if combined.strip():
                await callback(chat_id, combined)

        self._tasks[chat_id] = asyncio.create_task(_fire())


# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
#  РћСЃРЅРѕРІРЅРѕР№ Р±РѕС‚
# в•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђв•ђ
async def main(force_mode: str = "auto", model_hint: str | None = None):
    print("в”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓ")
    print("  рџ¤– TG AI Userbot starting")
    print("в”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓв”Ѓ")

    validate_telegram_config()
    print("If this is your first run, enter phone (+7...) and the code from Telegram.")

    async with TelegramClient(SESSION_NAME, API_ID, API_HASH) as client:
        me = await client.get_me()
        print(f"[Bot] authorized as: {me.first_name} (@{me.username})")

        mode, engine_or_model, tok = load_engine(force_mode, model_hint=model_hint)
        minigpt_cls = _pick_minigpt_class() if mode == "minigpt" else None
        print(f"[Bot] СЂРµР¶РёРј: {'рџ§  GGUF' if mode == 'gguf' else 'рџ¤– MiniGPT'}")

        logger  = ActivityLogger()
        buf     = ReplyBuffer()
        grouper = MessageGrouper()
        context_turns = 4
        if mode == "gguf":
            context_turns = int(getattr(getattr(engine_or_model, "context", None), "max_turns", 4) or 4)
        media_context = InMemoryMediaContext(
            max_refs_per_user=max(2, context_turns),
            max_visual_per_prompt=6,
            max_bytes_per_media=4 * 1024 * 1024,
            max_video_bytes=64 * 1024 * 1024,
            max_video_frames=4,
            video_decode_timeout_sec=20,
        )
        paused  = False

        print(
            f"[Bot] РѕР¶РёРґР°РЅРёРµ РјС‹СЃР»Рё: {grouper.WAIT_SEC} СЃРµРє С‚РёС€РёРЅС‹ "
            f"(+{grouper.EXTRA_WAIT_SEC} СЃРµРє РїСЂРё РґР»РёРЅРЅРѕР№ СЃРµСЂРёРё)"
        )

        asyncio.create_task(logger.run_loop(client))

        def _retrain_minigpt_pairs_sync(pairs: list[tuple[str, str]]):
            if minigpt_cls is None or tok is None:
                raise RuntimeError("MiniGPT retrain helper called outside MiniGPT mode.")

            train_model = minigpt_cls(vocab_size=len(tok))
            train_model.load(MODEL_PATH)
            train_model.eval()

            for user_text, bot_text in pairs:
                _online_train_step(train_model, tok, user_text, bot_text)

            train_model.save(MODEL_PATH)

            quant_msg = ""
            if ENABLE_TURBOQUANT:
                train_model, quant_msg = apply_minigpt_turboquant(train_model)
            return train_model, quant_msg

        # в”Ђв”Ђ РѕР±СЂР°Р±РѕС‚С‡РёРє РіРѕС‚РѕРІРѕР№ "РјС‹СЃР»Рё" в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
        async def handle_thought(combined_text: str, event):
            nonlocal engine_or_model
            sender = await event.get_sender()
            sender_name = _display_sender_name(sender)

            print(f"[Bot] рџ’­ [{sender_name}] РјС‹СЃР»СЊ: В«{combined_text[:60]}В»")
            conversation_id = int(event.chat_id or sender.id)
            conversation_key = (int(event.chat_id or 0), int(sender.id))
            prepared_media = await media_context.prepare_prompt_media(
                client=client,
                user_id=int(sender.id),
                conversation_key=conversation_key,
            )
            media_notes = prepared_media.notes_text
            media_images = prepared_media.visual_images
            context_user_text = _compose_context_user_text(
                combined_text,
                media_notes,
                len(media_images),
            )

            try:
                reply_text, model_thoughts = generate_reply(
                    mode,
                    engine_or_model,
                    tok,
                    combined_text,
                    sender.id,
                    conversation_id=conversation_id,
                    media_images=media_images,
                    media_notes=media_notes,
                    context_user_text=context_user_text,
                )
            except Exception as e:
                logger.log_error(f"Р“РµРЅРµСЂР°С†РёСЏ: {e}")
                return

            _print_model_thoughts(sender_name, model_thoughts)
            if not reply_text.strip():
                print(f"[Bot] в†· [{sender_name}] skip reply (model decision)")
                return

            delay = random.uniform(*REPLY_DELAY_SEC)
            await asyncio.sleep(delay)

            async with client.action(event.chat_id, "typing"):
                await asyncio.sleep(min(len(reply_text) * 0.04, 3.0))

            try:
                if _should_send_as_reply(event):
                    await event.reply(reply_text)
                else:
                    await event.respond(reply_text)
                logger.log_replied(event.chat_id, reply_text)
                print(f"[Bot] вњ‰пёЏ  [{sender_name}] в†’ В«{reply_text[:40]}В»")
            except Exception as e:
                logger.log_error(f"РћС‚РїСЂР°РІРєР°: {e}")
                return

            # в”Ђв”Ђ РґРѕРѕР±СѓС‡РµРЅРёРµ в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
            if mode == "gguf":
                # GGUF: СЃРѕР±РёСЂР°РµРј РґР»СЏ LoRA
                engine_or_model.collect(context_user_text, reply_text)
            else:
                # MiniGPT: РѕРЅР»Р°Р№РЅ-РѕР±СѓС‡РµРЅРёРµ
                buf.add(context_user_text, reply_text)
                if buf.should_train():
                    pairs = buf.pop_all()
                    print(f"[Bot] рџ§  РѕРЅР»Р°Р№РЅ-РґРѕРѕР±СѓС‡РµРЅРёРµ РЅР° {len(pairs)} РїСЂРёРјРµСЂР°С…...")
                    loop = asyncio.get_event_loop()

                    if is_turboquantized_model(engine_or_model):
                        # Р”Р»СЏ quantized-РјРѕРґРµР»Рё РѕР±СѓС‡Р°РµРј float-РєРѕРїРёСЋ Рё Р·Р°С‚РµРј РєРІР°РЅС‚СѓРµРј РѕР±СЂР°С‚РЅРѕ.
                        try:
                            new_model, quant_msg = await loop.run_in_executor(
                                None,
                                lambda: _retrain_minigpt_pairs_sync(pairs),
                            )
                            engine_or_model = new_model
                            if quant_msg:
                                print(quant_msg)
                            logger.log_trained()
                            print("[Bot] РґРѕРѕР±СѓС‡РµРЅРёРµ Р·Р°РІРµСЂС€РµРЅРѕ вњ“")
                        except Exception as e:
                            logger.log_error(f"Р”РѕРѕР±СѓС‡РµРЅРёРµ quantized MiniGPT: {e}")
                    else:
                        await loop.run_in_executor(
                            None,
                            lambda: [_online_train_step(engine_or_model, tok, u, b) for u, b in pairs]
                        )
                        engine_or_model.save(MODEL_PATH)
                        logger.log_trained()
                        print("[Bot] РґРѕРѕР±СѓС‡РµРЅРёРµ Р·Р°РІРµСЂС€РµРЅРѕ вњ“")

        grouper.set_callback(handle_thought)

        # в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
        @client.on(events.NewMessage(incoming=True))
        async def handle_message(event):
            nonlocal paused, engine_or_model

            msg  = event.message
            text = (msg.text or "").strip()

            sender = await event.get_sender()
            chat = await event.get_chat()
            sender_name = _display_sender_name(sender)
            chat_name = _display_chat_name(chat, sender_name)
            is_private  = isinstance(chat, User)
            is_group    = not is_private
            conversation_key = (int(event.chat_id or 0), int(sender.id))
            media_refs = _extract_media_refs(event, sender.id)

            if not text and not media_refs:
                return

            logger.log_received(event.chat_id, sender_name, chat_name, sender.id)

            # в”Ђв”Ђ РєРѕРјР°РЅРґС‹ (С‚РѕР»СЊРєРѕ РѕС‚ СЃРµР±СЏ) в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
            if sender.id == me.id:
                if text == "!stats":
                    await event.reply(logger.build_report(), parse_mode="md")
                    return
                if text == "!pause":
                    paused = True
                    await event.reply("вЏё Р‘РѕС‚ РїСЂРёРѕСЃС‚Р°РЅРѕРІР»РµРЅ")
                    return
                if text == "!resume":
                    paused = False
                    await event.reply("в–¶пёЏ Р‘РѕС‚ РІРѕР·РѕР±РЅРѕРІР»С‘РЅ")
                    return
                if text.startswith("!wait "):
                    # !wait 3  вЂ” Р¶РґР°С‚СЊ 3 СЃРµРєСѓРЅРґС‹ С‚РёС€РёРЅС‹ РїРµСЂРµРґ РѕС‚РІРµС‚РѕРј
                    try:
                        secs = float(text.split()[1])
                        grouper.WAIT_SEC = secs
                        await event.reply(f"вЏ± РўРµРїРµСЂСЊ Р¶РґСѓ {secs} СЃРµРє С‚РёС€РёРЅС‹ РїРµСЂРµРґ РѕС‚РІРµС‚РѕРј")
                    except:
                        await event.reply("Р¤РѕСЂРјР°С‚: !wait 5")
                    return
                if text.startswith("!waitextra "):
                    # !waitextra 3  вЂ” РґРѕР±Р°РІРёС‚СЊ +3 СЃРµРє РґР»СЏ РґР»РёРЅРЅРѕР№ СЃРµСЂРёРё СЃРѕРѕР±С‰РµРЅРёР№
                    try:
                        secs = float(text.split()[1])
                        grouper.EXTRA_WAIT_SEC = max(0.0, secs)
                        await event.reply(
                            f"вЏ± Р”РѕР±Р°РІРѕС‡РЅР°СЏ РїР°СѓР·Р° РґР»СЏ РґР»РёРЅРЅРѕР№ СЃРµСЂРёРё: {grouper.EXTRA_WAIT_SEC} СЃРµРє"
                        )
                    except:
                        await event.reply("Р¤РѕСЂРјР°С‚: !waitextra 3")
                    return
                if text == "!retrain":
                    if mode == "gguf":
                        engine_or_model.flush()
                        await event.reply("рџ’ѕ GGUF-Р±СѓС„РµСЂ СЃРѕС…СЂР°РЅС‘РЅ (style_data.jsonl)")
                    else:
                        pairs = buf.pop_all()
                        if pairs:
                            if is_turboquantized_model(engine_or_model):
                                await event.reply("вЏі Р”РѕРѕР±СѓС‡Р°СЋ MiniGPT Рё СЃРѕС…СЂР°РЅСЏСЋ TurboQuant-РїСЂРѕС„РёР»СЊ...")
                                loop = asyncio.get_event_loop()
                                try:
                                    new_model, quant_msg = await loop.run_in_executor(
                                        None,
                                        lambda: _retrain_minigpt_pairs_sync(pairs),
                                    )
                                    engine_or_model = new_model
                                    if quant_msg:
                                        print(quant_msg)
                                    logger.log_trained()
                                    await event.reply(
                                        f"рџ§  Р”РѕРѕР±СѓС‡РµРЅРѕ РЅР° {len(pairs)} РїСЂРёРјРµСЂР°С… (TurboQuant СЃРѕС…СЂР°РЅС‘РЅ)"
                                    )
                                except Exception as e:
                                    logger.log_error(f"Р”РѕРѕР±СѓС‡РµРЅРёРµ quantized MiniGPT: {e}")
                                    await event.reply(f"вќЊ РћС€РёР±РєР° РґРѕРѕР±СѓС‡РµРЅРёСЏ: {e}")
                            else:
                                for u, b in pairs:
                                    _online_train_step(engine_or_model, tok, u, b)
                                engine_or_model.save(MODEL_PATH)
                                logger.log_trained()
                                await event.reply(f"рџ§  Р”РѕРѕР±СѓС‡РµРЅРѕ РЅР° {len(pairs)} РїСЂРёРјРµСЂР°С…")
                        else:
                            await event.reply("РќРµС‚ РЅРѕРІС‹С… РґР°РЅРЅС‹С… РґР»СЏ РѕР±СѓС‡РµРЅРёСЏ")
                    return
                if text == "!wl":
                    await event.reply(str(wl) or "Р’Р°Р№С‚Р»РёСЃС‚ РїСѓСЃС‚")
                    return
                if text.startswith("!wl add "):
                    parts = text.split()
                    if len(parts) >= 3 and parts[2].isdigit():
                        uid  = int(parts[2])
                        name = parts[3] if len(parts) > 3 else "unknown"
                        wl.add_user(uid, name=name, prefix="& ")
                        await event.reply(f"вњ… {name} ({uid}) РґРѕР±Р°РІР»РµРЅ СЃ prefix='& '")
                    else:
                        await event.reply("Р¤РѕСЂРјР°С‚: !wl add <id> <РёРјСЏ>")
                    return
                if text.startswith("!wl remove "):
                    uid = int(text.split()[2])
                    wl.remove_user(uid)
                    await event.reply(f"рџ—‘ {uid} СѓРґР°Р»С‘РЅ РёР· РІР°Р№С‚Р»РёСЃС‚Р°")
                    return
                if text.startswith("!wl prefix "):
                    parts = text.split(maxsplit=3)
                    if len(parts) >= 3 and parts[2].isdigit():
                        uid    = int(parts[2])
                        prefix = parts[3] if len(parts) > 3 else ""
                        cfg = wl.get(uid)
                        if cfg:
                            cfg.prefix = prefix
                            wl.save()
                            await event.reply(f"вњ… prefix РґР»СЏ {uid} = {repr(prefix)}")
                        else:
                            await event.reply("РџРѕР»СЊР·РѕРІР°С‚РµР»СЊ РЅРµ РЅР°Р№РґРµРЅ РІ РІР°Р№С‚Р»РёСЃС‚Рµ")
                    return
                if text == "!wl mode whitelist":
                    wl.set_mode("whitelist")
                    await event.reply("рџ”’ Р РµР¶РёРј: РѕС‚РІРµС‡Р°СЋ РўРћР›Р¬РљРћ Р»СЋРґСЏРј РёР· РІР°Р№С‚Р»РёСЃС‚Р°")
                    return
                if text == "!wl mode blacklist":
                    wl.set_mode("blacklist")
                    await event.reply("рџ”“ Р РµР¶РёРј: РѕС‚РІРµС‡Р°СЋ Р’РЎР•Рњ РєСЂРѕРјРµ Р·Р°Р±Р»РѕРєРёСЂРѕРІР°РЅРЅС‹С…")
                    return
                return

            sender_cfg = wl.get(sender.id)
            force_reply = bool(
                sender_cfg
                and sender_cfg.enabled
                and sender_cfg.always_reply
                and not sender_cfg.ignore
            )

            if paused:
                return
            if is_private and not REPLY_IN_PRIVATE and not force_reply:
                return
            if is_group and not REPLY_IN_GROUPS and not force_reply:
                return
            if not wl.should_reply(sender.id):
                return

            if media_refs:
                media_context.add_pending(conversation_key, media_refs)
                marker = _media_refs_marker(media_refs)
                text = f"{text}\n{marker}".strip() if text else marker

            # в”Ђв”Ђ РїРµСЂРµРґР°С‘Рј СЃРѕРѕР±С‰РµРЅРёРµ РіСЂСѓРїРїРёСЂРѕРІС‰РёРєСѓ в”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђв”Ђ
            # РѕРЅ РїРѕРґРѕР¶РґС‘С‚ С‚РёС€РёРЅС‹ Рё С‚РѕР»СЊРєРѕ РїРѕС‚РѕРј РІС‹Р·РѕРІРµС‚ handle_thought
            await grouper.push(conversation_key, text, event)

        print("[Bot] РѕР¶РёРґР°РЅРёРµ СЃРѕРѕР±С‰РµРЅРёР№... (Ctrl+C РґР»СЏ РІС‹С…РѕРґР°)\n")
        await client.run_until_disconnected()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["auto", "gguf", "minigpt"],
        default=None,
        help="Р РµР¶РёРј РјРѕРґРµР»Рё: auto / gguf / minigpt",
    )
    parser.add_argument(
        "--model",
        default="",
        help="РџСѓС‚СЊ РёР»Рё РёРјСЏ GGUF-С„Р°Р№Р»Р° (РЅР°РїСЂРёРјРµСЂ: models/Qwen3.5-*.gguf)",
    )
    parser.add_argument("--gguf",    action="store_true", help="РСЃРїРѕР»СЊР·РѕРІР°С‚СЊ GGUF РјРѕРґРµР»СЊ")
    parser.add_argument("--minigpt", action="store_true", help="РСЃРїРѕР»СЊР·РѕРІР°С‚СЊ MiniGPT")
    args = parser.parse_args()

    force = MODEL_BACKEND if MODEL_BACKEND in {"auto", "gguf", "minigpt"} else "auto"
    if args.mode:
        force = args.mode
    if args.gguf:    force = "gguf"
    if args.minigpt: force = "minigpt"

    model_hint = args.model.strip()
    if not model_hint and GGUF_MODEL_PATH:
        model_hint = GGUF_MODEL_PATH

    try:
        asyncio.run(main(force, model_hint=model_hint or None))
    except KeyboardInterrupt:
        print("\n[Bot] stopped by user (Ctrl+C).")
    except Exception as exc:
        import traceback

        print(f"[Bot] fatal error: {exc}")
        traceback.print_exc()
        raise
