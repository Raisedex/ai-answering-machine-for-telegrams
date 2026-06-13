"""
Модуль логирования — периодически отправляет статистику в Telegram канал.
"""

import asyncio
import json
from datetime import datetime
from collections import Counter

from config import LOG_CHANNEL, LOG_INTERVAL_MINUTES


def _escape_md(value: object) -> str:
    text = str(value)
    for char in ("\\", "`", "*", "_", "[", "]"):
        text = text.replace(char, f"\\{char}")
    return text


class ActivityLogger:
    def __init__(self):
        self.reset()
        self._log_file = "activity.jsonl"

    def reset(self):
        self.messages_received: int = 0
        self.messages_replied:  int = 0
        self.chats_active: Counter  = Counter()
        self.chat_names: dict[str, str] = {}
        self.top_senders: Counter   = Counter()
        self.sender_names: dict[str, str] = {}
        self.errors: list[str]      = []
        self.online_trains: int     = 0
        self.period_start           = datetime.now()

    # ── запись событий ──────────────────────────────────────────
    def log_received(self, chat_id, sender: str, chat_name: str | None = None, sender_id=None):
        self.messages_received += 1

        chat_key = str(chat_id if chat_id is not None else "unknown")
        self.chats_active[chat_key] += 1
        self.chat_names[chat_key] = (chat_name or f"чат {chat_key}").strip()

        sender_key = str(sender_id if sender_id is not None else (sender or "unknown"))
        sender_name = (sender or sender_key).strip()
        self.sender_names[sender_key] = sender_name
        self.top_senders[sender_key] += 1

    def log_replied(self, chat_id, text: str):
        self.messages_replied += 1
        self._append_to_file("reply", {"chat": str(chat_id), "text": text[:80]})

    def log_trained(self):
        self.online_trains += 1

    def log_error(self, err: str):
        self.errors.append(f"{datetime.now():%H:%M:%S} — {err}")
        if len(self.errors) > 20:
            self.errors = self.errors[-20:]

    # ── формирование отчёта ─────────────────────────────────────
    def build_report(self) -> str:
        now   = datetime.now()
        delta = now - self.period_start
        mins  = int(delta.total_seconds() // 60)

        top = self.top_senders.most_common(5)
        top_str = "\n".join(
            f"   {i+1}. {_escape_md(self.sender_names.get(sender_key, sender_key))}: {cnt} сообщ."
            for i, (sender_key, cnt) in enumerate(top)
        ) or "   —"

        active_chats = sorted(
            self.chats_active.items(),
            key=lambda item: (
                -item[1],
                self.chat_names.get(item[0], item[0]).casefold(),
            ),
        )
        active_chats_str = "\n".join(
            f"   {i+1}. {_escape_md(self.chat_names.get(chat_key, chat_key))}: {cnt} сообщ."
            for i, (chat_key, cnt) in enumerate(active_chats)
        ) or "   —"

        errors_str = (
            "\n".join(f"   ⚠️ {_escape_md(e)}" for e in self.errors[-5:])
            if self.errors else "   нет"
        )

        report = (
            f"🤖 *AI-бот | Отчёт за {mins} мин*\n"
            f"📅 {self.period_start:%d.%m.%Y %H:%M} → {now:%H:%M}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📥 Получено сообщений: *{self.messages_received}*\n"
            f"💬 Отправлено ответов: *{self.messages_replied}*\n"
            f"🧠 Онлайн-дообучений: *{self.online_trains}*\n"
            f"💼 Активных чатов:    *{len(self.chats_active)}*\n{active_chats_str}\n"
            f"\n👥 *Топ собеседников:*\n{top_str}\n"
            f"\n❌ *Ошибки:*\n{errors_str}"
        )
        return report

    # ── фоновый цикл ────────────────────────────────────────────
    async def run_loop(self, client):
        """Запускается как asyncio-задача. client — Telethon."""
        while True:
            await asyncio.sleep(max(1.0, LOG_INTERVAL_MINUTES * 60))
            await self._send_report(client)

    async def _send_report(self, client):
        if not LOG_CHANNEL:
            self._append_to_file("hourly_report", {"report": self.build_report()})
            self.reset()
            return

        try:
            report = self.build_report()
            await client.send_message(LOG_CHANNEL, report, parse_mode="md")
            print(f"[Logger] отчёт отправлен в {LOG_CHANNEL}")
            self._append_to_file("hourly_report", {"report": report})
            self.reset()
        except Exception as e:
            print(f"[Logger] ошибка отправки отчёта: {e}")

    # ── локальный файл ──────────────────────────────────────────
    def _append_to_file(self, event_type: str, data: dict):
        entry = {"ts": datetime.now().isoformat(), "type": event_type, **data}
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
