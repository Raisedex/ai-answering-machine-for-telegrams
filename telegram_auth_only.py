"""
Минимальная проверка авторизации Telegram (без загрузки модели ИИ).

Поток намеренно выполнен в том же стиле, что и в tg_dataset_collector_v4_resumable.py:

асинхронно с TelegramClient(SESSION_NAME, API_ID, API_HASH) в качестве клиента

При первом запуске Telethon интерактивно запросит номер телефона/код.
При последующих запусках он автоматически повторно использует SESSION_NAME.session.
"""

from __future__ import annotations

import asyncio
import sys

from telethon import TelegramClient

from config import API_ID, API_HASH, SESSION_NAME, PHONE


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


async def main() -> None:
    print("=" * 56)
    print("Telegram Auth Only (no AI)")
    print("=" * 56)
    print(f"Session file: {SESSION_NAME}.session")
    print(f"Phone in config: {PHONE}")
    print("If login is required, code usually comes to Telegram service chat 777000.")

    async with TelegramClient(SESSION_NAME, API_ID, API_HASH) as client:
        me = await client.get_me()
        print(f"✅ Authorized as: {me.first_name} (@{me.username}) id={me.id}")


if __name__ == "__main__":
    asyncio.run(main())
