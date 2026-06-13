"""
Экспортёр истории чатов из Telegram → chat_history.txt
Версия 2.0: Поддержка ботов, групп, порядок от старых к новым.

Запускай один раз, чтобы собрать историю для обучения.
Скрипт читает переписки и сохраняет диалоги в формате <USER>/<BOT>.

Использование:
  python export_history.py

Параметры:
  MAX_CHATS   — сколько чатов парсить (None = все)
  MAX_MSGS    — лимит сообщений на чат (None = все)
"""

import asyncio
import os
from datetime import datetime

from telethon import TelegramClient
from telethon.tl.types import User, Chat, Channel
from telethon.errors import FloodWaitError

from config import API_ID, API_HASH, PHONE, SESSION_NAME, validate_telegram_config

OUTPUT_FILE = "chat_history.txt"
MAX_CHATS   = None     # None = все чаты
MAX_MSGS    = None     # None = все сообщения (было избыточное число)

async def export():
    validate_telegram_config()
    client = TelegramClient(SESSION_NAME, API_ID, API_HASH)
    await client.start(phone=PHONE)
    me = await client.get_me()
    print(f"[Export] авторизован: {me.first_name} ({me.id})")

    total_pairs = 0
    chats_processed = 0

    # Открываем файл один раз в режиме дозаписи или перезаписи
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        count = 0

        # ignore_archived=True исключает архивированные чаты, чтобы не шуметь
        async for dialog in client.iter_dialogs(ignore_archived=True):
            entity = dialog.entity

            # --- ФИЛЬТРАЦИЯ ТИПОВ ЧАТОВ ---
            # Разрешаем: User (личные + боты) и Chat (группы)
            # Channel (каналы) обычно односторонние, их исключаем,
            # но если нужно — уберите проверку ниже.
            if not isinstance(entity, (User, Chat)):
                continue

            # Если это канал (broadcast), пропускаем (опционально)
            if isinstance(entity, Channel) and not entity.megagroup:
                continue

            # --- ИМЯ ЧАТА ---
            if isinstance(entity, User):
                chat_name = f"{entity.first_name or ''} {entity.last_name or ''}".strip()
                if not chat_name:
                    chat_name = f"User_{entity.id}"
                # Ботов помечаем для логи, но не пропускаем
                if entity.bot:
                    chat_name = f"[BOT] {chat_name}"
            else:
                chat_name = entity.title or f"Chat_{entity.id}"

            # Обрезаем имя для лога
            log_name = chat_name[:25] + "..." if len(chat_name) > 25 else chat_name
            print(f"  → {log_name} ...", end=" ", flush=True)

            messages = []
            try:
                # Получаем сообщения. Telethon возвращает от новых к старым.
                async for msg in client.iter_messages(entity, limit=MAX_MSGS):
                    # Берем только текстовые сообщения с содержимым
                    if msg.text and msg.text.strip():
                        messages.append({
                            "from_me": msg.out,  # True если отправил я
                            "text":    msg.text.strip(),
                            "date":    msg.date
                        })
            except Exception as e:
                print(f"(ошибка доступа: {type(e).__name__})")
                continue

            if not messages:
                print("0 пар (нет текста)")
                continue

            # --- СОРТИРОВКА ---
            # Разворачиваем, чтобы стало от старых к новым (хронологически)
            messages.reverse()

            pairs = 0
            # --- ПАРИНГ СООБЩЕНИЙ ---
            # Ищем паттерн: [Собеседник] -> [Я]
            # Это формирует пару "Входные данные" -> "Ответ модели"
            for i in range(len(messages) - 1):
                current = messages[i]
                next_msg = messages[i + 1]

                # Если текущее НЕ от меня, а следующее ОТ меня
                if (not current["from_me"]) and (next_msg["from_me"]):
                    out.write(f"<USER>: {current['text']}\n")
                    out.write(f"<BOT>: {next_msg['text']}\n")
                    pairs += 1
                    total_pairs += 1

            print(f"{pairs} пар")
            count += 1
            chats_processed += 1

            # Небольшая задержка, чтобы не получить FloodWaitError от Telegram
            await asyncio.sleep(0.5)

            if MAX_CHATS and count >= MAX_CHATS:
                break

    print(f"\n[Export] ✓ Обработано чатов: {chats_processed}")
    print(f"[Export] ✓ Сохранено пар: {total_pairs} → {OUTPUT_FILE}")
    await client.disconnect()


if __name__ == "__main__":
    try:
        asyncio.run(export())
    except KeyboardInterrupt:
        print("\n[Export] прервано пользователем")
