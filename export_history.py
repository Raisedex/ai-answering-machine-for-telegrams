"""
Telegram Dataset Collector v3
==============================
Использует публичные ключи Telegram Desktop — не нужен my.telegram.org,
не нужен opentele, не нужна компиляция C++.

Установка зависимостей:
    pip install telethon tqdm

Запуск:
    python tg_dataset_collector_v3.py

При первом запуске спросит номер телефона и код из Telegram — это обычная
авторизация, как при входе в новый клиент.
"""

import json
import asyncio
import argparse
import re
import random
from datetime import timezone
from pathlib import Path
from collections import defaultdict

from telethon import TelegramClient
from telethon.errors import FloodWaitError
from telethon.tl.types import User, Chat, Channel
from tqdm import tqdm

# ─── ПУБЛИЧНЫЕ КЛЮЧИ TELEGRAM DESKTOP (из открытого исходного кода) ───────────

API_ID   = 2040
API_HASH = "b18441a1ff607e10a989891a5462e627"
SESSION  = "tg_session"  # файл сессии — создастся автоматически

# ─── НАСТРОЙКИ ────────────────────────────────────────────────────────────────

OUTPUT_DIR     = Path("tg_dataset")
LIMIT_PER_CHAT = None   # None = все сообщения, число = только последние N
MIN_MSG_LEN    = 1      # минимальная длина сообщения
BATCH_SIZE      = 100     # запрашивать по N сообщений за раз (рекомендуется 20-50)
MIN_DELAY       = 1      # минимальная пауза между запросами, секунды
MAX_DELAY       = 5      # максимальная пауза между запросами, секунды

# Настройка конкретных чатов для экспорта
# Пример — указать пары: какое имя присвоить при сохранении и айди чата
# NAMED_CHATS = [
#     {"name": "мой_друг", "chat_id": 123456789},
#     {"name": "work_group", "chat_id": -1001122334455},
# ]
NAMED_CHATS = [ ]

# SPECIFIC_CHATS: контролирует, какие чаты экспортируются.
# None = все чаты (по умолчанию).
# []   = только чаты из NAMED_CHATS (только из настроек выше).
# [id1,id2] = конкретный список id чатов для экспорта.
SPECIFIC_CHATS = []

# ──────────────────────────────────────────────────────────────────────────────


def classify_chat(entity) -> str:
    if isinstance(entity, User):
        return "bot" if entity.bot else "private"
    if isinstance(entity, Channel):
        return "channel" if entity.broadcast else "supergroup"
    if isinstance(entity, Chat):
        return "group"
    return "unknown"


def is_anonymous_chat(title: str) -> bool:
    keywords = ["рулетк", "анонимн", "случайн", "рандом",
                "omegle", "roulette", "random chat", "анон чат"]
    return any(k in title.lower() for k in keywords)


def extract_text(msg) -> str:
    if msg.message:
        return msg.message
    if msg.media:
        return "[медиа]"
    return ""


def get_sender_name(sender) -> str:
    if sender is None:
        return "Неизвестный"
    if isinstance(sender, User):
        name = " ".join(filter(None, [sender.first_name, sender.last_name]))
        if sender.username:
            name += f" (@{sender.username})"
        return name or "Неизвестный"
    if hasattr(sender, "title"):
        return sender.title
    return "Неизвестный"


async def collect_chat(client, entity, title: str, dtype: str, me_id: int) -> list:
    records = []
    buffer  = []

    def flush():
        if not buffer:
            return
        text = "\n".join(m["text"] for m in buffer if m["text"])
        if len(text) < MIN_MSG_LEN:
            buffer.clear()
            return
        records.append({
            "chat_title":      title,
            "chat_type":       dtype,
            "is_me":           buffer[0]["is_me"],
            "sender_id":       buffer[0]["sender_id"],
            "sender_name":     buffer[0]["sender_name"],
            "text":            text,
            "parts":           [m["text"] for m in buffer],
            "timestamp_first": buffer[0]["ts"],
            "timestamp_last":  buffer[-1]["ts"],
            "message_count":   len(buffer),
        })
        buffer.clear()

    try:
        messages = []
        fetched = 0
        offset_id = 0

        while True:
            # вычисляем размер пакета для текущего запроса
            if LIMIT_PER_CHAT is None:
                batch_limit = BATCH_SIZE
            else:
                remain = max(0, LIMIT_PER_CHAT - fetched)
                if remain <= 0:
                    break
                batch_limit = min(BATCH_SIZE, remain)

            try:
                if offset_id:
                    batch = await client.get_messages(entity, limit=batch_limit, offset_id=offset_id)
                else:
                    batch = await client.get_messages(entity, limit=batch_limit)
            except FloodWaitError as e:
                print(f"\n  ⏱ Flood wait for {e.seconds} seconds in «{title}»")
                await asyncio.sleep(e.seconds)
                continue

            if not batch:
                break

            for msg in batch:
                if not msg.date:
                    continue
                text = extract_text(msg)
                if not text:
                    continue

                sender_id   = msg.sender_id or 0
                sender_name = get_sender_name(msg.sender)
                is_me       = (sender_id == me_id)
                ts          = msg.date.astimezone(timezone.utc).isoformat()

                messages.append({
                    "is_me":       is_me,
                    "sender_id":   sender_id,
                    "sender_name": sender_name,
                    "text":        text,
                    "ts":          ts,
                })
                fetched += 1

            # подготовка для следующего пакета: берем последний id в батче
            offset_id = batch[-1].id if batch else 0

            # небольшая случайная пауза между батчами
            await asyncio.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

        # сообщения идут от новых к старым — переворачиваем в хронологический порядок
        messages.reverse()

        prev_sender = None
        for m in messages:
            if m["sender_id"] != prev_sender:
                flush()
            buffer.append(m)
            prev_sender = m["sender_id"]
        flush()

    except Exception as e:
        print(f"\n  ⚠ Ошибка «{title}»: {e}")

    return records



def _select_dialogs_interactive(dialogs):
    if not dialogs:
        return []
    print("Выберите диалоги для экспорта:\n")
    for i, d in enumerate(dialogs, start=1):
        name = d['title'] or '<без названия>'
        typ = d['type']
        print(f"  {i:3d}. {name[:60]:60s}  ({typ})")
    print("\nВведите номера через запятую или диапазоны (пример: 1,3-5), или 'all' для всех:")
    s = input('> ').strip()
    if not s:
        return []
    if s.lower() == 'all':
        return dialogs
    picks = set()
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            lo, hi = part.split('-', 1)
            try:
                lo = int(lo); hi = int(hi)
            except ValueError:
                continue
            for v in range(lo, hi + 1):
                picks.add(v)
        else:
            try:
                picks.add(int(part))
            except ValueError:
                continue
    selected = [d for i, d in enumerate(dialogs, start=1) if i in picks]
    return selected

async def main(args):
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 55)
    print("  Telegram Dataset Collector v3")
    print("=" * 55)
    print("При первом запуске введи номер телефона (+7...) и код из Telegram.\n")

    # если указан лимит через аргументы — применяем глобально
    if hasattr(args, 'limit') and args.limit is not None:
        global LIMIT_PER_CHAT
        LIMIT_PER_CHAT = args.limit

    async with TelegramClient(SESSION, API_ID, API_HASH) as client:
        me    = await client.get_me()
        me_id = me.id
        print(f"✅ Вошёл как: {me.first_name} (id={me_id})\n")

        # ── Контакты ──────────────────────────────────────────────────────────
        print("📒 Загружаю контакты...")
        contacts = {}
        try:
            result = await client.get_contacts()
            for user in result.users:
                name = " ".join(filter(None, [user.first_name, user.last_name]))
                if user.username:
                    name += f" (@{user.username})"
                contacts[str(user.id)] = name
            (OUTPUT_DIR / "contacts.json").write_text(
                json.dumps(contacts, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"   Контактов сохранено: {len(contacts)}\n")
        except Exception as e:
            print(f"   ⚠ Не удалось загрузить контакты: {e}\n")

        # ── Диалоги ───────────────────────────────────────────────────────────
        print("📋 Получаю список диалогов...")
        dialogs = []
        async for dialog in client.iter_dialogs():
            entity = dialog.entity
            title  = dialog.name or ""
            dtype  = classify_chat(entity)
            if dtype == "bot" and is_anonymous_chat(title):
                dtype = "anonymous_bot"
            dialogs.append({
                "title":  title,
                "type":   dtype,
                "entity": entity,
            })
        print(f"   Найдено диалогов: {len(dialogs)}\n")
        # Фильтрация диалогов по аргументам
        if hasattr(args, 'match') and args.match:
            q = args.match.lower()
            dialogs = [d for d in dialogs if q in (d['title'] or '').lower()]
            print(f"   Отфильтровано по '{args.match}': {len(dialogs)} диалогов\n")

        if hasattr(args, 'chat_id') and args.chat_id:
            ids = set()
            for part in args.chat_id.split(','):
                try:
                    ids.add(int(part.strip()))
                except ValueError:
                    pass
            dialogs = [d for d in dialogs if getattr(d['entity'], 'id', None) in ids]
            print(f"   Отфильтровано по id: {len(dialogs)} диалогов\n")

        if hasattr(args, 'select') and args.select:
            selected = _select_dialogs_interactive(dialogs)
            if not selected:
                print('Ни одного диалога не выбрано — выхожу.')
                return
            dialogs = selected

        # Обработка именованных чатов и ограничения SPECIFIC_CHATS
        name_map = {entry['chat_id']: entry['name'] for entry in NAMED_CHATS} if NAMED_CHATS else {}

        if SPECIFIC_CHATS is None:
            # по умолчанию — все найденные диалоги (возможно уже отфильтрованы выше)
            pass
        elif SPECIFIC_CHATS == []:
            # только те чаты, что указаны в NAMED_CHATS
            ids = set(name_map.keys())
            dialogs = [d for d in dialogs if getattr(d['entity'], 'id', None) in ids]
            print(f"   Экспорт только из NAMED_CHATS: {len(dialogs)} диалогов\n")
            missing = ids - set(getattr(d['entity'], 'id', None) for d in dialogs)
            if missing:
                print(f"   ⚠ Некоторые указанные id не найдены в аккаунте: {sorted(missing)}\n")
        else:
            # SPECIFIC_CHATS содержит явный список id
            try:
                ids = set(int(x) for x in SPECIFIC_CHATS)
            except Exception:
                ids = set(SPECIFIC_CHATS)
            dialogs = [d for d in dialogs if getattr(d['entity'], 'id', None) in ids]
            print(f"   Экспорт только указанных id: {len(dialogs)} диалогов\n")
        # ── Сбор сообщений ────────────────────────────────────────────────────
        all_records = []
        stats       = defaultdict(int)

        for dlg in tqdm(dialogs, desc="Сбор сообщений"):
            records = await collect_chat(
                client, dlg["entity"], dlg["title"], dlg["type"], me_id
            )
            all_records.extend(records)
            stats[dlg["type"]] += len(records)

            # Отдельный файл на каждый чат. Имя и id используются для уникальности.
            chat_id = getattr(dlg['entity'], 'id', 'unknown')
            name_for_file = name_map.get(chat_id, dlg['title'] or str(chat_id))
            safe  = re.sub(r'[\\/*?:"<>|]', "_", name_for_file)[:60]
            cfile = OUTPUT_DIR / f"{dlg['type']}_{safe}_{chat_id}.jsonl"
            with cfile.open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # ── Сохранение ────────────────────────────────────────────────────────

        # Полный датасет (все реплики, все участники)
        with (OUTPUT_DIR / "full_dataset.jsonl").open("w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Fine-tune пары: контекст (3 реплики) → мой ответ
        pairs = 0
        with (OUTPUT_DIR / "finetune_pairs.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(all_records):
                if not r["is_me"]:
                    continue
                context = all_records[max(0, i - 3):i]
                pair = {
                    "context": [
                        {
                            "role":  "assistant" if c["is_me"] else "user",
                            "name":  c["sender_name"],
                            "text":  c["text"],
                        }
                        for c in context
                    ],
                    "response": {
                        "text":  r["text"],
                        "parts": r["parts"],
                    },
                    "meta": {
                        "chat_title": r["chat_title"],
                        "chat_type":  r["chat_type"],
                        "timestamp":  r["timestamp_first"],
                    },
                }
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                pairs += 1

        # ── Статистика ────────────────────────────────────────────────────────
        print("\n" + "=" * 55)
        print("  ГОТОВО — СТАТИСТИКА")
        print("=" * 55)
        for t, c in sorted(stats.items(), key=lambda x: -x[1]):
            print(f"  {t:22s}: {c:>7} реплик")
        print(f"  {'─'*35}")
        print(f"  {'ИТОГО':22s}: {sum(stats.values()):>7} реплик")
        print(f"  {'Моих реплик':22s}: {sum(1 for r in all_records if r['is_me']):>7}")
        print(f"  {'Fine-tune пар':22s}: {pairs:>7}")
        print(f"\n📁 Датасет сохранён в: {OUTPUT_DIR.resolve()}")
        print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Export Telegram history to JSONL')
    parser.add_argument('--select', action='store_true', help='Интерактивно выбрать чаты для экспорта')
    parser.add_argument('--match', type=str, help='Фильтровать чаты по подстроке в названии')
    parser.add_argument('--chat-id', type=str, help='Список id чатов через запятую')
    parser.add_argument('--limit', type=int, help='Ограничение сообщений на чат (override LIMIT_PER_CHAT)')
    args = parser.parse_args()
    asyncio.run(main(args))
