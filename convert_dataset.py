"""
Универсальный конвертер датасетов → формат <USER>: / <BOT>:

Поддерживает:
  ✓ CSV   (.csv)
  ✓ JSON  (.json, массив или jsonl)
  ✓ Parquet (.parquet)
  ✓ TXT   (.txt, уже готовый формат)
  ✓ Папки (рекурсивно обходит всё внутри)

Использование:
  python3 convert_dataset.py --input ./папка_с_датасетами --output coding.txt
  python3 convert_dataset.py --input math_problems.parquet --output math.txt
  python3 convert_dataset.py --input train.json --output coding.txt

Дополнительно:
  --preview   показать первые 5 пар без сохранения (чтобы проверить)
  --limit 1000  взять только первые N пар
"""

import os
import json
import csv
import argparse
from pathlib import Path


# ════════════════════════════════════════════════════════════════
#  Попытка импорта опциональных библиотек
# ════════════════════════════════════════════════════════════════
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import pyarrow.parquet as pq
    HAS_PARQUET = True
except ImportError:
    HAS_PARQUET = False


# ════════════════════════════════════════════════════════════════
#  Определение колонок вопрос/ответ
# ════════════════════════════════════════════════════════════════

# Известные названия колонок для вопроса
QUESTION_COLS = [
    "question", "input", "prompt", "query", "instruction",
    "user", "human", "from", "text", "problem", "task",
    "вопрос", "запрос", "задача",
]

# Известные названия колонок для ответа
ANSWER_COLS = [
    "answer", "output", "response", "completion", "reply",
    "assistant", "gpt", "bot", "solution", "result",
    "ответ", "решение", "результат",
]


def find_qa_columns(columns: list[str]) -> tuple[str | None, str | None]:
    """Автоматически находит колонки вопроса и ответа."""
    cols_lower = {c.lower(): c for c in columns}

    q_col = None
    for name in QUESTION_COLS:
        if name in cols_lower:
            q_col = cols_lower[name]
            break

    a_col = None
    for name in ANSWER_COLS:
        if name in cols_lower:
            a_col = cols_lower[name]
            break

    return q_col, a_col


def extract_text(value) -> str:
    """Извлекает текст из значения (строка, список, словарь)."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        # формат conversations: [{"role": "user", "value": "..."}]
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("value") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return " ".join(p for p in parts if p).strip()
    if isinstance(value, dict):
        return str(value.get("text") or value.get("content") or value.get("value") or "").strip()
    return str(value).strip() if value else ""


# ════════════════════════════════════════════════════════════════
#  ПАРСЕРЫ ПО ФОРМАТУ
# ════════════════════════════════════════════════════════════════

def parse_csv(path: str) -> list[tuple[str, str]]:
    if not HAS_PANDAS:
        # fallback без pandas
        pairs = []
        with open(path, encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            q_col, a_col = find_qa_columns(columns)
            if not q_col or not a_col:
                print(f"    ⚠️  не найдены колонки Q/A. Доступные: {columns}")
                return []
            for row in reader:
                q = extract_text(row.get(q_col, ""))
                a = extract_text(row.get(a_col, ""))
                if q and a:
                    pairs.append((q, a))
        return pairs

    df = pd.read_csv(path, on_bad_lines="skip")
    return _pairs_from_df(df, path)


def parse_parquet(path: str) -> list[tuple[str, str]]:
    if not HAS_PANDAS or not HAS_PARQUET:
        print("    ⚠️  нужен pandas + pyarrow: pip3 install pandas pyarrow")
        return []
    df = pd.read_parquet(path)
    return _pairs_from_df(df, path)


def _pairs_from_df(df, path: str) -> list[tuple[str, str]]:
    columns = list(df.columns)
    print(f"    колонки: {columns}")

    # ── специальный формат: conversations / messages ─────────────
    conv_col = next((c for c in columns if c.lower() in
                     ("conversations", "messages", "dialog", "dialogue")), None)
    if conv_col:
        return _parse_conversations_col(df[conv_col])

    # ── стандартный Q/A ──────────────────────────────────────────
    q_col, a_col = find_qa_columns(columns)

    if not q_col or not a_col:
        print(f"    ⚠️  не найдены колонки Q/A. Укажи вручную через --qcol и --acol")
        return []

    print(f"    Q={q_col}  A={a_col}")
    pairs = []
    for _, row in df.iterrows():
        q = extract_text(row[q_col])
        a = extract_text(row[a_col])
        if q and a:
            pairs.append((q, a))
    return pairs


def _parse_conversations_col(col) -> list[tuple[str, str]]:
    """Парсит колонку с историей диалогов типа [{role, value}, ...]."""
    pairs = []
    for conv in col:
        if isinstance(conv, str):
            try:
                conv = json.loads(conv)
            except Exception:
                continue
        if not isinstance(conv, list):
            continue
        for i in range(len(conv) - 1):
            role_cur  = str(conv[i].get("role") or conv[i].get("from") or "").lower()
            role_next = str(conv[i+1].get("role") or conv[i+1].get("from") or "").lower()
            if role_cur in ("user", "human") and role_next in ("assistant", "gpt", "bot"):
                q = extract_text(conv[i].get("value") or conv[i].get("content") or "")
                a = extract_text(conv[i+1].get("value") or conv[i+1].get("content") or "")
                if q and a:
                    pairs.append((q, a))
    return pairs


def parse_json(path: str) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8", errors="ignore") as f:
        content = f.read().strip()

    # ── JSONL (каждая строка — отдельный объект) ─────────────────
    if content.startswith("{"):
        lines = [l.strip() for l in content.splitlines() if l.strip()]
        records = []
        for line in lines:
            try:
                records.append(json.loads(line))
            except Exception:
                continue
        return _pairs_from_records(records, path)

    # ── обычный JSON массив ──────────────────────────────────────
    try:
        data = json.loads(content)
    except Exception as e:
        print(f"    ⚠️  ошибка парсинга JSON: {e}")
        return []

    if isinstance(data, list):
        return _pairs_from_records(data, path)
    if isinstance(data, dict):
        # может быть {"train": [...], "data": [...]}
        for key in ("train", "data", "examples", "samples", "records"):
            if key in data and isinstance(data[key], list):
                return _pairs_from_records(data[key], path)
        return _pairs_from_records([data], path)

    return []


def _pairs_from_records(records: list, path: str) -> list[tuple[str, str]]:
    if not records:
        return []

    sample = records[0]
    if not isinstance(sample, dict):
        return []

    columns = list(sample.keys())
    print(f"    поля: {columns[:8]}{'...' if len(columns) > 8 else ''}")

    # ── формат conversations ─────────────────────────────────────
    conv_key = next((k for k in columns if k.lower() in
                     ("conversations", "messages", "dialog", "dialogue")), None)
    if conv_key:
        import pandas as pd
        col = pd.Series([r.get(conv_key) for r in records])
        return _parse_conversations_col(col)

    # ── стандартный Q/A ──────────────────────────────────────────
    q_col, a_col = find_qa_columns(columns)
    if not q_col or not a_col:
        print(f"    ⚠️  не найдены колонки Q/A")
        return []

    print(f"    Q={q_col}  A={a_col}")
    pairs = []
    for rec in records:
        q = extract_text(rec.get(q_col, ""))
        a = extract_text(rec.get(a_col, ""))
        if q and a:
            pairs.append((q, a))
    return pairs


def parse_txt(path: str) -> list[tuple[str, str]]:
    """Читает уже готовый формат <USER>: / <BOT>:"""
    pairs = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(len(lines) - 1):
        if lines[i].startswith("<USER>:") and lines[i+1].startswith("<BOT>:"):
            q = lines[i][7:].strip()
            a = lines[i+1][5:].strip()
            if q and a:
                pairs.append((q, a))
    return pairs


# ════════════════════════════════════════════════════════════════
#  АВТООПРЕДЕЛЕНИЕ И РЕКУРСИВНЫЙ ОБХОД
# ════════════════════════════════════════════════════════════════
SUPPORTED = {".csv", ".json", ".jsonl", ".parquet", ".txt"}

def detect_and_parse(path: str) -> list[tuple[str, str]]:
    ext = Path(path).suffix.lower()
    print(f"  → {Path(path).name}", end="  ")

    if ext == ".csv":
        pairs = parse_csv(path)
    elif ext == ".parquet":
        pairs = parse_parquet(path)
    elif ext in (".json", ".jsonl"):
        pairs = parse_json(path)
    elif ext == ".txt":
        pairs = parse_txt(path)
    else:
        print("пропускаем")
        return []

    print(f"→ {len(pairs)} пар")
    return pairs


def collect_files(root: str) -> list[str]:
    p = Path(root)
    if p.is_file():
        return [str(p)]
    files = []
    for f in sorted(p.rglob("*")):
        if f.is_file() and f.suffix.lower() in SUPPORTED:
            files.append(str(f))
    return files


# ════════════════════════════════════════════════════════════════
#  ГЛАВНАЯ ФУНКЦИЯ
# ════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Конвертер датасетов")
    parser.add_argument("--input",   required=True,  help="Файл или папка")
    parser.add_argument("--output",  default="dataset_out.txt")
    parser.add_argument("--preview", action="store_true", help="Показать 5 примеров")
    parser.add_argument("--limit",   type=int, default=0, help="Лимит пар (0=все)")
    parser.add_argument("--qcol",    default="",  help="Название колонки вопроса")
    parser.add_argument("--acol",    default="",  help="Название колонки ответа")
    parser.add_argument("--min_len", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=800)
    args = parser.parse_args()

    # переопределяем колонки если указаны вручную
    if args.qcol:
        QUESTION_COLS.insert(0, args.qcol.lower())
    if args.acol:
        ANSWER_COLS.insert(0, args.acol.lower())

    files = collect_files(args.input)
    print(f"\n[Converter] найдено файлов: {len(files)}\n")

    all_pairs = []
    for path in files:
        pairs = detect_and_parse(path)
        # фильтрация по длине
        pairs = [(q, a) for q, a in pairs
                 if args.min_len <= len(q) <= args.max_len
                 and args.min_len <= len(a) <= args.max_len]
        all_pairs.extend(pairs)

    # убираем дубли
    seen = set()
    unique = []
    for q, a in all_pairs:
        key = q[:60] + "|" + a[:60]
        if key not in seen:
            seen.add(key)
            unique.append((q, a))

    if args.limit:
        unique = unique[:args.limit]

    print(f"\n{'━'*50}")
    print(f"  Всего уникальных пар: {len(unique)}")
    print(f"{'━'*50}")

    # превью
    if args.preview or not unique:
        print("\nПервые 5 пар:")
        for q, a in unique[:5]:
            print(f"  USER: {q[:80]}")
            print(f"  BOT:  {a[:80]}")
            print()
        if not args.preview:
            return

    # сохранение
    with open(args.output, "w", encoding="utf-8") as f:
        for q, a in unique:
            f.write(f"<USER>: {q}\n")
            f.write(f"<BOT>: {a}\n")

    print(f"  Сохранено → {args.output}")

    if len(unique) < 100:
        print("  ⚠️  Мало данных, рекомендуется 500+")
    else:
        print("  ✅ Готово к обучению!")


if __name__ == "__main__":
    main()
