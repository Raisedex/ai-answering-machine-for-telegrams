"""
Обучение джарвис на нескольких датасетах одновременно.

Датасеты настраиваются в config.py в переменной DATASETS.
Каждый датасет имеет вес — чем выше вес, тем больше влияние на модель.

Форматы файлов:
  chat_history.txt  — твоя переписка (формат <USER>: / <BOT>:)
  physics.txt       — вопросы по физике
  math.txt          — задачи по математике
  coding.txt        — вопросы по программированию
"""

import os
import math
import random
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

from config import (
    HISTORY_FILE, MODEL_PATH, TRAIN_EPOCHS,
    MAX_SEQ_LEN, VOCAB_SIZE, DATASETS,
)
from tokenizer import Tokenizer
from model import джарвис


# ────────────────────────────────────────────────────────────────
def load_history(path: str) -> list[str]:
    """Читает файл истории и возвращает список строк."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Файл '{path}' не найден!\n"
            "Создай файл в формате:\n"
            "  <USER>: вопрос\n"
            "  <BOT>: ответ\n"
        )
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    return lines


def build_pairs(lines: list[str], source: str = "") -> list[tuple[str, str]]:
    """Строит пары (запрос → ответ) из диалога."""
    pairs = []
    for i in range(len(lines) - 1):
        if lines[i].startswith("<USER>:") and lines[i + 1].startswith("<BOT>:"):
            user_text = lines[i][len("<USER>:"):].strip()
            bot_text  = lines[i + 1][len("<BOT>:"):].strip()
            pairs.append((user_text, bot_text))
    return pairs


def load_all_datasets() -> tuple[list[tuple[str, str]], list[float]]:
    """
    Загружает все датасеты из DATASETS и возвращает:
      - список всех пар (вопрос, ответ)
      - список весов для каждой пары (для WeightedRandomSampler)
    """
    all_pairs:   list[tuple[str, str]] = []
    all_weights: list[float]           = []

    print(f"\n{'━'*50}")
    print(f"  Загрузка датасетов")
    print(f"{'━'*50}")

    for dataset in DATASETS:
        path   = dataset["path"]
        weight = dataset.get("weight", 1.0)
        name   = dataset.get("name", os.path.basename(path))

        if not os.path.exists(path):
            print(f"  ⚠️  {name}: файл не найден → пропускаем ({path})")
            continue

        lines = load_history(path)
        pairs = build_pairs(lines, source=name)

        if not pairs:
            print(f"  ⚠️  {name}: пар не найдено → пропускаем")
            continue

        all_pairs.extend(pairs)
        all_weights.extend([weight] * len(pairs))

        print(f"  ✓ {name:<20} {len(pairs):>6} пар  (вес={weight})")

    print(f"{'━'*50}")
    print(f"  Итого: {len(all_pairs)} пар из {len(DATASETS)} датасетов")
    print(f"{'━'*50}\n")

    if not all_pairs:
        raise ValueError("Ни один датасет не загружен! Проверь пути в DATASETS.")

    return all_pairs, all_weights


# ────────────────────────────────────────────────────────────────
class DialogDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tokenizer: Tokenizer):
        self.samples = []
        sep  = tokenizer.vocab["<SEP>"]
        bos  = tokenizer.vocab["<BOS>"]
        eos  = tokenizer.vocab["<EOS>"]
        user = tokenizer.vocab["<USER>"]
        bot  = tokenizer.vocab["<BOT>"]

        for u_text, b_text in pairs:
            u_ids = tokenizer.encode(u_text)
            b_ids = tokenizer.encode(b_text)
            # формат: BOS USER u_ids SEP BOT b_ids EOS
            seq = [bos, user] + u_ids + [sep, bot] + b_ids + [eos]
            if len(seq) <= MAX_SEQ_LEN:
                self.samples.append(seq)

        print(f"[Dataset] образцов: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = self.samples[idx]
        x = torch.tensor(seq[:-1], dtype=torch.long)
        y = torch.tensor(seq[1:],  dtype=torch.long)
        return x, y


def collate_fn(batch):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    xs_pad = torch.zeros(len(xs), max_len, dtype=torch.long)
    ys_pad = torch.zeros(len(ys), max_len, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        xs_pad[i, :x.size(0)] = x
        ys_pad[i, :y.size(0)] = y
    return xs_pad, ys_pad


# ────────────────────────────────────────────────────────────────
def train(history_path: str = HISTORY_FILE):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[Train] устройство: {device}")

    # ── загружаем все датасеты ───────────────────────────────────
    pairs, weights = load_all_datasets()

    # ── токенизатор обучается на ВСЕХ текстах сразу ─────────────
    tok = Tokenizer()
    all_texts = [u + " " + b for u, b in pairs]
    tok.train(all_texts, vocab_size=VOCAB_SIZE)
    tok.save("tokenizer.json")

    # ── разбивка train/val ───────────────────────────────────────
    combined = list(zip(pairs, weights))
    random.shuffle(combined)
    pairs, weights = zip(*combined)
    pairs, weights = list(pairs), list(weights)

    split       = int(len(pairs) * 0.9)
    train_pairs = pairs[:split]
    train_w     = weights[:split]
    val_pairs   = pairs[split:] or pairs[:10]

    train_ds = DialogDataset(train_pairs, tok)
    val_ds   = DialogDataset(val_pairs,   tok)

    # WeightedRandomSampler — чаще берёт примеры с большим весом
    sampler = WeightedRandomSampler(
        weights=train_w[:len(train_ds)],
        num_samples=len(train_ds),
        replacement=True,
    )

    train_dl = DataLoader(train_ds, batch_size=2, sampler=sampler,
                          collate_fn=collate_fn, num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=2, shuffle=False,
                          collate_fn=collate_fn, num_workers=0)

    # ── модель ──────────────────────────────────────────────────
    model = джарвис(vocab_size=len(tok)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAIN_EPOCHS * len(train_dl)
    )

    best_val_loss = float("inf")

    # ▼ МЕСТО 1 — scaler объявляется один раз перед циклом
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        train_loss = 0.0

        # ▼ БЫЛО: for x, y in train_dl:
        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{TRAIN_EPOCHS}", unit="batch")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _, loss = model(x, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "avg":  f"{train_loss / (pbar.n + 1):.4f}",
            })



        train_loss /= len(train_dl)

        # ── val ──────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss += loss.item()
        val_loss /= len(val_dl)
        ppl = math.exp(min(val_loss, 20))

        print(
            f"Epoch {epoch:3d}/{TRAIN_EPOCHS} | "
            f"train={train_loss:.4f} | val={val_loss:.4f} | ppl={ppl:.1f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(MODEL_PATH)
            print(f"  ✓ лучшая модель сохранена (val={val_loss:.4f})")

    print("\n[Train] обучение завершено!")
    return model, tok


# ────────────────────────────────────────────────────────────────
def online_train_step(
    model: джарвис,
    tok:   Tokenizer,
    user_text: str,
    bot_text:  str,
    steps: int = 3,
    lr: float = 5e-5,
):
    """Быстрое дообучение на одном новом примере."""
    device = next(model.parameters()).device
    sep  = tok.vocab["<SEP>"]
    bos  = tok.vocab["<BOS>"]
    eos  = tok.vocab["<EOS>"]
    user = tok.vocab["<USER>"]
    bot  = tok.vocab["<BOT>"]

    u_ids = tok.encode(user_text)
    b_ids = tok.encode(bot_text)
    seq = [bos, user] + u_ids + [sep, bot] + b_ids + [eos]

    if len(seq) > MAX_SEQ_LEN:
        return  # слишком длинно — пропускаем

    x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([seq[1:]],  dtype=torch.long, device=device)

    model.train()
    opt = optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()


if __name__ == "__main__":
    train()