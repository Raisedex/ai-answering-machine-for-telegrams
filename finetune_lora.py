"""
Дообучение стиля через LoRA поверх Qwen/Mistral/Llama.

Запускай когда накопится 50+ диалогов в style_data.jsonl:
  python3 finetune_lora.py

После обучения появится папка lora_adapter/ —
бот автоматически подхватит её при следующем запуске.

ВАЖНО: для этого нужна HuggingFace версия модели (не GGUF).
Укажи её в MODEL_ID ниже.
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader

# ── проверка зависимостей ────────────────────────────────────────
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
except ImportError:
    print("❌ Установи зависимости:")
    print("   pip3 install transformers peft accelerate")
    exit(1)


# ════════════════════════════════════════════════════════════════
#  Настройки — измени под себя
# ════════════════════════════════════════════════════════════════

# HuggingFace ID модели (должен совпадать с твоим GGUF)
MODEL_ID      = "Qwen/Qwen2.5-7B-Instruct"

STYLE_DATA    = "style_data.jsonl"    # накопленные диалоги
LORA_OUT      = "lora_adapter"        # куда сохранить адаптер
EPOCHS        = 3
BATCH_SIZE    = 2
LR            = 2e-4
MAX_LEN       = 256
MIN_PAIRS     = 50                    # минимум диалогов для обучения


# ════════════════════════════════════════════════════════════════
#  Датасет
# ════════════════════════════════════════════════════════════════
class StyleDataset(Dataset):
    def __init__(self, pairs: list[dict], tokenizer, max_len: int):
        self.samples = []
        for p in pairs:
            # формат chatml
            text = (
                f"<|im_start|>user\n{p['user']}<|im_end|>\n"
                f"<|im_start|>assistant\n{p['bot']}<|im_end|>"
            )
            ids = tokenizer.encode(
                text,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )[0]
            self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_fn(batch):
    max_len = max(x.size(0) for x in batch)
    padded  = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, x in enumerate(batch):
        padded[i, :x.size(0)] = x
    return padded


# ════════════════════════════════════════════════════════════════
#  Загрузка данных
# ════════════════════════════════════════════════════════════════
def load_style_data(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    pairs.append(json.loads(line))
                except Exception:
                    continue
    return pairs


# ════════════════════════════════════════════════════════════════
#  Обучение
# ════════════════════════════════════════════════════════════════
def finetune():
    print("\n" + "━"*50)
    print("  🧠 LoRA дообучение стиля")
    print("━"*50)

    # ── загрузка данных ──────────────────────────────────────────
    pairs = load_style_data(STYLE_DATA)
    print(f"  Диалогов в {STYLE_DATA}: {len(pairs)}")

    if len(pairs) < MIN_PAIRS:
        print(f"\n⚠️  Мало данных! Нужно минимум {MIN_PAIRS} диалогов.")
        print(f"   Сейчас: {len(pairs)}. Продолжай общаться с ботом.")
        return

    # ── устройство ───────────────────────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"  Устройство: {device}")

    # ── токенизатор и модель ─────────────────────────────────────
    print(f"\n  Загружаю {MODEL_ID} ...")
    print("  (первый раз скачается с HuggingFace ~14GB, потом из кэша)\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    # ── LoRA конфиг ──────────────────────────────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,                          # ранг: чем больше, тем гибче (и тяжелее)
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Всего параметров:     {total_params:,}")
    print(f"  Обучаемых (LoRA):     {trainable_params:,} "
          f"({100*trainable_params/total_params:.2f}%)\n")

    # ── датасет ──────────────────────────────────────────────────
    dataset = StyleDataset(pairs, tokenizer, MAX_LEN)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
    )

    # ── обучение ─────────────────────────────────────────────────
    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out  = model(batch, labels=batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"  Epoch {epoch}/{EPOCHS} | loss = {avg:.4f}")

    # ── сохранение ───────────────────────────────────────────────
    model.save_pretrained(LORA_OUT)
    tokenizer.save_pretrained(LORA_OUT)
    print(f"\n✅ LoRA адаптер сохранён → {LORA_OUT}/")
    print("   Перезапусти бота чтобы применить новый стиль.")


if __name__ == "__main__":
    finetune()
