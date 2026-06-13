"""
Простой BPE-токенизатор, обученный на твоих данных.
Специальные токены:
  <PAD>=0  <UNK>=1  <BOS>=2  <EOS>=3
  <USER>=4  <BOT>=5  <SEP>=6
"""

import re
import json
import os
from collections import Counter
from config import VOCAB_SIZE


SPECIAL_TOKENS = {
    "<PAD>": 0,
    "<UNK>": 1,
    "<BOS>": 2,
    "<EOS>": 3,
    "<USER>": 4,
    "<BOT>": 5,
    "<SEP>": 6,
}

SPECIAL_IDS = {v: k for k, v in SPECIAL_TOKENS.items()}


def _basic_tokenize(text: str) -> list[str]:
    """Разбивает текст на слова/символы."""
    return re.findall(r"\w+|[^\w\s]|\s+", text, flags=re.UNICODE)


class Tokenizer:
    def __init__(self):
        self.vocab: dict[str, int] = dict(SPECIAL_TOKENS)
        self.inv_vocab: dict[int, str] = dict(SPECIAL_IDS)
        self._trained = False

    # ── обучение ────────────────────────────────────────────────
    def train(self, texts: list[str], vocab_size: int = VOCAB_SIZE):
        tokens = []
        for t in texts:
            tokens.extend(_basic_tokenize(t))

        freq = Counter(tokens)
        # берём самые частые токены до vocab_size - len(SPECIAL_TOKENS)
        limit = vocab_size - len(SPECIAL_TOKENS)
        for tok, _ in freq.most_common(limit):
            if tok not in self.vocab:
                idx = len(self.vocab)
                self.vocab[tok] = idx
                self.inv_vocab[idx] = tok

        self._trained = True
        print(f"[Tokenizer] vocab size = {len(self.vocab)}")

    # ── encode / decode ─────────────────────────────────────────
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        unk = self.vocab["<UNK>"]
        ids = [self.vocab.get(t, unk) for t in _basic_tokenize(text)]
        if add_bos:
            ids = [self.vocab["<BOS>"]] + ids
        if add_eos:
            ids = ids + [self.vocab["<EOS>"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        parts = []
        for i in ids:
            tok = self.inv_vocab.get(i, "<UNK>")
            if tok in SPECIAL_TOKENS:
                continue
            parts.append(tok)
        return "".join(parts)

    # ── сохранение / загрузка ───────────────────────────────────
    def save(self, path: str = "tokenizer.json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab}, f, ensure_ascii=False)
        print(f"[Tokenizer] saved → {path}")

    def load(self, path: str = "tokenizer.json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = {k: int(v) for k, v in data["vocab"].items()}
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self._trained = True
        print(f"[Tokenizer] loaded from {path}, vocab={len(self.vocab)}")

    def __len__(self):
        return len(self.vocab)
