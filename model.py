"""
Мини-GPT ~5M параметров.

Архитектура:
  Token Embedding + Positional Encoding
  → N × TransformerBlock (Multi-Head Attention + FFN)
  → LayerNorm → Linear head

При vocab=12000, d=256, heads=8, layers=6, ff=512:
  Embeddings : 12000 × 256          = 3 072 000
  Pos embed  :  256  × 256          =    65 536
  Per layer  : Attn(256²×4) + FFN(256×512×2) + norms
             = 262144 + 262144 + ~1024 ≈ 525 312
  6 layers   : 3 151 872
  Head (tied): ~0 (веса разделены с embedding)
  ─────────────────────────────────────────────
  Итого      : ≈ 6.3M  (tied embeddings → ~3.2M уникальных)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    VOCAB_SIZE, D_MODEL, N_HEADS, N_LAYERS,
    D_FF, MAX_SEQ_LEN, DROPOUT,
)


# ────────────────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert D_MODEL % N_HEADS == 0
        self.d_head = D_MODEL // N_HEADS
        self.qkv    = nn.Linear(D_MODEL, 3 * D_MODEL, bias=False)
        self.proj   = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.drop   = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def split(t):
            return t.view(B, T, N_HEADS, self.d_head).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)

        # causal mask
        scale = math.sqrt(self.d_head)
        attn = (q @ k.transpose(-2, -1)) / scale           # B,H,T,T

        causal = torch.tril(torch.ones(T, T, device=x.device)).bool()
        attn = attn.masked_fill(~causal, float("-inf"))

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_MODEL, D_FF),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_FF, D_MODEL),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(D_MODEL)
        self.attn = MultiHeadAttention()
        self.ln2  = nn.LayerNorm(D_MODEL)
        self.ff   = FeedForward()

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


# ────────────────────────────────────────────────────────────────
class джарвис(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Embedding(MAX_SEQ_LEN, D_MODEL)
        self.drop    = nn.Dropout(DROPOUT)
        self.blocks  = nn.ModuleList([TransformerBlock() for _ in range(N_LAYERS)])
        self.ln_f    = nn.LayerNorm(D_MODEL)
        # tied head — экономит параметры
        self.head    = nn.Linear(D_MODEL, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        self._init_weights()
        n = sum(p.numel() for p in self.parameters())
        print(f"[джарвис] параметров: {n:,}")

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= MAX_SEQ_LEN, f"Последовательность слишком длинная: {T}"

        pos  = torch.arange(T, device=idx.device)
        x    = self.drop(self.tok_emb(idx) + self.pos_emb(pos))

        for block in self.blocks:
            x = block(x)

        x    = self.ln_f(x)
        logits = self.head(x)           # B, T, V

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=0,         # PAD
            )
        return logits, loss

    # ── генерация ────────────────────────────────────────────────
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new: int = 80,
        temperature: float = 0.85,
        top_k: int = 50,
        top_p: float = 0.92,
        eos_id: int = 3,
    ) -> list[int]:
        self.eval()
        device = next(self.parameters()).device
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        generated = []
        for _ in range(max_new):
            # обрезаем до MAX_SEQ_LEN
            inp = ids[:, -MAX_SEQ_LEN:]
            logits, _ = self(inp)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            # top-k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # top-p (nucleus)
            probs = F.softmax(logits, dim=-1)
            sorted_p, sorted_i = torch.sort(probs, descending=True)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            remove = cum_p - sorted_p > top_p
            sorted_p[remove] = 0
            sorted_p /= sorted_p.sum(dim=-1, keepdim=True)

            next_id = sorted_i.gather(-1, torch.multinomial(sorted_p, 1))
            ids = torch.cat([ids, next_id], dim=-1)
            tok = next_id.item()
            if tok == eos_id:
                break
            generated.append(tok)

        return generated

    # ── сохранение / загрузка ───────────────────────────────────
    def save(self, path: str = "model.pt"):
        torch.save(self.state_dict(), path)
        print(f"[джарвис] сохранено → {path}")

    def load(self, path: str = "model.pt"):
        self.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"[джарвис] загружено ← {path}")
