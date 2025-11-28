# tiny_domain_gpt/model.py
import math
from typing import Optional, List, Dict, Tuple

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).unsqueeze(0).unsqueeze(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        dropout: float,
    ):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        B, T = idx.size()
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    # =================== decoding constraints helpers ===================

    @staticmethod
    def _build_ngram_map(tokens: List[int], n: int) -> Dict[Tuple[int, ...], List[int]]:
        nxt: Dict[Tuple[int, ...], List[int]] = {}
        if len(tokens) < n:
            return nxt
        for i in range(len(tokens) - n + 1):
            context = tuple(tokens[i : i + n - 1])
            nxt_tok = tokens[i + n - 1]
            if context in nxt:
                nxt[context].append(nxt_tok)
            else:
                nxt[context] = [nxt_tok]
        return nxt

    @staticmethod
    def _ban_repeating_ngrams_logits(
        logits_row: torch.Tensor, prev_tokens: List[int], n: int
    ):
        if n <= 1 or len(prev_tokens) < n - 1:
            return
        ngram_map = TinyGPT._build_ngram_map(prev_tokens, n)
        context = tuple(prev_tokens[-(n - 1) :])
        if context in ngram_map:
            banned = set(ngram_map[context])
            if banned:
                idx = torch.tensor(list(banned), device=logits_row.device)
                logits_row.index_fill_(0, idx, float("-inf"))

    @staticmethod
    def _apply_repetition_penalty(
        logits_row: torch.Tensor, prev_tokens: List[int], penalty: float
    ):
        if penalty is None or penalty <= 1.0 or len(prev_tokens) == 0:
            return
        uniq = torch.tensor(list(set(prev_tokens)), device=logits_row.device)
        vals = logits_row.index_select(0, uniq)
        pos_mask = vals > 0
        vals = torch.where(pos_mask, vals / penalty, vals * penalty)
        logits_row.index_copy_(0, uniq, vals)

    # =============================== generate ===============================

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        no_repeat_ngram_size: int = 0,
        repetition_penalty: float = 1.0,
    ):
       
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # (B,V)

            # constraints (batch=1)
            row = logits[0]
            if repetition_penalty and repetition_penalty > 1.0:
                prev = idx[0].tolist()
                self._apply_repetition_penalty(row, prev, repetition_penalty)
            if no_repeat_ngram_size and no_repeat_ngram_size > 0:
                prev = idx[0].tolist()
                self._ban_repeating_ngrams_logits(row, prev, no_repeat_ngram_size)

            # temperature
            logits = logits / max(temperature, 1e-6)

            # top-k
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                thresh = v[:, -1].unsqueeze(-1)
                logits = torch.where(
                    logits < thresh, torch.full_like(logits, float("-inf")), logits
                )

            # top-p
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                cprobs = probs.cumsum(dim=-1)
                mask = cprobs > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits = torch.where(
                    mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits
                )
                logits = torch.zeros_like(logits).scatter(-1, sorted_indices, sorted_logits)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
