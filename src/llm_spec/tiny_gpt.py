"""Self-contained decoder-only GPT with explicit KV cache and tree-mask support."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GPTConfig:
    """Architectural configuration for ``TinyGPT``."""

    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    max_seq_len: int = 512
    mlp_ratio: int = 4
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        out: torch.Tensor = x * rms * self.weight
        return out


class KVCache:
    """Pre-allocated KV cache supporting O(1) rollback and tree-path compaction."""

    def __init__(
        self,
        n_layer: int,
        batch_size: int,
        n_head: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_layer = n_layer
        self.batch_size = batch_size
        self.n_head = n_head
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self.k_cache: list[torch.Tensor] = [
            torch.empty((batch_size, n_head, max_seq_len, head_dim), dtype=dtype, device=device)
            for _ in range(n_layer)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty((batch_size, n_head, max_seq_len, head_dim), dtype=dtype, device=device)
            for _ in range(n_layer)
        ]
        self._length = 0

    @property
    def length(self) -> int:
        """Number of valid committed token slots currently in the cache."""
        return self._length

    def write(self, layer_idx: int, start: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write key/value tensors of shape ``[B, H, T, D]`` starting at ``start``."""
        end = start + int(k.shape[2])
        if end > self.max_seq_len:
            raise ValueError(f"KV cache overflow: {end} > {self.max_seq_len}")
        self.k_cache[layer_idx][:, :, start:end, :] = k
        self.v_cache[layer_idx][:, :, start:end, :] = v

    def get(self, layer_idx: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return views of keys and values for slots ``[0, end)``."""
        return (
            self.k_cache[layer_idx][:, :, :end, :],
            self.v_cache[layer_idx][:, :, :end, :],
        )

    def advance(self, n_tokens: int) -> None:
        """Advance the logical cache length after writing all layers."""
        new_len = self._length + n_tokens
        if new_len < 0 or new_len > self.max_seq_len:
            raise ValueError(f"Invalid KV cache length {new_len} (max={self.max_seq_len})")
        self._length = new_len

    def truncate(self, new_len: int) -> None:
        """Roll back the cache cursor to ``new_len`` in O(1)."""
        if new_len < 0 or new_len > self._length:
            raise ValueError(f"Cannot truncate KV cache from {self._length} to {new_len}")
        self._length = new_len

    def compact_suffix(self, prefix_len: int, node_indices: list[int]) -> None:
        """Compact selected tree nodes into contiguous slots after ``prefix_len``."""
        if prefix_len < 0 or prefix_len + len(node_indices) > self.max_seq_len:
            raise ValueError("Invalid compaction bounds")
        if not node_indices:
            self._length = prefix_len
            return
        src_idx = torch.tensor(
            [prefix_len + i for i in node_indices],
            dtype=torch.long,
            device=self.device,
        )
        dst_end = prefix_len + len(node_indices)
        for layer_idx in range(self.n_layer):
            selected_k = self.k_cache[layer_idx].index_select(2, src_idx).clone()
            selected_v = self.v_cache[layer_idx].index_select(2, src_idx).clone()
            self.k_cache[layer_idx][:, :, prefix_len:dst_end, :] = selected_k
            self.v_cache[layer_idx][:, :, prefix_len:dst_end, :] = selected_v
        self._length = dst_end

    def clone(self) -> KVCache:
        """Return a deep copy of the cache up to its current length."""
        copied = KVCache(
            n_layer=self.n_layer,
            batch_size=self.batch_size,
            n_head=self.n_head,
            max_seq_len=self.max_seq_len,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        if self._length > 0:
            for layer_idx in range(self.n_layer):
                copied.k_cache[layer_idx][:, :, : self._length, :] = self.k_cache[layer_idx][
                    :, :, : self._length, :
                ]
                copied.v_cache[layer_idx][:, :, : self._length, :] = self.v_cache[layer_idx][
                    :, :, : self._length, :
                ]
        copied._length = self._length
        return copied

    def reset(self) -> None:
        """Clear logical contents without reallocating storage."""
        self._length = 0


class CausalSelfAttention(nn.Module):
    """Multi-head attention with optional KV cache and arbitrary boolean mask."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        kv_cache: KVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=-1)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            start = kv_cache.length
            kv_cache.write(layer_idx, start, k, v)
            k_full, v_full = kv_cache.get(layer_idx, start + seq_len)
        else:
            start = 0
            k_full, v_full = k, v

        total_len = int(k_full.shape[2])
        scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            mask = attn_mask
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(~mask.to(dtype=torch.bool, device=x.device), float("-inf"))
        elif seq_len > 1 or start == 0:
            q_pos = torch.arange(start, start + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            causal = k_pos <= q_pos
            scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_full)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        proj: torch.Tensor = self.proj(out)
        return proj


class MLP(nn.Module):
    """Feed-forward network with GELU activation."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        hidden = cfg.d_model * cfg.mlp_ratio
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.fc2(F.gelu(self.fc1(x)))
        return out


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        kv_cache: KVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), layer_idx=layer_idx, kv_cache=kv_cache, attn_mask=attn_mask)
        x = x + self.mlp(self.ln2(x))
        out: torch.Tensor = x
        return out


class TinyGPT(nn.Module):
    """Decoder-only GPT supporting incremental KV cache and tree verification."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Count unique trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def allocate_kv_cache(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        """Allocate a fresh KV cache sized to this model."""
        param = next(self.parameters())
        return KVCache(
            n_layer=self.cfg.n_layer,
            batch_size=batch_size,
            n_head=self.cfg.n_head,
            max_seq_len=self.cfg.max_seq_len,
            head_dim=self.cfg.head_dim,
            dtype=dtype if dtype is not None else param.dtype,
            device=device if device is not None else param.device,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: KVCache | None = None,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a forward pass and return logits ``[B, T, vocab_size]``."""
        _, seq_len = input_ids.shape
        if positions is None:
            start = kv_cache.length if kv_cache is not None else 0
            if start + seq_len > self.cfg.max_seq_len:
                raise ValueError(
                    f"Sequence length {start + seq_len} exceeds max_seq_len={self.cfg.max_seq_len}"
                )
            pos = torch.arange(start, start + seq_len, device=input_ids.device).unsqueeze(0)
        else:
            if int(positions.max().item()) >= self.cfg.max_seq_len:
                raise ValueError(
                    f"Position {int(positions.max().item())} >= max_seq_len={self.cfg.max_seq_len}"
                )
            pos = positions.unsqueeze(0) if positions.dim() == 1 else positions

        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for layer_idx, block in enumerate(self.blocks):
            x = block(x, layer_idx=layer_idx, kv_cache=kv_cache, attn_mask=attn_mask)
        if kv_cache is not None:
            kv_cache.advance(seq_len)
        logits: torch.Tensor = self.lm_head(self.ln_f(x))
        return logits


def make_synthetic_training_batch(
    vocab_size: int = 256,
    batch_size: int = 32,
    seq_len: int = 48,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate structured synthetic token sequences for local draft/target pairing.

    Sequences blend repeating grammar motifs (structured JSON/code-like token
    spans) with controlled random transitions so a small trained draft model
    achieves realistic partial agreement with the target model.
    """
    gen = torch.Generator().manual_seed(seed)
    motifs = [
        [10, 11, 12, 13, 14, 15, 16, 17],
        [20, 21, 22, 23, 24, 25, 22, 23],
        [30, 31, 32, 33, 34, 35, 36, 37],
        [40, 41, 42, 43, 44, 45, 46, 47],
        [50, 51, 52, 53, 54, 55, 56, 57],
        [60, 61, 62, 63, 64, 65, 66, 67],
    ]
    rows: list[list[int]] = []
    for _ in range(batch_size):
        row: list[int] = []
        while len(row) < seq_len + 1:
            choice = int(torch.randint(0, len(motifs) + 2, (1,), generator=gen).item())
            if choice < len(motifs):
                motif = list(motifs[choice])
                # Occasional single-token mutation so entropy is non-trivial.
                if int(torch.randint(0, 4, (1,), generator=gen).item()) == 0:
                    mut_idx = int(torch.randint(0, len(motif), (1,), generator=gen).item())
                    motif[mut_idx] = int(
                        torch.randint(70, min(140, vocab_size), (1,), generator=gen).item()
                    )
                row.extend(motif)
            else:
                span = torch.randint(1, min(120, vocab_size), (4,), generator=gen).tolist()
                row.extend(int(t) for t in span)
        rows.append(row[: seq_len + 1])
    data = torch.tensor(rows, dtype=torch.long)
    return data[:, :-1], data[:, 1:]


def train_paired_models(
    seed: int = 42,
    vocab_size: int = 160,
    target_steps: int = 70,
    draft_steps: int = 45,
    max_seq_len: int = 256,
) -> tuple[TinyGPT, TinyGPT]:
    """Train a tiny target GPT and a smaller distilled draft GPT offline in seconds."""
    torch.manual_seed(seed)
    target_cfg = GPTConfig(
        vocab_size=vocab_size,
        n_layer=4,
        n_head=4,
        d_model=128,
        max_seq_len=max_seq_len,
    )
    draft_cfg = GPTConfig(
        vocab_size=vocab_size,
        n_layer=2,
        n_head=2,
        d_model=64,
        max_seq_len=max_seq_len,
    )
    target = TinyGPT(target_cfg)
    draft = TinyGPT(draft_cfg)

    opt_t = torch.optim.AdamW(target.parameters(), lr=4e-3)
    target.train()
    for step in range(target_steps):
        x, y = make_synthetic_training_batch(
            vocab_size=vocab_size,
            batch_size=24,
            seq_len=40,
            seed=seed + step,
        )
        logits = target(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        opt_t.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt_t.step()
    target.eval()

    # Distill the draft on the target's soft distribution plus hard labels.
    opt_d = torch.optim.AdamW(draft.parameters(), lr=5e-3)
    draft.train()
    for step in range(draft_steps):
        x, y = make_synthetic_training_batch(
            vocab_size=vocab_size,
            batch_size=24,
            seq_len=40,
            seed=seed + 1000 + step,
        )
        with torch.no_grad():
            t_logits = target(x)
            t_probs = F.softmax(t_logits, dim=-1)
        d_logits = draft(x)
        d_log_probs = F.log_softmax(d_logits, dim=-1)
        kl = F.kl_div(
            d_log_probs.reshape(-1, vocab_size),
            t_probs.reshape(-1, vocab_size),
            reduction="batchmean",
        )
        ce = F.cross_entropy(d_logits.reshape(-1, vocab_size), y.reshape(-1))
        loss = 0.7 * kl + 0.3 * ce
        opt_d.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt_d.step()
    draft.eval()
    return target, draft
