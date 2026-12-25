"""Exact Leviathan et al. (2023) speculative decoding with lossless rejection sampling."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from llm_spec.tiny_gpt import KVCache, TinyGPT


@dataclass
class SpecDecodeStats:
    """Exact token, forward-pass, acceptance, and rollback counters."""

    generated_tokens: int
    draft_proposed_tokens: int
    draft_accepted_tokens: int
    target_forward_passes: int
    draft_forward_passes: int
    bonus_tokens: int
    kv_rollbacks: int
    rounds: int
    wall_time_ms: float

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed draft tokens accepted by the target model."""
        if self.draft_proposed_tokens == 0:
            return 0.0
        return self.draft_accepted_tokens / self.draft_proposed_tokens

    @property
    def mean_accepted_per_round(self) -> float:
        """Mean number of accepted draft tokens per verification round."""
        if self.rounds == 0:
            return 0.0
        return self.draft_accepted_tokens / self.rounds

    @property
    def tokens_per_target_pass(self) -> float:
        """Mean committed output tokens produced per target forward pass."""
        if self.target_forward_passes == 0:
            return 0.0
        return self.generated_tokens / self.target_forward_passes

    @property
    def tok_per_sec(self) -> float:
        """Observed wall-clock decode throughput in tokens/second."""
        if self.wall_time_ms <= 0.0:
            return 0.0
        return self.generated_tokens / (self.wall_time_ms / 1000.0)


def _logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0 for probability conversion")
    return F.softmax(logits.float() / temperature, dim=-1)


def _sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    idx = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(idx.item())


def residual_distribution(p_probs: torch.Tensor, q_probs: torch.Tensor) -> torch.Tensor:
    """Compute normalized residual distribution ``norm(max(0, p - q))``."""
    diff = torch.clamp(p_probs.float() - q_probs.float(), min=0.0)
    total = float(diff.sum().item())
    if total <= 0.0:
        return p_probs.float() / torch.clamp(p_probs.float().sum(), min=1e-12)
    return diff / total


def rejection_sample_step(
    p_probs: torch.Tensor,
    q_probs: torch.Tensor,
    draft_token: int,
    generator: torch.Generator | None = None,
) -> tuple[bool, int]:
    """One exact Leviathan et al. (2023) lossless rejection sampling step.

    Accepts ``draft_token`` with probability ``min(1, p(x) / q(x))``.
    On rejection, samples from ``norm(max(0, p - q))``.
    The resulting marginal distribution is exactly ``p``.
    """
    p_x = float(p_probs[draft_token].item())
    q_x = float(q_probs[draft_token].item())
    accept_prob = (1.0 if p_x > 0.0 else 0.0) if q_x <= 0.0 else min(1.0, p_x / q_x)

    u = float(torch.rand((), generator=generator, device=p_probs.device).item())
    if u < accept_prob:
        return True, draft_token
    residual = residual_distribution(p_probs, q_probs)
    return False, _sample_from_probs(residual, generator=generator)


def greedy_verify_step(p_logits: torch.Tensor, draft_token: int) -> tuple[bool, int]:
    """Verify a draft token under greedy decoding; guarantees exact target match."""
    target_token = int(torch.argmax(p_logits).item())
    if draft_token == target_token:
        return True, draft_token
    return False, target_token


def target_autoregressive_decode(
    target: TinyGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], SpecDecodeStats]:
    """Run standard KV-cached autoregressive decoding with ``target``."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens <= 0:
        return [], SpecDecodeStats(0, 0, 0, 0, 0, 0, 0, 0, 0.0)

    device = next(target.parameters()).device
    cache = target.allocate_kv_cache(batch_size=1, device=device)

    t0 = time.perf_counter()
    target_passes = 0
    generated: list[int] = []
    with torch.no_grad():
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits = target(prompt_tensor, kv_cache=cache)
        target_passes += 1
        last_logits = logits[0, -1]

        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_tok = int(torch.argmax(last_logits).item())
            else:
                next_tok = _sample_from_probs(
                    _logits_to_probs(last_logits, temperature), generator=generator
                )
            generated.append(next_tok)
            if len(generated) >= max_new_tokens:
                break
            tok_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            logits = target(tok_tensor, kv_cache=cache)
            target_passes += 1
            last_logits = logits[0, -1]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = SpecDecodeStats(
        generated_tokens=len(generated),
        draft_proposed_tokens=0,
        draft_accepted_tokens=0,
        target_forward_passes=target_passes,
        draft_forward_passes=0,
        bonus_tokens=0,
        kv_rollbacks=0,
        rounds=len(generated),
        wall_time_ms=wall_ms,
    )
    return generated, stats


def speculative_decode(
    target: TinyGPT,
    draft: TinyGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    draft_k: int = 4,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], SpecDecodeStats]:
    """Run exact draft-target speculative decoding with KV-cache rollback.

    Invariant maintained at the start of every round:
      - ``seq`` holds all committed tokens ``[0 .. N-1]``.
      - ``target_cache.length == N - 1`` (holds ``seq[0 .. N-2]``).
      - ``draft_pending`` lists trailing committed tokens not yet fed into ``draft_cache``,
        so ``draft_cache.length + len(draft_pending) == N``.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if draft_k < 1:
        raise ValueError("draft_k must be >= 1")
    if max_new_tokens <= 0:
        return [], SpecDecodeStats(0, 0, 0, 0, 0, 0, 0, 0, 0.0)

    device = next(target.parameters()).device
    target_cache: KVCache = target.allocate_kv_cache(batch_size=1, device=device)
    draft_cache: KVCache = draft.allocate_kv_cache(batch_size=1, device=device)

    seq = list(prompt_ids)
    generated: list[int] = []
    draft_proposed = 0
    draft_accepted = 0
    target_passes = 0
    draft_passes = 0
    bonus_tokens = 0
    kv_rollbacks = 0
    rounds = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        if len(seq) > 1:
            prefix = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            target(prefix, kv_cache=target_cache)
            target_passes += 1
            draft(prefix, kv_cache=draft_cache)
            draft_passes += 1
        draft_pending = [seq[-1]]

        while len(generated) < max_new_tokens:
            rounds += 1
            n_committed = len(seq)
            remaining = max_new_tokens - len(generated)
            k = min(draft_k, remaining)

            # 1. Draft proposes k tokens autoregressively.
            draft_tokens: list[int] = []
            draft_probs: list[torch.Tensor] = []
            pending_tensor = torch.tensor([draft_pending], dtype=torch.long, device=device)
            d_logits = draft(pending_tensor, kv_cache=draft_cache)
            draft_passes += 1
            next_d_logits = d_logits[0, -1]

            for step_idx in range(k):
                if temperature <= 0.0:
                    d_tok = int(torch.argmax(next_d_logits).item())
                    q_dist = torch.zeros_like(next_d_logits)
                    q_dist[d_tok] = 1.0
                else:
                    q_dist = _logits_to_probs(next_d_logits, temperature)
                    d_tok = _sample_from_probs(q_dist, generator=generator)
                draft_tokens.append(d_tok)
                draft_probs.append(q_dist)
                if step_idx + 1 < k:
                    tok_t = torch.tensor([[d_tok]], dtype=torch.long, device=device)
                    d_logits = draft(tok_t, kv_cache=draft_cache)
                    draft_passes += 1
                    next_d_logits = d_logits[0, -1]

            draft_proposed += len(draft_tokens)

            # 2. Target verifies [last_committed, d_0, ..., d_{k-1}] in ONE forward pass.
            verify_ids = [seq[-1], *draft_tokens]
            verify_tensor = torch.tensor([verify_ids], dtype=torch.long, device=device)
            t_logits = target(verify_tensor, kv_cache=target_cache)[0]
            target_passes += 1

            # 3. Sequential verification against exact target distribution.
            accepted_count = 0
            rejected_replacement: int | None = None
            for i, d_tok in enumerate(draft_tokens):
                p_logits = t_logits[i]
                if temperature <= 0.0:
                    ok, out_tok = greedy_verify_step(p_logits, d_tok)
                else:
                    p_dist = _logits_to_probs(p_logits, temperature)
                    ok, out_tok = rejection_sample_step(p_dist, draft_probs[i], d_tok, generator)
                if ok:
                    accepted_count += 1
                else:
                    rejected_replacement = out_tok
                    break

            # 4. Commit accepted tokens + replacement/bonus token and roll back caches.
            draft_accepted += accepted_count
            committed_chunk = list(draft_tokens[:accepted_count])

            if rejected_replacement is not None:
                committed_chunk.append(rejected_replacement)
                new_cache_len = n_committed + accepted_count
                if target_cache.length > new_cache_len:
                    target_cache.truncate(new_cache_len)
                    kv_rollbacks += 1
                if draft_cache.length > new_cache_len:
                    draft_cache.truncate(new_cache_len)
                draft_pending = [rejected_replacement]
            else:
                # All k draft tokens were accepted -> sample bonus token from logits[k].
                if len(generated) + len(committed_chunk) < max_new_tokens:
                    bonus_logits = t_logits[k]
                    if temperature <= 0.0:
                        b_tok = int(torch.argmax(bonus_logits).item())
                    else:
                        b_tok = _sample_from_probs(
                            _logits_to_probs(bonus_logits, temperature), generator=generator
                        )
                    committed_chunk.append(b_tok)
                    bonus_tokens += 1
                    draft_pending = [draft_tokens[-1], b_tok]
                else:
                    # Reached max_new_tokens right at the final accepted draft token.
                    draft_pending = [draft_tokens[-1]]

            seq.extend(committed_chunk)
            generated.extend(committed_chunk)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = SpecDecodeStats(
        generated_tokens=len(generated),
        draft_proposed_tokens=draft_proposed,
        draft_accepted_tokens=draft_accepted,
        target_forward_passes=target_passes,
        draft_forward_passes=draft_passes,
        bonus_tokens=bonus_tokens,
        kv_rollbacks=kv_rollbacks,
        rounds=rounds,
        wall_time_ms=wall_ms,
    )
    return generated, stats


def chi_square_p_value(chi2_stat: float, df: int) -> float:
    """Compute upper-tail chi-square p-value without scipy via Wilson-Hilferty."""
    if df <= 0:
        raise ValueError("df must be positive")
    if chi2_stat <= 0.0:
        return 1.0
    # Wilson-Hilferty cube-root normal approximation (accurate for df >= 2).
    z = ((chi2_stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def verify_rejection_sampling_distribution(
    p_probs: list[float],
    q_probs: list[float],
    n_samples: int = 40_000,
    seed: int = 123,
) -> dict[str, float]:
    """Empirically verify rejection sampling matches target distribution ``p``."""
    p_arr = np.asarray(p_probs, dtype=np.float64)
    q_arr = np.asarray(q_probs, dtype=np.float64)
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()

    rng = np.random.default_rng(seed)
    k = len(p_arr)
    draft_samples = rng.choice(k, size=n_samples, p=q_arr)
    u = rng.random(size=n_samples)

    q_sel = q_arr[draft_samples]
    p_sel = p_arr[draft_samples]
    accept_prob = np.where(q_sel > 0.0, np.minimum(1.0, p_sel / np.maximum(q_sel, 1e-30)), 1.0)
    accepted = u < accept_prob

    residual = np.maximum(0.0, p_arr - q_arr)
    res_sum = float(residual.sum())
    counts = np.zeros(k, dtype=np.int64)
    np.add.at(counts, draft_samples[accepted], 1)

    n_rejected = int((~accepted).sum())
    if n_rejected > 0 and res_sum > 0.0:
        res_probs = residual / res_sum
        repl = rng.choice(k, size=n_rejected, p=res_probs)
        np.add.at(counts, repl, 1)

    empirical = counts / float(n_samples)
    tvd = float(0.5 * np.abs(empirical - p_arr).sum())
    expected = p_arr * float(n_samples)
    chi2 = float(((counts - expected) ** 2 / np.maximum(expected, 1e-12)).sum())
    df = k - 1
    p_val = chi_square_p_value(chi2, df)
    expected_accept = float(np.minimum(p_arr, q_arr).sum())
    observed_accept = float(accepted.mean())
    return {
        "n_samples": float(n_samples),
        "tvd": tvd,
        "chi2": chi2,
        "df": float(df),
        "p_value": p_val,
        "expected_accept_rate": expected_accept,
        "observed_accept_rate": observed_accept,
    }
