"""Zero-draft-model n-gram / prompt-lookup speculative decoding."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from llm_spec.speculative import _logits_to_probs, _sample_from_probs, greedy_verify_step
from llm_spec.tiny_gpt import KVCache, TinyGPT


@dataclass
class PromptLookupStats:
    """Counters for prompt-lookup speculative decoding."""

    generated_tokens: int
    draft_proposed_tokens: int
    draft_accepted_tokens: int
    target_forward_passes: int
    lookup_hits: int
    lookup_misses: int
    bonus_tokens: int
    kv_rollbacks: int
    rounds: int
    wall_time_ms: float

    @property
    def acceptance_rate(self) -> float:
        if self.draft_proposed_tokens == 0:
            return 0.0
        return self.draft_accepted_tokens / self.draft_proposed_tokens

    @property
    def hit_rate(self) -> float:
        total = self.lookup_hits + self.lookup_misses
        return 0.0 if total == 0 else self.lookup_hits / total

    @property
    def tokens_per_target_pass(self) -> float:
        if self.target_forward_passes == 0:
            return 0.0
        return self.generated_tokens / self.target_forward_passes

    @property
    def tok_per_sec(self) -> float:
        if self.wall_time_ms <= 0.0:
            return 0.0
        return self.generated_tokens / (self.wall_time_ms / 1000.0)


def find_ngram_continuation(
    seq: list[int],
    max_ngram: int = 4,
    min_ngram: int = 2,
    max_draft_len: int = 6,
) -> list[int]:
    """Find the most recent continuation matching the longest suffix n-gram in ``seq``.

    Tries n-gram sizes from ``max_ngram`` down to ``min_ngram``. Searches backward
    so recent edits/definitions in the context take precedence. Returns an empty
    list when no match exists.
    """
    n_seq = len(seq)
    if n_seq < min_ngram + 1 or max_draft_len <= 0:
        return []

    upper_n = min(max_ngram, n_seq - 1)
    for ngram in range(upper_n, min_ngram - 1, -1):
        needle = seq[n_seq - ngram :]
        search_end = n_seq - ngram
        for start in range(search_end - 1, -1, -1):
            if start + ngram <= search_end and seq[start : start + ngram] == needle:
                cont_start = start + ngram
                cont_end = min(cont_start + max_draft_len, n_seq)
                if cont_end > cont_start:
                    return seq[cont_start:cont_end]
    return []


def _deterministic_rejection_step(
    p_probs: torch.Tensor,
    draft_token: int,
    generator: torch.Generator | None = None,
) -> tuple[bool, int]:
    """Exact lossless rejection sampling for a one-hot proposal ``q = 1_{draft_token}``."""
    p_x = float(p_probs[draft_token].item())
    u = float(torch.rand((), generator=generator, device=p_probs.device).item())
    if u < p_x:
        return True, draft_token
    residual = p_probs.clone()
    residual[draft_token] = 0.0
    total = float(residual.sum().item())
    if total <= 0.0:
        return True, draft_token
    return False, _sample_from_probs(residual / total, generator=generator)


def prompt_lookup_decode(
    target: TinyGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    max_ngram: int = 4,
    min_ngram: int = 2,
    max_draft_len: int = 6,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], PromptLookupStats]:
    """Run zero-draft-model prompt-lookup speculative decoding with KV-cache rollback."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens <= 0:
        return [], PromptLookupStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0)

    device = next(target.parameters()).device
    target_cache: KVCache = target.allocate_kv_cache(batch_size=1, device=device)

    seq = list(prompt_ids)
    generated: list[int] = []
    draft_proposed = 0
    draft_accepted = 0
    target_passes = 0
    lookup_hits = 0
    lookup_misses = 0
    bonus_tokens = 0
    kv_rollbacks = 0
    rounds = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        if len(seq) > 1:
            prefix = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            target(prefix, kv_cache=target_cache)
            target_passes += 1

        while len(generated) < max_new_tokens:
            rounds += 1
            n_committed = len(seq)
            remaining = max_new_tokens - len(generated)
            draft_tokens = find_ngram_continuation(
                seq,
                max_ngram=max_ngram,
                min_ngram=min_ngram,
                max_draft_len=min(max_draft_len, remaining),
            )
            if draft_tokens:
                lookup_hits += 1
                draft_proposed += len(draft_tokens)
            else:
                lookup_misses += 1

            verify_ids = [seq[-1], *draft_tokens]
            verify_tensor = torch.tensor([verify_ids], dtype=torch.long, device=device)
            t_logits = target(verify_tensor, kv_cache=target_cache)[0]
            target_passes += 1

            accepted_count = 0
            rejected_replacement: int | None = None
            for i, d_tok in enumerate(draft_tokens):
                p_logits = t_logits[i]
                if temperature <= 0.0:
                    ok, out_tok = greedy_verify_step(p_logits, d_tok)
                else:
                    p_dist = _logits_to_probs(p_logits, temperature)
                    ok, out_tok = _deterministic_rejection_step(p_dist, d_tok, generator)
                if ok:
                    accepted_count += 1
                else:
                    rejected_replacement = out_tok
                    break

            draft_accepted += accepted_count
            committed = list(draft_tokens[:accepted_count])

            if rejected_replacement is not None:
                committed.append(rejected_replacement)
                new_cache_len = n_committed + accepted_count
                if target_cache.length > new_cache_len:
                    target_cache.truncate(new_cache_len)
                    kv_rollbacks += 1
            elif len(generated) + len(committed) < max_new_tokens:
                b_logits = t_logits[len(draft_tokens)]
                if temperature <= 0.0:
                    b_tok = int(torch.argmax(b_logits).item())
                else:
                    b_tok = _sample_from_probs(
                        _logits_to_probs(b_logits, temperature), generator=generator
                    )
                committed.append(b_tok)
                if draft_tokens:
                    bonus_tokens += 1

            seq.extend(committed)
            generated.extend(committed)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = PromptLookupStats(
        generated_tokens=len(generated),
        draft_proposed_tokens=draft_proposed,
        draft_accepted_tokens=draft_accepted,
        target_forward_passes=target_passes,
        lookup_hits=lookup_hits,
        lookup_misses=lookup_misses,
        bonus_tokens=bonus_tokens,
        kv_rollbacks=kv_rollbacks,
        rounds=rounds,
        wall_time_ms=wall_ms,
    )
    return generated, stats
