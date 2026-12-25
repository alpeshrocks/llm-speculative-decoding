"""Unit tests for prompt-lookup n-gram decoding."""

from __future__ import annotations

import torch

from llm_spec.prompt_lookup import find_ngram_continuation, prompt_lookup_decode
from llm_spec.tiny_gpt import GPTConfig, TinyGPT


def test_find_ngram_continuation_prefers_recent_and_longest() -> None:
    seq = [1, 2, 3, 10, 11, 12, 99, 1, 2, 3, 20, 21, 22, 88, 1, 2, 3]
    cont = find_ngram_continuation(seq, max_ngram=4, min_ngram=2, max_draft_len=3)
    assert cont == [20, 21, 22]


def test_find_ngram_continuation_returns_empty_on_no_match() -> None:
    seq = [1, 2, 3, 4, 5, 6, 7, 8]
    assert find_ngram_continuation(seq, max_ngram=4, min_ngram=2, max_draft_len=4) == []


def test_prompt_lookup_stochastic_mode_runs_and_counts() -> None:
    torch.manual_seed(5)
    target = TinyGPT(
        GPTConfig(vocab_size=32, n_layer=2, n_head=2, d_model=32, max_seq_len=64)
    ).eval()
    prompt = [1, 2, 3, 4, 5, 6, 1, 2, 3]
    gen = torch.Generator().manual_seed(9)
    out, stats = prompt_lookup_decode(
        target,
        prompt,
        max_new_tokens=12,
        max_ngram=3,
        min_ngram=2,
        max_draft_len=4,
        temperature=1.0,
        generator=gen,
    )
    assert len(out) == 12
    assert stats.generated_tokens == 12
    assert stats.lookup_hits >= 1
    assert stats.target_forward_passes >= 1
