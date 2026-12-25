"""Correctness tests for greedy equivalence, rejection sampling, and KV rollback."""

from __future__ import annotations

import torch

from llm_spec.bench import build_synthetic_workloads
from llm_spec.prompt_lookup import prompt_lookup_decode
from llm_spec.speculative import (
    residual_distribution,
    speculative_decode,
    target_autoregressive_decode,
    verify_rejection_sampling_distribution,
)
from llm_spec.tiny_gpt import GPTConfig, TinyGPT, train_paired_models
from llm_spec.tree_spec import tree_speculative_decode


def test_kv_cache_rollback_matches_fresh_forward() -> None:
    torch.manual_seed(7)
    model = TinyGPT(
        GPTConfig(vocab_size=64, n_layer=2, n_head=2, d_model=32, max_seq_len=64)
    ).eval()
    prefix = torch.tensor([[1, 5, 9, 13, 2, 8]], dtype=torch.long)
    bad_suffix = torch.tensor([[30, 31, 32]], dtype=torch.long)
    good_next = torch.tensor([[17]], dtype=torch.long)

    with torch.no_grad():
        # Path A: prefix -> bad_suffix -> rollback -> good_next
        cache_a = model.allocate_kv_cache(batch_size=1)
        model(prefix, kv_cache=cache_a)
        model(bad_suffix, kv_cache=cache_a)
        assert cache_a.length == 9
        cache_a.truncate(6)
        logits_a = model(good_next, kv_cache=cache_a)

        # Path B: prefix -> good_next cleanly
        cache_b = model.allocate_kv_cache(batch_size=1)
        model(prefix, kv_cache=cache_b)
        logits_b = model(good_next, kv_cache=cache_b)

    assert torch.allclose(logits_a, logits_b, atol=1e-5)
    for layer_idx in range(model.cfg.n_layer):
        ka, va = cache_a.get(layer_idx, cache_a.length)
        kb, vb = cache_b.get(layer_idx, cache_b.length)
        assert torch.allclose(ka, kb, atol=1e-5)
        assert torch.allclose(va, vb, atol=1e-5)


def test_greedy_exact_equivalence_all_decoders() -> None:
    torch.set_num_threads(4)
    target, draft = train_paired_models(
        seed=11, vocab_size=128, target_steps=20, draft_steps=15, max_seq_len=128
    )
    workloads = build_synthetic_workloads(vocab_size=128)
    for name, prompt in workloads.items():
        base, base_st = target_autoregressive_decode(target, prompt, max_new_tokens=22)
        for k in (1, 3, 5):
            spec, spec_st = speculative_decode(
                target, draft, prompt, max_new_tokens=22, draft_k=k, temperature=0.0
            )
            assert spec == base, f"speculative mismatch on {name}, K={k}"
            assert spec_st.generated_tokens == base_st.generated_tokens

        pld, _ = prompt_lookup_decode(
            target, prompt, max_new_tokens=22, max_ngram=4, min_ngram=2, max_draft_len=6
        )
        assert pld == base, f"prompt_lookup mismatch on {name}"

        tree, _ = tree_speculative_decode(
            target, draft, prompt, max_new_tokens=22, branching=(3, 2)
        )
        assert tree == base, f"tree_spec mismatch on {name}"


def test_single_token_prompt_edge_case() -> None:
    torch.manual_seed(3)
    target = TinyGPT(
        GPTConfig(vocab_size=48, n_layer=2, n_head=2, d_model=32, max_seq_len=64)
    ).eval()
    draft = TinyGPT(
        GPTConfig(vocab_size=48, n_layer=1, n_head=2, d_model=32, max_seq_len=64)
    ).eval()
    prompt = [7]
    base, _ = target_autoregressive_decode(target, prompt, max_new_tokens=10)
    spec, _ = speculative_decode(target, draft, prompt, max_new_tokens=10, draft_k=4)
    pld, _ = prompt_lookup_decode(target, prompt, max_new_tokens=10)
    tree, _ = tree_speculative_decode(target, draft, prompt, max_new_tokens=10, branching=(2, 2))
    assert spec == base
    assert pld == base
    assert tree == base


def test_stochastic_rejection_sampling_distribution_equivalence() -> None:
    p = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
    q = [0.15, 0.30, 0.20, 0.10, 0.15, 0.10]
    res = verify_rejection_sampling_distribution(p, q, n_samples=60_000, seed=2026)
    assert res["tvd"] < 0.01
    assert res["p_value"] > 0.01
    assert abs(res["observed_accept_rate"] - res["expected_accept_rate"]) < 0.015


def test_residual_distribution_zero_when_identical() -> None:
    p = torch.tensor([0.2, 0.5, 0.3])
    res = residual_distribution(p, p)
    assert torch.allclose(res, p, atol=1e-6)
    assert abs(float(res.sum().item()) - 1.0) < 1e-6
