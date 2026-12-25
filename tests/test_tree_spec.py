"""Unit tests for tree attention masks, tree KV compaction, and tree decoding."""

from __future__ import annotations

import pytest
import torch

from llm_spec.tiny_gpt import GPTConfig, TinyGPT
from llm_spec.tree_spec import build_tree_attention_mask


def test_tree_attention_mask_invariants() -> None:
    # Root 0, children (1, 2) of 0, child 3 of 1, child 4 of 2
    parents = [-1, 0, 0, 1, 2]
    prefix_len = 3
    mask = build_tree_attention_mask(parents, prefix_len=prefix_len)
    assert mask.shape == (5, 8)
    # Every node attends to full prefix.
    assert bool(mask[:, :prefix_len].all().item())
    # Every node attends to itself.
    for u in range(5):
        assert bool(mask[u, prefix_len + u].item())
    # Siblings cannot attend to each other.
    assert not bool(mask[1, prefix_len + 2].item())
    assert not bool(mask[2, prefix_len + 1].item())
    assert not bool(mask[3, prefix_len + 2].item())
    assert not bool(mask[3, prefix_len + 4].item())
    # Descendant attends to parent and root.
    assert bool(mask[3, prefix_len + 1].item())
    assert bool(mask[3, prefix_len + 0].item())
    assert bool(mask[4, prefix_len + 2].item())
    assert bool(mask[4, prefix_len + 0].item())


def test_tree_attention_mask_rejects_unsorted_tree() -> None:
    with pytest.raises(ValueError, match="topologically sorted"):
        build_tree_attention_mask([-1, 2, 0], prefix_len=2)


def test_tree_kv_compaction_matches_sequential_execution() -> None:
    torch.manual_seed(17)
    model = TinyGPT(
        GPTConfig(vocab_size=64, n_layer=2, n_head=2, d_model=32, max_seq_len=64)
    ).eval()
    prefix = [4, 8, 12]
    # Tree: root=15, child1=20 (unused branch), child2=25 (chosen), child3=30 of child2 (chosen)
    tree_tokens = [15, 20, 25, 30]
    parents = [-1, 0, 0, 2]
    depths = [0, 1, 1, 2]
    chosen_path = [0, 2, 3]
    chosen_tokens = [tree_tokens[i] for i in chosen_path]

    with torch.no_grad():
        # Sequential reference
        cache_seq = model.allocate_kv_cache(batch_size=1)
        model(torch.tensor([prefix + chosen_tokens], dtype=torch.long), kv_cache=cache_seq)

        # Tree forward + compact_suffix
        cache_tree = model.allocate_kv_cache(batch_size=1)
        model(torch.tensor([prefix], dtype=torch.long), kv_cache=cache_tree)
        prefix_len = cache_tree.length
        mask = build_tree_attention_mask(parents, prefix_len=prefix_len)
        pos = torch.tensor([[prefix_len + d for d in depths]], dtype=torch.long)
        logits_tree = model(
            torch.tensor([tree_tokens], dtype=torch.long),
            kv_cache=cache_tree,
            positions=pos,
            attn_mask=mask,
        )
        cache_tree.compact_suffix(prefix_len=prefix_len, node_indices=chosen_path)

        # Next token logits after compaction must match sequential exactly.
        next_tok = torch.tensor([[44]], dtype=torch.long)
        out_seq = model(next_tok, kv_cache=cache_seq)
        out_tree = model(next_tok, kv_cache=cache_tree)

    assert cache_tree.length == cache_seq.length
    assert torch.allclose(out_seq, out_tree, atol=1e-5)
    assert logits_tree.shape == (1, 4, 64)
