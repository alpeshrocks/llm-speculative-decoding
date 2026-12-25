"""Tree-structured speculative verification with custom causal tree attention mask."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from llm_spec.tiny_gpt import KVCache, TinyGPT


@dataclass(frozen=True)
class DraftTree:
    """Topologically sorted candidate draft tree rooted at the last committed token.

    Node ``0`` is always the root (last committed token) with ``parents[0] == -1``.
    Every non-root node ``u`` satisfies ``0 <= parents[u] < u``.
    """

    tokens: list[int]
    parents: list[int]
    depths: list[int]
    children: list[list[int]]

    @property
    def num_nodes(self) -> int:
        return len(self.tokens)

    @property
    def num_draft_nodes(self) -> int:
        return max(0, len(self.tokens) - 1)


@dataclass
class TreeSpecStats:
    """Counters comparing tree verification against linear draft chains."""

    generated_tokens: int
    tree_nodes_verified: int
    draft_accepted_tokens: int
    target_forward_passes: int
    draft_forward_passes: int
    bonus_tokens: int
    rounds: int
    wall_time_ms: float

    @property
    def mean_accepted_per_round(self) -> float:
        return 0.0 if self.rounds == 0 else self.draft_accepted_tokens / self.rounds

    @property
    def mean_nodes_per_round(self) -> float:
        return 0.0 if self.rounds == 0 else self.tree_nodes_verified / self.rounds

    @property
    def tokens_per_target_pass(self) -> float:
        return (
            0.0
            if self.target_forward_passes == 0
            else self.generated_tokens / self.target_forward_passes
        )

    @property
    def tok_per_sec(self) -> float:
        if self.wall_time_ms <= 0.0:
            return 0.0
        return self.generated_tokens / (self.wall_time_ms / 1000.0)


def build_tree_attention_mask(
    parents: list[int],
    prefix_len: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build boolean attention mask ``[M, prefix_len + M]`` for a draft tree.

    Every node attends to the full committed prefix ``[0 .. prefix_len - 1]``
    and to itself plus all of its ancestors in the tree.
    """
    m = len(parents)
    if m == 0:
        raise ValueError("parents must be non-empty")
    if parents[0] != -1:
        raise ValueError("root node must have parent -1")
    for u in range(1, m):
        if not (0 <= parents[u] < u):
            raise ValueError(f"Tree must be topologically sorted: parent[{u}]={parents[u]}")

    mask = torch.zeros((m, prefix_len + m), dtype=torch.bool, device=device)
    if prefix_len > 0:
        mask[:, :prefix_len] = True

    for u in range(m):
        cur = u
        while cur != -1:
            mask[u, prefix_len + cur] = True
            cur = parents[cur]
    return mask


def build_draft_tree(
    draft: TinyGPT,
    draft_cache: KVCache,
    root_token: int,
    branching: tuple[int, ...] = (3, 2),
) -> tuple[DraftTree, int]:
    """Expand a multi-branch draft tree breadth-first using ``draft``.

    Does NOT permanently mutate ``draft_cache`` beyond the committed prefix;
    the caller manages advancing ``draft_cache`` after target verification.
    Returns ``(tree, draft_forward_passes)``.
    """
    device = next(draft.parameters()).device
    prefix_len = draft_cache.length
    tokens = [root_token]
    parents = [-1]
    depths = [0]
    children: list[list[int]] = [[]]
    draft_passes = 0

    # Clone cache so tree exploration never corrupts the committed draft prefix.
    temp_cache = draft_cache.clone()
    frontier: list[int] = [0]

    with torch.no_grad():
        for level_width in branching:
            if level_width <= 0 or not frontier:
                break
            # Build mask for all nodes in the tree built so far? Better: run only the
            # current frontier against the prefix + already-written tree nodes.
            f_tokens = torch.tensor(
                [[tokens[idx] for idx in frontier]],
                dtype=torch.long,
                device=device,
            )
            f_pos = torch.tensor(
                [[prefix_len + depths[idx] for idx in frontier]],
                dtype=torch.long,
                device=device,
            )
            # Every node in frontier was appended at index `prefix_len + node_id`.
            total_k = prefix_len + len(tokens)
            f_mask = torch.zeros((len(frontier), total_k), dtype=torch.bool, device=device)
            if prefix_len > 0:
                f_mask[:, :prefix_len] = True
            for row_i, node_idx in enumerate(frontier):
                cur = node_idx
                while cur != -1:
                    f_mask[row_i, prefix_len + cur] = True
                    cur = parents[cur]

            logits = draft(f_tokens, kv_cache=temp_cache, positions=f_pos, attn_mask=f_mask)[0]
            draft_passes += 1

            next_frontier: list[int] = []
            for row_i, parent_idx in enumerate(frontier):
                k_take = min(level_width, int(logits.shape[-1]))
                top_toks = torch.topk(logits[row_i], k=k_take).indices.tolist()
                for tok in top_toks:
                    node_id = len(tokens)
                    tokens.append(int(tok))
                    parents.append(parent_idx)
                    depths.append(depths[parent_idx] + 1)
                    children.append([])
                    children[parent_idx].append(node_id)
                    next_frontier.append(node_id)
            frontier = next_frontier

    return DraftTree(tokens=tokens, parents=parents, depths=depths, children=children), draft_passes


def tree_speculative_decode(
    target: TinyGPT,
    draft: TinyGPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    branching: tuple[int, ...] = (3, 2),
) -> tuple[list[int], TreeSpecStats]:
    """Run exact greedy tree-structured speculative decoding.

    Verifies the entire multi-branch draft tree in ONE target forward pass per
    round using ``build_tree_attention_mask``, then compacts the winning path's
    KV vectors so subsequent rounds match sequential autoregressive execution.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens <= 0:
        return [], TreeSpecStats(0, 0, 0, 0, 0, 0, 0, 0.0)

    device = next(target.parameters()).device
    target_cache: KVCache = target.allocate_kv_cache(batch_size=1, device=device)
    draft_cache: KVCache = draft.allocate_kv_cache(batch_size=1, device=device)

    seq = list(prompt_ids)
    generated: list[int] = []
    tree_nodes_verified = 0
    draft_accepted = 0
    target_passes = 0
    draft_passes = 0
    bonus_tokens = 0
    rounds = 0

    t0 = time.perf_counter()
    with torch.no_grad():
        if len(seq) > 1:
            prefix = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            target(prefix, kv_cache=target_cache)
            target_passes += 1
            draft(prefix, kv_cache=draft_cache)
            draft_passes += 1

        while len(generated) < max_new_tokens:
            rounds += 1
            prefix_len = target_cache.length
            remaining = max_new_tokens - len(generated)

            # Truncate tree depth to remaining token budget.
            eff_branching = branching[: max(0, remaining - 1)] if remaining > 1 else ()

            tree, d_passes = build_draft_tree(
                draft=draft,
                draft_cache=draft_cache,
                root_token=seq[-1],
                branching=eff_branching,
            )
            draft_passes += d_passes
            tree_nodes_verified += tree.num_draft_nodes

            # Single target forward pass over ALL nodes in the draft tree.
            tree_toks = torch.tensor([tree.tokens], dtype=torch.long, device=device)
            tree_pos = torch.tensor(
                [[prefix_len + d for d in tree.depths]], dtype=torch.long, device=device
            )
            tree_mask = build_tree_attention_mask(
                tree.parents, prefix_len=prefix_len, device=device
            )
            t_logits = target(
                tree_toks,
                kv_cache=target_cache,
                positions=tree_pos,
                attn_mask=tree_mask,
            )[0]
            target_passes += 1

            # Walk the greedy target path through the verified tree.
            accepted_path = [0]
            committed: list[int] = []
            cur = 0
            while len(generated) + len(committed) < max_new_tokens:
                target_next = int(torch.argmax(t_logits[cur]).item())
                matched_child: int | None = None
                for child_idx in tree.children[cur]:
                    if tree.tokens[child_idx] == target_next:
                        matched_child = child_idx
                        break
                if matched_child is not None:
                    committed.append(target_next)
                    draft_accepted += 1
                    accepted_path.append(matched_child)
                    cur = matched_child
                else:
                    committed.append(target_next)
                    if cur != 0 and len(tree.children[cur]) == 0:
                        bonus_tokens += 1
                    break

            # Compact target KV cache to keep ONLY the accepted tree path.
            target_cache.compact_suffix(prefix_len=prefix_len, node_indices=accepted_path)

            # Advance draft KV cache over the exact committed prefix (minus new root).
            new_prefix = [tree.tokens[idx] for idx in accepted_path]
            draft_input = torch.tensor([new_prefix], dtype=torch.long, device=device)
            draft(draft_input, kv_cache=draft_cache)
            draft_passes += 1

            seq.extend(committed)
            generated.extend(committed)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    stats = TreeSpecStats(
        generated_tokens=len(generated),
        tree_nodes_verified=tree_nodes_verified,
        draft_accepted_tokens=draft_accepted,
        target_forward_passes=target_passes,
        draft_forward_passes=draft_passes,
        bonus_tokens=bonus_tokens,
        rounds=rounds,
        wall_time_ms=wall_ms,
    )
    return generated, stats
