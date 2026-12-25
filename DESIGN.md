# Design

## Problem statement

At small batch sizes, autoregressive LLM decode is limited by memory bandwidth. Loading model weights once per generated token leaves tensor cores mostly idle. Speculative decoding spreads each target weight read across several candidate tokens verified in one pass. That trade only pays off while the target model sits below its compute ridge point. Once batch size saturates compute, verifying rejected draft tokens costs real FLOPs and makes decode slower than plain autoregressive generation.

This repository implements four pieces in PyTorch with explicit KV-cache invariants:

1. Draft-target speculative decoding (`src/llm_spec/speculative.py`) with exact Leviathan et al. (2023) rejection sampling.
2. Prompt-lookup n-gram decoding (`src/llm_spec/prompt_lookup.py`) with no draft model.
3. Tree verification (`src/llm_spec/tree_spec.py`) using a custom ancestor attention mask and in-place KV compaction.
4. Roofline crossover modeling (`src/llm_spec/roofline_crossover.py`) pairing analytical FP16 curves for Apple M3, T4, L4, and A100 with local CPU timing sweeps of `TinyGPT`.

## KV cache invariants

All decoders share a single pre-allocated `KVCache` (`src/llm_spec/tiny_gpt.py`) with `length`, `write`, `get`, `advance`, `truncate` (O(1) cursor rollback), and `compact_suffix` (gather surviving tree nodes).

At the start of each speculative verification round with committed sequence `seq` of length `N`:

- `target_cache.length == N - 1` (stores `seq[0 .. N-2]`).
- `draft_pending` holds trailing committed tokens not yet fed into `draft_cache`, so `draft_cache.length + len(draft_pending) == N`.
- The target model verifies `[seq[N-1], d_0, ..., d_{k-1}]` in one forward pass, producing logits for `d_0 .. d_{k-1}` plus the bonus position after `d_{k-1}`.
- On rejection at offset `a`, both caches truncate to `N + a` in O(1), leaving `seq[0 .. N+a-1]` intact.
- When all `k` draft tokens are accepted, the target cache needs no rollback. `draft_pending` carries `[d_{k-1}, bonus_token]` into the next round.

## Lossless rejection sampling proof sketch

Given target probability vector `p` and draft proposal vector `q`:

- Accept draft draw `x ~ q` with probability `min(1, p(x) / q(x))`.
- On rejection, sample from residual `r(t) = max(0, p(t) - q(t)) / sum_j max(0, p(j) - q(j))`.
- `P(reject) = 1 - sum_j min(p(j), q(j)) = sum_j max(0, p(j) - q(j))`.
- Marginal output probability: `P(out = t) = min(p(t), q(t)) + max(0, p(t) - q(t)) = p(t)`.

For greedy decoding (`temperature=0`), `greedy_verify_step` accepts if and only if `d_i == argmax(p_i)`. Otherwise it emits `argmax(p_i)`, so the output sequence matches target autoregressive decoding token for token.

## Tree verification and KV compaction

`build_draft_tree` expands a breadth-first tree rooted at node `0` (`last_token`, `parent[0] = -1`, topologically ordered so `parent[u] < u`). It uses a cloned draft cache so exploration never changes the committed prefix.

`build_tree_attention_mask` builds a boolean mask `[M, prefix_len + M]`. Each node `u` attends to the full prefix `[0 .. prefix_len - 1]` and only to its own ancestor chain, including itself. Each node gets logical position `prefix_len + depth[u]`. One target forward pass verifies all `M` nodes at once. After walking the greedy accepted path `[0, v_1, ..., v_a]`, `KVCache.compact_suffix` copies the surviving nodes' K/V slices to contiguous slots starting at `prefix_len` and sets `length = prefix_len + len(accepted_path)`.

## Contract compatibility

`src/llm_spec/contract.py` keeps the exact frozen `inference-contract/v1` schema from sibling `llm-inference-benchmark` (`extra="forbid"`, `frozen=True`, `RepoName` limited to the original three literals). Rows emitted here set `repo="llm-inference-benchmark"` and tag `config.extra["project"] = "llm-speculative-decoding"`.

## Roofline separation

Analytical curves (`is_simulated=true`) model Qwen2.5-3B/0.5B FP16 decode from nominal datasheet bandwidth and FLOPS with fixed efficiency factors (`bw_efficiency=0.72`, `compute_efficiency=0.55`). Host measurements (`is_simulated=false`) time real PyTorch `TinyGPT` forward passes on the shared Apple M3 CPU (4-thread cap, `load_avg_1m` logged). The two sets of numbers stay in separate tables.
