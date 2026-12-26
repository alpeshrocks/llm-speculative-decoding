# llm-speculative-decoding

From-scratch Python 3.12 and PyTorch implementations of speculative decoding, prompt-lookup decoding, tree verification, and batch-size roofline crossover analysis.

## What I found

<!-- RESULTS:START -->
![Speculative decoding crossover chart](docs/spec_crossover.svg)

### Exactness checks (`results/correctness.jsonl`, measured locally)

| Check | Metric | Value | N |
| :--- | :--- | ---: | ---: |
| `greedy_exact_spec` | `exact_match_rate` | 1.0000 | 4 |
| `greedy_exact_prompt_lookup` | `exact_match_rate` | 1.0000 | 4 |
| `greedy_exact_tree_spec` | `exact_match_rate` | 1.0000 | 4 |
| `rejection_sampling_exactness` | `chi2_p_value` | 0.7124 (TVD=0.0032) | 40000 |

### Draft length K ablation (`results/ablation_k.jsonl`, shared Apple M3 CPU, `load_avg_1m=8.70`)

| Method | Temp | K | Accept rate | Mean acc/round | Tok/target pass | Target passes | Wall speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `autoregressive_baseline` | 0.0 | 0 | 0.000 | 0.00 | 1.00 | 120 | 1.00x |
| `spec_decode_k1_t0.0` | 0.0 | 1 | 0.936 | 0.94 | 1.82 | 66 | 0.98x |
| `spec_decode_k2_t0.0` | 0.0 | 2 | 0.824 | 1.63 | 2.45 | 49 | 1.06x |
| `spec_decode_k4_t0.0` | 0.0 | 4 | 0.752 | 2.84 | 3.43 | 35 | 1.13x |
| `spec_decode_k6_t0.0` | 0.0 | 6 | 0.560 | 3.10 | 3.64 | 33 | 0.98x |
| `spec_decode_k8_t0.0` | 0.0 | 8 | 0.754 | 5.47 | 5.45 | 22 | 1.28x |
| `spec_decode_k1_t1.0` | 1.0 | 1 | 0.743 | 0.74 | 1.64 | 73 | 0.89x |
| `spec_decode_k2_t1.0` | 1.0 | 2 | 0.648 | 1.28 | 2.14 | 56 | 0.97x |
| `spec_decode_k4_t1.0` | 1.0 | 4 | 0.443 | 1.71 | 2.50 | 48 | 0.83x |
| `spec_decode_k6_t1.0` | 1.0 | 6 | 0.345 | 1.95 | 2.73 | 44 | 0.72x |
| `spec_decode_k8_t1.0` | 1.0 | 8 | 0.351 | 2.39 | 3.08 | 39 | 0.71x |

### Prompt-lookup decoding (`results/prompt_lookup.jsonl`, shared Apple M3 CPU, `load_avg_1m=8.70`)

| Workload | Hit rate | Accept rate | Tok/target pass | AR passes | PLD passes | Pass ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code_edit` | 0.700 | 0.795 | 3.64 | 40 | 11 | 3.64x |
| `json_transform` | 0.357 | 0.931 | 2.67 | 40 | 15 | 2.67x |
| `agent_trace` | 0.400 | 0.839 | 2.50 | 40 | 16 | 2.50x |
| `novel_prose` | 0.333 | 1.000 | 2.50 | 40 | 16 | 2.50x |

### Tree verification vs. linear draft (`results/tree_vs_linear.jsonl`, shared Apple M3 CPU, `load_avg_1m=8.70`)

| Method | Topology | Mean nodes/round | Mean acc/round | Tok/target pass | Target passes |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `linear_k2` | linear | 1.98 | 1.67 | 2.44 | 59 |
| `linear_k3` | linear | 2.93 | 2.52 | 3.13 | 46 |
| `tree_2x2` | tree | 5.88 | 1.94 | 2.72 | 53 |
| `tree_3x2` | tree | 8.82 | 1.94 | 2.72 | 53 |
| `tree_2x2x1` | tree | 9.58 | 2.79 | 3.43 | 42 |

### Analytical batch-size roofline crossover (`results/crossover.jsonl`, `is_simulated=true`, FP16 Qwen2.5-3B/0.5B, K=4, alpha=0.75)

| Batch | Apple M3 (8c, 16GB) | NVIDIA T4 (16GB) | NVIDIA L4 (24GB) | NVIDIA A100-SXM (80GB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.85x (M) | 1.85x (M) | 1.86x (M) | 1.83x (M) |
| 2 | 1.85x (M) | 1.85x (M) | 1.85x (M) | 1.82x (M) |
| 4 | 1.84x (M) | 1.84x (M) | 1.84x (M) | 1.81x (M) |
| 8 | 1.48x (C) | 1.82x (M) | 1.82x (M) | 1.80x (M) |
| 16 | 0.91x (C) | 1.79x (M) | 1.79x (M) | 1.77x (M) |
| 32 | 0.54x (C) | 1.74x (M) | 1.74x (M) | 1.59x (C) |
| 64 | 0.54x (C) | 1.32x (C) | 1.66x (M) | 1.08x (C) |
| 128 | 0.54x (C) | 0.94x (C) | 1.45x (C) | 0.76x (C) |
| 256 | 0.54x (C) | 0.71x (C) | 1.14x (C) | 0.57x (C) |
| 512 | 0.54x (C) | 0.59x (C) | 0.96x (C) | 0.50x (C) |

(`M` = memory-bound, `C` = compute-bound; `<1.00x` means a slowdown.)

### Measured batch-size step ratio (`results/crossover.jsonl`, `is_simulated=false`, shared Apple M3 CPU, `load_avg_1m=8.33`)

| Batch | Target 1-tok (ms) | Target (K+1)-tok (ms) | Draft K steps (ms) | Measured speedup (K=4, alpha=0.75) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.385 | 0.617 | 0.763 | 0.85x |
| 2 | 0.588 | 0.678 | 0.821 | 1.20x |
| 4 | 0.587 | 0.777 | 0.892 | 1.07x |
| 8 | 0.635 | 1.078 | 0.897 | 0.98x |
| 16 | 0.762 | 1.543 | 0.979 | 0.92x |
| 32 | 1.127 | 2.571 | 1.098 | 0.94x |
| 64 | 1.907 | 5.081 | 1.416 | 0.90x |

### Measured on Colab GPU (`results/colab/*.jsonl`, `Tesla T4`, `is_simulated=false`)

| Model | Batch | Method | K | Decode (tok/s) | Speedup vs AR |
| :--- | ---: | :--- | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | 1 | `e2e_autoregressive` | 0 | 17.0 | 1.00x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 1 | `e2e_spec_decode_k2` | 2 | 13.3 | 0.78x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 1 | `e2e_spec_decode_k4` | 4 | 17.5 | 1.03x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 1 | `e2e_spec_decode_k6` | 6 | 16.2 | 0.95x |
| `Qwen/Qwen2.5-3B-Instruct` | 1 | `step_autoregressive` | 0 | 17.9 | 1.00x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 1 | `step_ratio_k2` | 2 | 9.9 | 0.55x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 1 | `step_ratio_k4` | 4 | 9.8 | 0.55x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 1 | `step_ratio_k6` | 6 | 9.0 | 0.50x |
| `Qwen/Qwen2.5-3B-Instruct` | 2 | `step_autoregressive` | 0 | 12.3 | 1.00x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 2 | `step_ratio_k2` | 2 | 16.8 | 1.36x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 2 | `step_ratio_k4` | 4 | 15.7 | 1.27x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 2 | `step_ratio_k6` | 6 | 13.8 | 1.12x |
| `Qwen/Qwen2.5-3B-Instruct` | 4 | `step_autoregressive` | 0 | 24.3 | 1.00x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 4 | `step_ratio_k2` | 2 | 37.1 | 1.53x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 4 | `step_ratio_k4` | 4 | 36.5 | 1.50x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 4 | `step_ratio_k6` | 6 | 33.2 | 1.37x |
| `Qwen/Qwen2.5-3B-Instruct` | 8 | `step_autoregressive` | 0 | 46.7 | 1.00x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 8 | `step_ratio_k2` | 2 | 70.1 | 1.50x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 8 | `step_ratio_k4` | 4 | 69.2 | 1.48x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 8 | `step_ratio_k6` | 6 | 62.1 | 1.33x |
| `Qwen/Qwen2.5-3B-Instruct` | 16 | `step_autoregressive` | 0 | 91.3 | 1.00x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 16 | `step_ratio_k2` | 2 | 133.0 | 1.46x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 16 | `step_ratio_k4` | 4 | 95.9 | 1.05x |
| `Qwen/Qwen2.5-3B-Instruct+Qwen/Qwen2.5-0.5B-Instruct` | 16 | `step_ratio_k6` | 6 | 90.1 | 0.99x |
<!-- RESULTS:END -->

Greedy output matches token for token across autoregressive, draft-target speculative, prompt-lookup, and tree-verification decoders on every tested prompt.

Analytical GPU crossover rows (`is_simulated=true`) model Qwen2.5-3B/0.5B FP16 decode from published bandwidth and FLOPS specs. Host rows (`is_simulated=false`) time real PyTorch `TinyGPT` forward passes on a shared Apple M3 CPU capped at 4 threads. The two sets of numbers are never mixed in the same table.

On CPU with small weights, wall-clock speedups differ from memory-bound GPU decode, where weight reads dominate. On `novel_prose`, the trained `TinyGPT` target still repeats motifs from its small synthetic training set, so prompt-lookup hits `hit_rate=0.333` by matching tokens in the model's own generated prefix.

## Quick start

```bash
uv sync --dev
make check      # ruff check, ruff format --check, mypy --strict src/, pytest
make demo       # offline exactness check and stochastic rejection sampling check
make results    # run local ablations, regenerate SVG, RESULTS.md, and README tables
make report     # regenerate plots and tables from existing results/*.jsonl
```

For GPU runs pairing `Qwen/Qwen2.5-0.5B-Instruct` (draft) and `Qwen/Qwen2.5-3B-Instruct` (target) on Colab Pro (T4/L4/A100), open `notebooks/colab_spec_decode.ipynb` or run:

```bash
python3 scripts/run_colab.py --batches 1,2,4,8,16 --ks 2,4,6 --max-new-tokens 64
```

## How it works

```mermaid
flowchart LR
    P["Prompt + Committed Prefix"] --> D["Draft Proposal (TinyGPT / N-gram Lookup / Tree)"]
    D --> V["Single Target Forward Pass (Causal or Tree Mask)"]
    V --> R{"Exact Verify"}
    R -- "Accept all K" --> B["Commit K + Bonus Token"]
    R -- "Reject at a" --> T["Commit a + Replacement Token & KV Rollback/Compact"]
    B --> P
    T --> P
```

- `src/llm_spec/tiny_gpt.py`: decoder-only GPT with RMSNorm, learned positional embeddings, GELU MLP, and a pre-allocated `KVCache` with O(1) `truncate` and `compact_suffix`.
- `src/llm_spec/speculative.py`: Leviathan et al. (2023) draft-target speculative decoding with `min(1, p(x)/q(x))` acceptance and normalized residual `max(0, p - q)` resampling.
- `src/llm_spec/prompt_lookup.py`: n-gram continuation lookup with no draft model (most recent, longest match first), supporting greedy and deterministic one-hot stochastic verification.
- `src/llm_spec/tree_spec.py`: breadth-first multi-branch draft tree verified in one target pass with an ancestor attention mask and KV-cache compaction.
- `src/llm_spec/roofline_crossover.py`: analytical roofline curves for Apple M3, T4, L4, and A100, plus empirical CPU batch-size timing sweeps.
- `src/llm_spec/contract.py`: frozen `inference-contract/v1` Pydantic v2 schema compatible with sibling `llm-inference-benchmark`.

## How it was tested

- `tests/test_contract.py` checks JSONL round-trips, `extra="forbid"`, and timezone-aware timestamps for `inference-contract/v1`.
- `tests/test_correctness_and_kv.py` checks exact greedy token equivalence across all four decoders, a single-token prompt edge case, O(1) KV-cache rollback equivalence, and a 60,000-sample chi-square/TVD distribution test for stochastic rejection sampling.
- `tests/test_prompt_lookup.py` checks n-gram recency and length preference, miss fallback, and stochastic lookup counts.
- `tests/test_tree_spec.py` checks tree causal attention mask invariants, rejection of unsorted trees, and bit-accurate KV compaction against sequential execution.
- `tests/test_roofline_crossover.py` checks monotonicity of Leviathan's expected accepted length formula and the flip from low-batch speedup to high-batch slowdown on all four analytical hardware profiles.
- `tests/test_report.py` checks partial-run (1/5 files) and full-run (5/5 files) Markdown, SVG, and README output, including strict separation of simulated and measured rows.
- CI compiles `scripts/run_colab.py` with `py_compile` and checks `notebooks/colab_spec_decode.ipynb` JSON structure.

## Limits and failures seen

- The coding assistant that built this repository authored all synthetic prompts, training motifs, and test fixtures. No human reviewed them.
- Local timings ran on a shared Apple M3 host (8 cores, 16 GB RAM, `OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4`), with `load_avg_1m` saved in every row. CPU timings are noisier than isolated GPU runs.
- On a tiny CPU model, extra draft passes and Python loop overhead can cancel forward-pass savings, so `tokens_per_target_pass` and `target_pass_ratio` are more stable than raw wall-clock speedups.
- The Colab GPU run in `results/colab/colab_qwen_crossover.jsonl` used `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` on a Tesla T4. Because Hugging Face's `_assisted_decoding` only supports `batch_size = 1`, end-to-end assisted generation ran at `B=1`, while `B=1..16` used CUDA-event forward step timings with fixed `alpha=0.75`.
- The roofline model uses fixed efficiency factors (`0.72` bandwidth, `0.55` compute) and nominal datasheet numbers instead of measured kernel profiles. Real crossover batch sizes depend on quantization, attention backend, context length, and acceptance rate.
- `tree_spec.py` only supports greedy tree verification. SpecInfer-style stochastic tree rejection sampling is not implemented.
- The offline `TinyGPT` corpus is small and structured. Acceptance rates on open-domain natural language with billion-parameter models will differ.

## Credits

- Speculative decoding and lossless rejection sampling: Leviathan, Kalman, and Matias (2023), *Fast Inference from Transformers via Speculative Decoding*; Chen et al. (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*.
- Prompt-lookup decoding: Saxena (2023), *Prompt Lookup Decoding*.
- Tree verification: Miao et al. (2024), *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification*.
- Result contract schema (`src/llm_spec/contract.py`): copied from sibling `llm-inference-benchmark` (same author, MIT license) to keep `inference-contract/v1` compatible across repos.
