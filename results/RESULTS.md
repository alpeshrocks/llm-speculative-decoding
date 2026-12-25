# Results

### Exactness checks (`results/correctness.jsonl`, measured locally)

| Check | Metric | Value | N |
| :--- | :--- | ---: | ---: |
| `greedy_exact_spec` | `exact_match_rate` | 1.0000 | 4 |
| `greedy_exact_prompt_lookup` | `exact_match_rate` | 1.0000 | 4 |
| `greedy_exact_tree_spec` | `exact_match_rate` | 1.0000 | 4 |
| `rejection_sampling_exactness` | `chi2_p_value` | 0.7124 (TVD=0.0032) | 40000 |

### Draft length K ablation (`results/ablation_k.jsonl`, shared Apple M3 CPU, `load_avg_1m=93.73`)

| Method | Temp | K | Accept rate | Mean acc/round | Tok/target pass | Target passes | Wall speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `autoregressive_baseline` | 0.0 | 0 | 0.000 | 0.00 | 1.00 | 120 | 1.00x |
| `spec_decode_k1_t0.0` | 0.0 | 1 | 0.936 | 0.94 | 1.82 | 66 | 0.98x |
| `spec_decode_k2_t0.0` | 0.0 | 2 | 0.824 | 1.63 | 2.45 | 49 | 1.10x |
| `spec_decode_k4_t0.0` | 0.0 | 4 | 0.752 | 2.84 | 3.43 | 35 | 1.14x |
| `spec_decode_k6_t0.0` | 0.0 | 6 | 0.560 | 3.10 | 3.64 | 33 | 0.98x |
| `spec_decode_k8_t0.0` | 0.0 | 8 | 0.754 | 5.47 | 5.45 | 22 | 1.27x |
| `spec_decode_k1_t1.0` | 1.0 | 1 | 0.743 | 0.74 | 1.64 | 73 | 0.89x |
| `spec_decode_k2_t1.0` | 1.0 | 2 | 0.648 | 1.28 | 2.14 | 56 | 1.02x |
| `spec_decode_k4_t1.0` | 1.0 | 4 | 0.443 | 1.71 | 2.50 | 48 | 0.86x |
| `spec_decode_k6_t1.0` | 1.0 | 6 | 0.345 | 1.95 | 2.73 | 44 | 0.77x |
| `spec_decode_k8_t1.0` | 1.0 | 8 | 0.351 | 2.39 | 3.08 | 39 | 0.78x |

### Prompt-lookup decoding (`results/prompt_lookup.jsonl`, shared Apple M3 CPU, `load_avg_1m=93.73`)

| Workload | Hit rate | Accept rate | Tok/target pass | AR passes | PLD passes | Pass ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code_edit` | 0.700 | 0.795 | 3.64 | 40 | 11 | 3.64x |
| `json_transform` | 0.357 | 0.931 | 2.67 | 40 | 15 | 2.67x |
| `agent_trace` | 0.400 | 0.839 | 2.50 | 40 | 16 | 2.50x |
| `novel_prose` | 0.333 | 1.000 | 2.50 | 40 | 16 | 2.50x |

### Tree verification vs. linear draft (`results/tree_vs_linear.jsonl`, shared Apple M3 CPU, `load_avg_1m=93.73`)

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

### Measured batch-size step ratio (`results/crossover.jsonl`, `is_simulated=false`, shared Apple M3 CPU, `load_avg_1m=86.86`)

| Batch | Target 1-tok (ms) | Target (K+1)-tok (ms) | Draft K steps (ms) | Measured speedup (K=4, alpha=0.75) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.534 | 0.728 | 0.835 | 1.04x |
| 2 | 0.606 | 0.731 | 0.961 | 1.09x |
| 4 | 0.675 | 0.938 | 0.963 | 1.08x |
| 8 | 0.699 | 1.247 | 1.006 | 0.95x |
| 16 | 1.055 | 1.838 | 1.127 | 1.09x |
| 32 | 1.600 | 3.391 | 1.258 | 1.05x |
| 64 | 2.714 | 6.398 | 1.708 | 1.02x |
