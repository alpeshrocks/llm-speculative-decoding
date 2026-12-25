"""Analytical and empirical batch-size roofline crossover model.

Analytical curves use nominal published accelerator specs (``is_simulated=True``).
Empirical curves run real PyTorch ``TinyGPT`` decode steps on the local host
(``is_simulated=False``) and are always reported in separate tables.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from llm_spec.tiny_gpt import GPTConfig, TinyGPT


@dataclass(frozen=True)
class AcceleratorSpec:
    """Nominal hardware spec for analytical roofline modeling."""

    name: str
    memory_gb: float
    mem_bw_gbps: float
    peak_tflops_fp16: float
    kernel_overhead_ms: float

    @property
    def ridge_point_flops_per_byte(self) -> float:
        return (self.peak_tflops_fp16 * 1e12) / (self.mem_bw_gbps * 1e9)


@dataclass(frozen=True)
class ModelPairSpec:
    """Target + draft model sizing for analytical roofline curves."""

    name: str
    target_params_b: float
    draft_params_b: float
    target_kv_bytes_per_tok: float
    draft_kv_bytes_per_tok: float
    weight_bytes: float = 2.0  # FP16 / BF16


@dataclass(frozen=True)
class CrossoverPoint:
    """Single analytical roofline point at a given accelerator and batch size."""

    accelerator: str
    batch_size: int
    draft_k: int
    alpha: float
    context_len: int
    arithmetic_intensity: float
    ridge_point: float
    expected_tokens_per_round: float
    target_step_ms: float
    spec_round_ms: float
    predicted_speedup: float
    regime: str  # "memory_bound" or "compute_bound"


ACCELERATORS: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec(
        name="Apple M3 (8c, 16GB)",
        memory_gb=16.0,
        mem_bw_gbps=100.0,
        peak_tflops_fp16=3.6,
        kernel_overhead_ms=0.18,
    ),
    AcceleratorSpec(
        name="NVIDIA T4 (16GB)",
        memory_gb=16.0,
        mem_bw_gbps=320.0,
        peak_tflops_fp16=65.0,
        kernel_overhead_ms=0.06,
    ),
    AcceleratorSpec(
        name="NVIDIA L4 (24GB)",
        memory_gb=24.0,
        mem_bw_gbps=300.0,
        peak_tflops_fp16=121.0,
        kernel_overhead_ms=0.05,
    ),
    AcceleratorSpec(
        name="NVIDIA A100-SXM (80GB)",
        memory_gb=80.0,
        mem_bw_gbps=2039.0,
        peak_tflops_fp16=312.0,
        kernel_overhead_ms=0.04,
    ),
)

# Qwen2.5-3B target + Qwen2.5-0.5B draft (FP16, GQA KV cache estimates).
QWEN_PAIR = ModelPairSpec(
    name="Qwen2.5-3B / 0.5B (FP16)",
    target_params_b=3.09,
    draft_params_b=0.49,
    target_kv_bytes_per_tok=36 * 2 * 2 * 128 * 2,  # 36 layers, K/V, 2 KV heads, d=128, FP16
    draft_kv_bytes_per_tok=24 * 2 * 2 * 64 * 2,  # 24 layers, K/V, 2 KV heads, d=64, FP16
    weight_bytes=2.0,
)


def expected_accepted_tokens(alpha: float, draft_k: int) -> float:
    """Leviathan et al. (2023) Eq. 1: expected emitted tokens per speculative round."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if draft_k < 1:
        raise ValueError("draft_k must be >= 1")
    if abs(1.0 - alpha) < 1e-9:
        return float(draft_k + 1)
    return (1.0 - alpha ** (draft_k + 1)) / (1.0 - alpha)


def _step_time_ms(
    accel: AcceleratorSpec,
    params_b: float,
    kv_bytes_per_tok: float,
    weight_bytes: float,
    batch_size: int,
    tokens_per_seq: int,
    context_len: int,
    bw_efficiency: float = 0.72,
    compute_efficiency: float = 0.55,
) -> tuple[float, float, str]:
    params = params_b * 1e9
    weight_io = params * weight_bytes
    kv_io = batch_size * kv_bytes_per_tok * context_len
    total_bytes = weight_io + kv_io
    total_flops = 2.0 * params * batch_size * tokens_per_seq

    mem_ms = (total_bytes / (accel.mem_bw_gbps * 1e9 * bw_efficiency)) * 1000.0
    comp_ms = (total_flops / (accel.peak_tflops_fp16 * 1e12 * compute_efficiency)) * 1000.0
    ai = total_flops / max(total_bytes, 1.0)
    eff_ridge = (accel.peak_tflops_fp16 * 1e12 * compute_efficiency) / (
        accel.mem_bw_gbps * 1e9 * bw_efficiency
    )
    regime = "compute_bound" if ai >= eff_ridge else "memory_bound"
    return max(mem_ms, comp_ms) + accel.kernel_overhead_ms, ai, regime


def compute_analytical_crossover(
    accelerators: tuple[AcceleratorSpec, ...] = ACCELERATORS,
    model_pair: ModelPairSpec = QWEN_PAIR,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    draft_k: int = 4,
    alpha: float = 0.75,
    context_len: int = 1024,
) -> list[CrossoverPoint]:
    """Compute analytical speculative decoding speedup across batch sizes."""
    exp_toks = expected_accepted_tokens(alpha=alpha, draft_k=draft_k)
    points: list[CrossoverPoint] = []
    for accel in accelerators:
        ridge = accel.ridge_point_flops_per_byte
        for bsz in batch_sizes:
            t_base_ms, _, _ = _step_time_ms(
                accel=accel,
                params_b=model_pair.target_params_b,
                kv_bytes_per_tok=model_pair.target_kv_bytes_per_tok,
                weight_bytes=model_pair.weight_bytes,
                batch_size=bsz,
                tokens_per_seq=1,
                context_len=context_len,
            )
            t_verify_ms, ai_verify, regime = _step_time_ms(
                accel=accel,
                params_b=model_pair.target_params_b,
                kv_bytes_per_tok=model_pair.target_kv_bytes_per_tok,
                weight_bytes=model_pair.weight_bytes,
                batch_size=bsz,
                tokens_per_seq=draft_k + 1,
                context_len=context_len,
            )
            d_step_ms, _, _ = _step_time_ms(
                accel=accel,
                params_b=model_pair.draft_params_b,
                kv_bytes_per_tok=model_pair.draft_kv_bytes_per_tok,
                weight_bytes=model_pair.weight_bytes,
                batch_size=bsz,
                tokens_per_seq=1,
                context_len=context_len,
            )
            spec_round_ms = draft_k * d_step_ms + t_verify_ms
            speedup = (t_base_ms * exp_toks) / spec_round_ms
            points.append(
                CrossoverPoint(
                    accelerator=accel.name,
                    batch_size=bsz,
                    draft_k=draft_k,
                    alpha=alpha,
                    context_len=context_len,
                    arithmetic_intensity=ai_verify,
                    ridge_point=ridge,
                    expected_tokens_per_round=exp_toks,
                    target_step_ms=t_base_ms,
                    spec_round_ms=spec_round_ms,
                    predicted_speedup=speedup,
                    regime=regime,
                )
            )
    return points


@dataclass(frozen=True)
class EmpiricalBatchPoint:
    """Measured PyTorch step-time ratio on the local host (fixed acceptance rate)."""

    batch_size: int
    draft_k: int
    alpha: float
    target_step_ms: float
    target_verify_ms: float
    draft_k_ms: float
    measured_speedup: float
    target_tok_s: float
    spec_tok_s: float


def measure_empirical_batch_crossover(
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    draft_k: int = 4,
    alpha: float = 0.75,
    prompt_len: int = 32,
    repeats: int = 8,
    seed: int = 42,
) -> list[EmpiricalBatchPoint]:
    """Measure real PyTorch target-verify vs baseline decode step cost across batch sizes.

    Uses a deterministic ``TinyGPT`` pair on CPU (4-thread capped) and applies
    the theoretical Leviathan expected accepted length ``E[tokens](alpha, K)``
    to real measured step times so batch-size compute saturation is isolated
    cleanly from prompt variance.
    """
    torch.manual_seed(seed)
    target = TinyGPT(
        GPTConfig(vocab_size=256, n_layer=4, n_head=4, d_model=192, max_seq_len=128)
    ).eval()
    draft = TinyGPT(
        GPTConfig(vocab_size=256, n_layer=2, n_head=2, d_model=64, max_seq_len=128)
    ).eval()
    exp_toks = expected_accepted_tokens(alpha=alpha, draft_k=draft_k)

    results: list[EmpiricalBatchPoint] = []
    with torch.no_grad():
        for bsz in batch_sizes:
            prefix = torch.randint(0, 256, (bsz, prompt_len), dtype=torch.long)
            one_tok = torch.randint(0, 256, (bsz, 1), dtype=torch.long)
            k1_tok = torch.randint(0, 256, (bsz, draft_k + 1), dtype=torch.long)

            t_cache = target.allocate_kv_cache(batch_size=bsz)
            d_cache = draft.allocate_kv_cache(batch_size=bsz)
            target(prefix, kv_cache=t_cache)
            draft(prefix, kv_cache=d_cache)

            # Warmup
            for _ in range(2):
                target(one_tok, kv_cache=t_cache)
                t_cache.truncate(prompt_len)
                target(k1_tok, kv_cache=t_cache)
                t_cache.truncate(prompt_len)
                draft(one_tok, kv_cache=d_cache)
                d_cache.truncate(prompt_len)

            t0 = time.perf_counter()
            for _ in range(repeats):
                target(one_tok, kv_cache=t_cache)
                t_cache.truncate(prompt_len)
            t_base_ms = ((time.perf_counter() - t0) * 1000.0) / repeats

            t0 = time.perf_counter()
            for _ in range(repeats):
                target(k1_tok, kv_cache=t_cache)
                t_cache.truncate(prompt_len)
            t_verify_ms = ((time.perf_counter() - t0) * 1000.0) / repeats

            t0 = time.perf_counter()
            for _ in range(repeats):
                for _step in range(draft_k):
                    draft(one_tok, kv_cache=d_cache)
                d_cache.truncate(prompt_len)
            d_k_ms = ((time.perf_counter() - t0) * 1000.0) / repeats

            spec_round_ms = d_k_ms + t_verify_ms
            speedup = (t_base_ms * exp_toks) / max(spec_round_ms, 1e-9)
            target_tok_s = (bsz * 1000.0) / max(t_base_ms, 1e-9)
            spec_tok_s = (bsz * exp_toks * 1000.0) / max(spec_round_ms, 1e-9)
            results.append(
                EmpiricalBatchPoint(
                    batch_size=bsz,
                    draft_k=draft_k,
                    alpha=alpha,
                    target_step_ms=t_base_ms,
                    target_verify_ms=t_verify_ms,
                    draft_k_ms=d_k_ms,
                    measured_speedup=speedup,
                    target_tok_s=target_tok_s,
                    spec_tok_s=spec_tok_s,
                )
            )
    return results
