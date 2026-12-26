"""Turnkey Colab Pro GPU benchmark: Qwen2.5-0.5B draft + Qwen2.5-3B target.

Not run locally: requires downloading ~7 GB of model weights and a CUDA GPU
(T4 / L4 / A100). Emits ``inference-contract/v1`` JSONL rows compatible with
``llm-spec report``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DRAFT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

PROMPTS = [
    "Rewrite this JSON object adding a 'version': 2 field and preserving all keys: "
    '{"service": "auth", "timeout_ms": 500, "retries": 3, "enabled": true}\n',
    "Explain in three short sentences why speculative decoding slows down at large batch sizes.\n",
]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _hardware_info(torch_mod: Any) -> dict[str, Any]:
    props = torch_mod.cuda.get_device_properties(0)
    gpu_name = str(props.name)
    mem_gb = round(props.total_memory / (1024**3), 2)
    bw_map = {"T4": 320.0, "L4": 300.0, "A100": 2039.0}
    bw_gbps = next((v for k, v in bw_map.items() if k in gpu_name), 300.0)
    try:
        load_1m = round(float(os.getloadavg()[0]), 3)
    except OSError:
        load_1m = 0.0
    return {
        "device": "cuda",
        "chip_or_gpu": gpu_name,
        "memory_gb": mem_gb,
        "theoretical_bw_gbps": bw_gbps,
        "load_avg_1m": load_1m,
        "is_simulated": False,
    }


def _time_generate(
    torch_mod: Any,
    model: Any,
    draft_model: Any | None,
    input_ids: Any,
    max_new_tokens: int,
    draft_k: int | None,
) -> tuple[float, int]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if draft_model is not None:
        kwargs["assistant_model"] = draft_model
        if draft_k is not None:
            kwargs["num_assistant_tokens"] = draft_k

    # Warmup
    with torch_mod.no_grad():
        _ = model.generate(input_ids, max_new_tokens=8, do_sample=False)
    torch_mod.cuda.synchronize()

    t0 = time.perf_counter()
    with torch_mod.no_grad():
        out = model.generate(input_ids, **kwargs)
    torch_mod.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    new_tokens = int(out.shape[0] * (out.shape[1] - input_ids.shape[1]))
    return elapsed_ms, new_tokens


def _time_forward_ms(
    torch_mod: Any,
    model: Any,
    input_ids: Any,
    past_key_values: Any | None,
    warmup: int = 3,
    iters: int = 10,
) -> float:
    with torch_mod.no_grad():
        for _ in range(warmup):
            _ = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=False)
    torch_mod.cuda.synchronize()
    start = torch_mod.cuda.Event(enable_timing=True)
    end = torch_mod.cuda.Event(enable_timing=True)
    times: list[float] = []
    with torch_mod.no_grad():
        for _ in range(iters):
            start.record()
            _ = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=False)
            end.record()
            torch_mod.cuda.synchronize()
            times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def _expected_tokens(k: int, alpha: float) -> float:
    if abs(1.0 - alpha) < 1e-9:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab GPU speculative decoding sweep.")
    parser.add_argument("--draft", default=DRAFT_MODEL_ID)
    parser.add_argument("--target", default=TARGET_MODEL_ID)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--batches", default="1,2,4,8,16")
    parser.add_argument("--ks", default="2,4,6")
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--ctx-len", type=int, default=64)
    parser.add_argument("--output", default="results/colab/colab_qwen_crossover.jsonl")
    args = parser.parse_args()

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for scripts/run_colab.py.")

    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(f"Loading target={args.target} and draft={args.draft} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=dtype).cuda().eval()
    draft = AutoModelForCausalLM.from_pretrained(args.draft, torch_dtype=dtype).cuda().eval()

    hw = _hardware_info(torch)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_params_m = round(sum(p.numel() for p in target.parameters()) / 1e6, 1)

    with out_path.open("w", encoding="utf-8") as handle:
        # 1. Real end-to-end Hugging Face assisted_decoding at B=1 (HF requires batch_size=1).
        enc1 = tokenizer([PROMPTS[0]], return_tensors="pt").to("cuda")
        base_ms, base_toks = _time_generate(
            torch, target, None, enc1["input_ids"], args.max_new_tokens, None
        )
        base_tok_s = base_toks / max(base_ms / 1000.0, 1e-9)
        handle.write(
            json.dumps(
                {
                    "schema_version": "inference-contract/v1",
                    "run_id": "colab-e2e-ar-b1",
                    "repo": "llm-inference-benchmark",
                    "timestamp_utc": _utc_now(),
                    "hardware": hw,
                    "model": {
                        "name": args.target,
                        "params_m": target_params_m,
                        "weight_bits": 16.0,
                        "kv_bits": 16.0,
                        "backend": "pytorch",
                    },
                    "config": {
                        "method": "e2e_autoregressive",
                        "context_len": int(enc1["input_ids"].shape[1]) + args.max_new_tokens,
                        "batch_size": 1,
                        "seed": 42,
                        "extra": {
                            "project": "llm-speculative-decoding",
                            "draft_k": 0,
                            "speedup": 1.0,
                        },
                    },
                    "latency": {
                        "decode_tok_s": round(base_tok_s, 2),
                        "tpot_ms_p50": round(base_ms / max(base_toks, 1.0), 3),
                    },
                }
            )
            + "\n"
        )
        handle.flush()
        print(f"[E2E B= 1] AR baseline: {base_tok_s:7.1f} tok/s ({base_ms:.1f} ms)")

        for k in ks:
            spec_ms, spec_toks = _time_generate(
                torch, target, draft, enc1["input_ids"], args.max_new_tokens, k
            )
            spec_tok_s = spec_toks / max(spec_ms / 1000.0, 1e-9)
            speedup = spec_tok_s / max(base_tok_s, 1e-9)
            handle.write(
                json.dumps(
                    {
                        "schema_version": "inference-contract/v1",
                        "run_id": f"colab-e2e-spec-b1-k{k}",
                        "repo": "llm-inference-benchmark",
                        "timestamp_utc": _utc_now(),
                        "hardware": hw,
                        "model": {
                            "name": f"{args.target}+{args.draft}",
                            "params_m": target_params_m,
                            "weight_bits": 16.0,
                            "kv_bits": 16.0,
                            "backend": "pytorch",
                        },
                        "config": {
                            "method": f"e2e_spec_decode_k{k}",
                            "context_len": int(enc1["input_ids"].shape[1]) + args.max_new_tokens,
                            "batch_size": 1,
                            "seed": 42,
                            "extra": {
                                "project": "llm-speculative-decoding",
                                "draft_k": k,
                                "speedup": round(speedup, 4),
                                "baseline_tok_s": round(base_tok_s, 2),
                            },
                        },
                        "latency": {
                            "decode_tok_s": round(spec_tok_s, 2),
                            "tpot_ms_p50": round(spec_ms / max(spec_toks, 1.0), 3),
                        },
                    }
                )
                + "\n"
            )
            handle.flush()
            print(f"[E2E B= 1, K={k}] Spec decode: {spec_tok_s:7.1f} tok/s ({speedup:.2f}x vs AR)")

        # 2. Batched CUDA-event step-ratio crossover across B=1,2,4,8,16 (KV-free verify cost).
        for bsz in batches:
            tok1 = torch.randint(0, 1000, (bsz, 1), device="cuda", dtype=torch.long)
            t_step_ms = _time_forward_ms(torch, target, tok1, None)
            d_step_ms = _time_forward_ms(torch, draft, tok1, None)
            ar_tok_s = bsz * 1000.0 / max(t_step_ms, 1e-6)
            handle.write(
                json.dumps(
                    {
                        "schema_version": "inference-contract/v1",
                        "run_id": f"colab-step-ar-b{bsz}",
                        "repo": "llm-inference-benchmark",
                        "timestamp_utc": _utc_now(),
                        "hardware": hw,
                        "model": {
                            "name": args.target,
                            "params_m": target_params_m,
                            "weight_bits": 16.0,
                            "kv_bits": 16.0,
                            "backend": "pytorch",
                        },
                        "config": {
                            "method": "step_autoregressive",
                            "context_len": args.ctx_len,
                            "batch_size": bsz,
                            "seed": 42,
                            "extra": {
                                "project": "llm-speculative-decoding",
                                "draft_k": 0,
                                "speedup": 1.0,
                                "target_step_ms": round(t_step_ms, 4),
                                "draft_step_ms": round(d_step_ms, 4),
                            },
                        },
                        "latency": {
                            "decode_tok_s": round(ar_tok_s, 2),
                            "tpot_ms_p50": round(t_step_ms, 3),
                        },
                    }
                )
                + "\n"
            )
            handle.flush()
            for k in ks:
                tokk = torch.randint(0, 1000, (bsz, k + 1), device="cuda", dtype=torch.long)
                t_ver_ms = _time_forward_ms(torch, target, tokk, None)
                exp_toks = _expected_tokens(k, args.alpha)
                round_ms = k * d_step_ms + t_ver_ms
                spec_tok_s = bsz * exp_toks * 1000.0 / max(round_ms, 1e-6)
                speedup = (exp_toks * t_step_ms) / max(round_ms, 1e-6)
                handle.write(
                    json.dumps(
                        {
                            "schema_version": "inference-contract/v1",
                            "run_id": f"colab-step-spec-b{bsz}-k{k}",
                            "repo": "llm-inference-benchmark",
                            "timestamp_utc": _utc_now(),
                            "hardware": hw,
                            "model": {
                                "name": f"{args.target}+{args.draft}",
                                "params_m": target_params_m,
                                "weight_bits": 16.0,
                                "kv_bits": 16.0,
                                "backend": "pytorch",
                            },
                            "config": {
                                "method": f"step_ratio_k{k}",
                                "context_len": args.ctx_len,
                                "batch_size": bsz,
                                "seed": 42,
                                "extra": {
                                    "project": "llm-speculative-decoding",
                                    "draft_k": k,
                                    "alpha": args.alpha,
                                    "expected_tokens": round(exp_toks, 4),
                                    "target_step_ms": round(t_step_ms, 4),
                                    "target_verify_ms": round(t_ver_ms, 4),
                                    "draft_k_ms": round(k * d_step_ms, 4),
                                    "speedup": round(speedup, 4),
                                },
                            },
                            "latency": {
                                "decode_tok_s": round(spec_tok_s, 2),
                                "tpot_ms_p50": round(round_ms / exp_toks, 3),
                            },
                        }
                    )
                    + "\n"
                )
                handle.flush()
                print(
                    f"[STEP B={bsz:2d}, K={k}] t1={t_step_ms:.2f}ms tv={t_ver_ms:.2f}ms "
                    f"dk={k * d_step_ms:.2f}ms -> {speedup:.2f}x ({spec_tok_s:.1f} tok/s)"
                )

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
