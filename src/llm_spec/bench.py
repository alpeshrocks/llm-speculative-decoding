"""Offline benchmark suite generating raw ``inference-contract/v1`` JSONL rows."""

from __future__ import annotations

from pathlib import Path

import torch

from llm_spec.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    append_jsonl,
    detect_host_hardware,
    get_load_avg_1m,
    utc_now_iso,
)
from llm_spec.prompt_lookup import prompt_lookup_decode
from llm_spec.roofline_crossover import (
    ACCELERATORS,
    QWEN_PAIR,
    compute_analytical_crossover,
    measure_empirical_batch_crossover,
)
from llm_spec.speculative import (
    speculative_decode,
    target_autoregressive_decode,
    verify_rejection_sampling_distribution,
)
from llm_spec.tiny_gpt import TinyGPT, train_paired_models
from llm_spec.tree_spec import tree_speculative_decode

PROJECT_TAG = "llm-speculative-decoding"


def _set_thread_caps(threads: int = 4) -> None:
    torch.set_num_threads(threads)


def build_synthetic_workloads(vocab_size: int = 160) -> dict[str, list[int]]:
    """Return assistant-authored synthetic prompts covering four distinct regimes.

    - ``code_edit``: repeated code-like motifs matching the training grammar.
    - ``json_transform``: structured key-value spans with repeated schemas.
    - ``agent_trace``: repeated tool-call headers followed by copied arguments.
    - ``novel_prose``: deterministic non-repeating tokens (negative control).
    """
    code_motif = [10, 11, 12, 13, 14, 15, 16, 17]
    json_motif = [20, 21, 22, 23, 24, 25, 22, 23]
    agent_motif = [30, 31, 32, 33, 34, 35, 36, 37]
    code_edit = [*code_motif, 71, *code_motif, 72, *code_motif[:4]]
    json_transform = [*json_motif, 81, 82, *json_motif, 83, 84, *json_motif[:4]]
    agent_trace = [*agent_motif, 91, 92, *agent_motif, 93, *agent_motif[:4]]

    gen = torch.Generator().manual_seed(999)
    novel_prose = [int(t) for t in torch.randint(100, vocab_size, (32,), generator=gen).tolist()]
    return {
        "code_edit": code_edit,
        "json_transform": json_transform,
        "agent_trace": agent_trace,
        "novel_prose": novel_prose,
    }


def _model_info(target: TinyGPT, name: str) -> ModelInfo:
    return ModelInfo(
        name=name,
        params_m=round(target.num_parameters() / 1e6, 4),
        weight_bits=32.0,
        kv_bits=32.0,
        backend="pytorch",
    )


def _clear_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def run_correctness(
    target: TinyGPT,
    draft: TinyGPT,
    output_path: Path,
    hw: HardwareInfo,
    max_new_tokens: int = 24,
    seed: int = 42,
) -> dict[str, bool | float]:
    """Verify greedy exactness across all decoders plus stochastic rejection sampling."""
    _clear_file(output_path)
    workloads = build_synthetic_workloads(target.cfg.vocab_size)
    prompts = list(workloads.values())

    spec_matches = 0
    pld_matches = 0
    tree_matches = 0
    for prompt in prompts:
        base_toks, _ = target_autoregressive_decode(target, prompt, max_new_tokens, temperature=0.0)
        spec_toks, _ = speculative_decode(
            target, draft, prompt, max_new_tokens, draft_k=4, temperature=0.0
        )
        pld_toks, _ = prompt_lookup_decode(
            target, prompt, max_new_tokens, max_ngram=4, min_ngram=2, max_draft_len=6
        )
        tree_toks, _ = tree_speculative_decode(
            target, draft, prompt, max_new_tokens, branching=(3, 2)
        )
        if spec_toks == base_toks:
            spec_matches += 1
        if pld_toks == base_toks:
            pld_matches += 1
        if tree_toks == base_toks:
            tree_matches += 1

    n_prompts = len(prompts)
    for method, hits in (
        ("greedy_exact_spec", spec_matches),
        ("greedy_exact_prompt_lookup", pld_matches),
        ("greedy_exact_tree_spec", tree_matches),
    ):
        rec = InferenceRecord(
            run_id=f"correctness-{method}",
            timestamp_utc=utc_now_iso(),
            hardware=hw,
            model=_model_info(target, "tiny-gpt-paired"),
            config=RunConfig(
                method=method,
                calibration_source="synthetic-workloads",
                context_len=max_new_tokens,
                batch_size=1,
                seed=seed,
                extra={"project": PROJECT_TAG, "suite": "correctness"},
            ),
            quality=QualityMetrics(
                suite="greedy_exactness",
                metric="exact_match_rate",
                value=hits / n_prompts,
                n=n_prompts,
            ),
        )
        append_jsonl(output_path, rec)

    # Stochastic discrete distribution check (known target p vs mismatched draft q).
    p_dist = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
    q_dist = [0.15, 0.30, 0.20, 0.10, 0.15, 0.10]
    dist_check = verify_rejection_sampling_distribution(p_dist, q_dist, n_samples=40_000, seed=seed)
    dist_rec = InferenceRecord(
        run_id="correctness-rejection-sampling-dist",
        timestamp_utc=utc_now_iso(),
        hardware=hw,
        model=_model_info(target, "discrete-oracle-6way"),
        config=RunConfig(
            method="rejection_sampling_exactness",
            calibration_source="known-discrete-p-q",
            context_len=1,
            batch_size=1,
            seed=seed,
            extra={
                "project": PROJECT_TAG,
                "suite": "correctness",
                "tvd": round(dist_check["tvd"], 6),
                "chi2": round(dist_check["chi2"], 4),
                "df": int(dist_check["df"]),
                "p_value": round(dist_check["p_value"], 5),
                "expected_accept_rate": round(dist_check["expected_accept_rate"], 4),
                "observed_accept_rate": round(dist_check["observed_accept_rate"], 4),
            },
        ),
        quality=QualityMetrics(
            suite="stochastic_exactness",
            metric="chi2_p_value",
            value=round(dist_check["p_value"], 5),
            n=int(dist_check["n_samples"]),
        ),
    )
    append_jsonl(output_path, dist_rec)
    return {
        "spec_exact": spec_matches == n_prompts,
        "pld_exact": pld_matches == n_prompts,
        "tree_exact": tree_matches == n_prompts,
        "tvd": dist_check["tvd"],
        "p_value": dist_check["p_value"],
    }


def run_ablation_k(
    target: TinyGPT,
    draft: TinyGPT,
    output_path: Path,
    hw: HardwareInfo,
    k_values: tuple[int, ...] = (1, 2, 4, 6, 8),
    max_new_tokens: int = 40,
    seed: int = 42,
) -> None:
    """Measure acceptance rate and forward-pass savings across draft length K."""
    _clear_file(output_path)
    workloads = build_synthetic_workloads(target.cfg.vocab_size)
    eval_prompts = [
        workloads["code_edit"],
        workloads["json_transform"],
        workloads["agent_trace"],
    ]

    # Measure baseline target autoregressive cost on the same prompts.
    base_passes = 0
    base_ms = 0.0
    base_tokens = 0
    for prompt in eval_prompts:
        _, b_stats = target_autoregressive_decode(target, prompt, max_new_tokens, temperature=0.0)
        base_passes += b_stats.target_forward_passes
        base_ms += b_stats.wall_time_ms
        base_tokens += b_stats.generated_tokens

    base_rec = InferenceRecord(
        run_id="ablation-k-baseline-ar",
        timestamp_utc=utc_now_iso(),
        hardware=hw,
        model=_model_info(target, "tiny-gpt-target"),
        config=RunConfig(
            method="autoregressive_baseline",
            calibration_source="synthetic-structured",
            context_len=max_new_tokens,
            batch_size=1,
            seed=seed,
            extra={
                "project": PROJECT_TAG,
                "draft_k": 0,
                "acceptance_rate": 0.0,
                "mean_accepted_per_round": 0.0,
                "tokens_per_target_pass": round(base_tokens / max(base_passes, 1), 4),
                "target_forward_passes": base_passes,
                "draft_forward_passes": 0,
                "speedup_vs_ar_wall": 1.0,
                "temperature": 0.0,
            },
        ),
        latency=LatencyMetrics(
            tpot_ms_p50=round(base_ms / max(base_tokens, 1), 4),
            decode_tok_s=round(base_tokens / max(base_ms / 1000.0, 1e-9), 2),
        ),
    )
    append_jsonl(output_path, base_rec)

    for temp in (0.0, 1.0):
        for k in k_values:
            proposed = 0
            accepted = 0
            t_passes = 0
            d_passes = 0
            rounds = 0
            gen_toks = 0
            wall_ms = 0.0
            rollbacks = 0
            for idx, prompt in enumerate(eval_prompts):
                gen = torch.Generator().manual_seed(seed + idx + k * 10) if temp > 0 else None
                _, st = speculative_decode(
                    target,
                    draft,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    draft_k=k,
                    temperature=temp,
                    generator=gen,
                )
                proposed += st.draft_proposed_tokens
                accepted += st.draft_accepted_tokens
                t_passes += st.target_forward_passes
                d_passes += st.draft_forward_passes
                rounds += st.rounds
                gen_toks += st.generated_tokens
                wall_ms += st.wall_time_ms
                rollbacks += st.kv_rollbacks

            acc_rate = accepted / max(proposed, 1)
            mean_acc = accepted / max(rounds, 1)
            toks_per_t = gen_toks / max(t_passes, 1)
            wall_speedup = base_ms / max(wall_ms, 1e-9)
            rec = InferenceRecord(
                run_id=f"ablation-k-{k}-t{temp:.1f}",
                timestamp_utc=utc_now_iso(),
                hardware=hw,
                model=_model_info(target, "tiny-gpt-target+draft"),
                config=RunConfig(
                    method=f"spec_decode_k{k}_t{temp:.1f}",
                    calibration_source="synthetic-structured",
                    context_len=max_new_tokens,
                    batch_size=1,
                    seed=seed,
                    extra={
                        "project": PROJECT_TAG,
                        "draft_k": k,
                        "temperature": temp,
                        "acceptance_rate": round(acc_rate, 4),
                        "mean_accepted_per_round": round(mean_acc, 4),
                        "tokens_per_target_pass": round(toks_per_t, 4),
                        "target_forward_passes": t_passes,
                        "draft_forward_passes": d_passes,
                        "kv_rollbacks": rollbacks,
                        "speedup_vs_ar_wall": round(wall_speedup, 4),
                        "target_pass_ratio": round(base_passes / max(t_passes, 1), 4),
                    },
                ),
                quality=QualityMetrics(
                    suite="ablation_k",
                    metric="acceptance_rate",
                    value=round(acc_rate, 4),
                    n=proposed,
                ),
                latency=LatencyMetrics(
                    tpot_ms_p50=round(wall_ms / max(gen_toks, 1), 4),
                    decode_tok_s=round(gen_toks / max(wall_ms / 1000.0, 1e-9), 2),
                ),
            )
            append_jsonl(output_path, rec)


def run_prompt_lookup_bench(
    target: TinyGPT,
    output_path: Path,
    hw: HardwareInfo,
    max_new_tokens: int = 40,
    seed: int = 42,
) -> None:
    """Compare zero-draft prompt-lookup decoding on structured vs novel prose."""
    _clear_file(output_path)
    workloads = build_synthetic_workloads(target.cfg.vocab_size)
    for name, prompt in workloads.items():
        _, base_st = target_autoregressive_decode(target, prompt, max_new_tokens, temperature=0.0)
        _, pld_st = prompt_lookup_decode(
            target,
            prompt,
            max_new_tokens=max_new_tokens,
            max_ngram=4,
            min_ngram=2,
            max_draft_len=6,
            temperature=0.0,
        )
        rec = InferenceRecord(
            run_id=f"prompt-lookup-{name}",
            timestamp_utc=utc_now_iso(),
            hardware=hw,
            model=_model_info(target, "tiny-gpt-target"),
            config=RunConfig(
                method="prompt_lookup",
                calibration_source=name,
                context_len=len(prompt) + max_new_tokens,
                batch_size=1,
                seed=seed,
                extra={
                    "project": PROJECT_TAG,
                    "workload": name,
                    "hit_rate": round(pld_st.hit_rate, 4),
                    "acceptance_rate": round(pld_st.acceptance_rate, 4),
                    "lookup_hits": pld_st.lookup_hits,
                    "lookup_misses": pld_st.lookup_misses,
                    "tokens_per_target_pass": round(pld_st.tokens_per_target_pass, 4),
                    "baseline_target_passes": base_st.target_forward_passes,
                    "pld_target_passes": pld_st.target_forward_passes,
                    "target_pass_ratio": round(
                        base_st.target_forward_passes / max(pld_st.target_forward_passes, 1), 4
                    ),
                    "speedup_vs_ar_wall": round(
                        base_st.wall_time_ms / max(pld_st.wall_time_ms, 1e-9), 4
                    ),
                },
            ),
            quality=QualityMetrics(
                suite="prompt_lookup",
                metric="acceptance_rate",
                value=round(pld_st.acceptance_rate, 4),
                n=pld_st.draft_proposed_tokens,
            ),
            latency=LatencyMetrics(
                tpot_ms_p50=round(pld_st.wall_time_ms / max(pld_st.generated_tokens, 1), 4),
                decode_tok_s=round(pld_st.tok_per_sec, 2),
            ),
        )
        append_jsonl(output_path, rec)


def run_tree_vs_linear(
    target: TinyGPT,
    draft: TinyGPT,
    output_path: Path,
    hw: HardwareInfo,
    max_new_tokens: int = 36,
    seed: int = 42,
) -> None:
    """Compare linear draft chains against multi-branch tree verification."""
    _clear_file(output_path)
    workloads = build_synthetic_workloads(target.cfg.vocab_size)
    eval_prompts = [
        workloads["code_edit"],
        workloads["json_transform"],
        workloads["agent_trace"],
        workloads["novel_prose"],
    ]

    configs: list[tuple[str, tuple[int, ...] | int]] = [
        ("linear_k2", 2),
        ("linear_k3", 3),
        ("tree_2x2", (2, 2)),
        ("tree_3x2", (3, 2)),
        ("tree_2x2x1", (2, 2, 1)),
    ]

    for label, spec in configs:
        accepted = 0
        rounds = 0
        t_passes = 0
        gen_toks = 0
        nodes_verified = 0
        wall_ms = 0.0
        for prompt in eval_prompts:
            if isinstance(spec, int):
                _, st_lin = speculative_decode(
                    target, draft, prompt, max_new_tokens, draft_k=spec, temperature=0.0
                )
                accepted += st_lin.draft_accepted_tokens
                rounds += st_lin.rounds
                t_passes += st_lin.target_forward_passes
                gen_toks += st_lin.generated_tokens
                nodes_verified += st_lin.draft_proposed_tokens
                wall_ms += st_lin.wall_time_ms
            else:
                _, st_tree = tree_speculative_decode(
                    target, draft, prompt, max_new_tokens, branching=spec
                )
                accepted += st_tree.draft_accepted_tokens
                rounds += st_tree.rounds
                t_passes += st_tree.target_forward_passes
                gen_toks += st_tree.generated_tokens
                nodes_verified += st_tree.tree_nodes_verified
                wall_ms += st_tree.wall_time_ms

        mean_acc = accepted / max(rounds, 1)
        mean_nodes = nodes_verified / max(rounds, 1)
        toks_per_t = gen_toks / max(t_passes, 1)
        rec = InferenceRecord(
            run_id=f"tree-vs-linear-{label}",
            timestamp_utc=utc_now_iso(),
            hardware=hw,
            model=_model_info(target, "tiny-gpt-target+draft"),
            config=RunConfig(
                method=label,
                calibration_source="synthetic-all-workloads",
                context_len=max_new_tokens,
                batch_size=1,
                seed=seed,
                extra={
                    "project": PROJECT_TAG,
                    "topology": "linear" if isinstance(spec, int) else "tree",
                    "branching": spec if isinstance(spec, int) else list(spec),
                    "mean_accepted_per_round": round(mean_acc, 4),
                    "mean_nodes_per_round": round(mean_nodes, 4),
                    "tokens_per_target_pass": round(toks_per_t, 4),
                    "target_forward_passes": t_passes,
                },
            ),
            quality=QualityMetrics(
                suite="tree_vs_linear",
                metric="mean_accepted_per_round",
                value=round(mean_acc, 4),
                n=rounds,
            ),
            latency=LatencyMetrics(
                tpot_ms_p50=round(wall_ms / max(gen_toks, 1), 4),
                decode_tok_s=round(gen_toks / max(wall_ms / 1000.0, 1e-9), 2),
            ),
        )
        append_jsonl(output_path, rec)


def run_crossover(
    output_path: Path,
    hw: HardwareInfo,
    quick: bool = False,
    seed: int = 42,
) -> None:
    """Emit analytical (simulated) and empirical (local M3 measured) crossover rows."""
    _clear_file(output_path)

    # 1. Analytical roofline curves (is_simulated=True).
    analytical = compute_analytical_crossover(
        accelerators=ACCELERATORS,
        model_pair=QWEN_PAIR,
        batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        draft_k=4,
        alpha=0.75,
        context_len=1024,
    )
    for pt in analytical:
        accel_spec = next(a for a in ACCELERATORS if a.name == pt.accelerator)
        sim_hw = HardwareInfo(
            device="simulated",
            chip_or_gpu=pt.accelerator,
            memory_gb=accel_spec.memory_gb,
            theoretical_bw_gbps=accel_spec.mem_bw_gbps,
            load_avg_1m=0.0,
            is_simulated=True,
        )
        rec = InferenceRecord(
            run_id=f"crossover-sim-{pt.accelerator.split()[1].lower()}-b{pt.batch_size}",
            timestamp_utc=utc_now_iso(),
            hardware=sim_hw,
            model=ModelInfo(
                name=QWEN_PAIR.name,
                params_m=round(QWEN_PAIR.target_params_b * 1000.0, 1),
                weight_bits=16.0,
                kv_bits=16.0,
                backend="fake",
            ),
            config=RunConfig(
                method="roofline_analytical",
                calibration_source="nominal-spec-sheet",
                context_len=pt.context_len,
                batch_size=pt.batch_size,
                seed=seed,
                extra={
                    "project": PROJECT_TAG,
                    "draft_k": pt.draft_k,
                    "alpha": pt.alpha,
                    "arithmetic_intensity": round(pt.arithmetic_intensity, 3),
                    "ridge_point": round(pt.ridge_point, 3),
                    "expected_tokens_per_round": round(pt.expected_tokens_per_round, 4),
                    "target_step_ms": round(pt.target_step_ms, 4),
                    "spec_round_ms": round(pt.spec_round_ms, 4),
                    "speedup": round(pt.predicted_speedup, 4),
                    "regime": pt.regime,
                },
            ),
            latency=LatencyMetrics(
                tpot_ms_p50=round(pt.spec_round_ms / pt.expected_tokens_per_round, 4),
            ),
        )
        append_jsonl(output_path, rec)

    # 2. Empirical PyTorch TinyGPT batch-size measurements (is_simulated=False).
    batch_sizes = (1, 2, 4, 8, 16) if quick else (1, 2, 4, 8, 16, 32, 64)
    repeats = 4 if quick else 8
    empirical = measure_empirical_batch_crossover(
        batch_sizes=batch_sizes,
        draft_k=4,
        alpha=0.75,
        prompt_len=32,
        repeats=repeats,
        seed=seed,
    )
    # Refresh load average after measurement window.
    measured_hw = HardwareInfo(
        device=hw.device,
        chip_or_gpu=hw.chip_or_gpu,
        memory_gb=hw.memory_gb,
        theoretical_bw_gbps=hw.theoretical_bw_gbps,
        load_avg_1m=get_load_avg_1m(),
        is_simulated=False,
    )
    for ep in empirical:
        rec = InferenceRecord(
            run_id=f"crossover-measured-m3-b{ep.batch_size}",
            timestamp_utc=utc_now_iso(),
            hardware=measured_hw,
            model=ModelInfo(
                name="tiny-gpt-4l-192d+2l-64d",
                params_m=2.0,
                weight_bits=32.0,
                kv_bits=32.0,
                backend="pytorch",
            ),
            config=RunConfig(
                method="empirical_tiny_gpt_batch",
                calibration_source="synthetic-fixed-alpha-0.75",
                context_len=32,
                batch_size=ep.batch_size,
                seed=seed,
                extra={
                    "project": PROJECT_TAG,
                    "draft_k": ep.draft_k,
                    "alpha": ep.alpha,
                    "target_step_ms": round(ep.target_step_ms, 4),
                    "target_verify_ms": round(ep.target_verify_ms, 4),
                    "draft_k_ms": round(ep.draft_k_ms, 4),
                    "speedup": round(ep.measured_speedup, 4),
                    "target_tok_s": round(ep.target_tok_s, 2),
                    "spec_tok_s": round(ep.spec_tok_s, 2),
                },
            ),
            latency=LatencyMetrics(
                tpot_ms_p50=round(ep.target_step_ms, 4),
                decode_tok_s=round(ep.spec_tok_s, 2),
            ),
        )
        append_jsonl(output_path, rec)


def run_all_benchmarks(
    output_dir: Path,
    quick: bool = False,
    seed: int = 42,
) -> dict[str, bool | float]:
    """Run every local ablation and write raw contract JSONL files incrementally."""
    _set_thread_caps(4)
    output_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_host_hardware(device="cpu")

    t_steps = 40 if quick else 70
    d_steps = 30 if quick else 45
    target, draft = train_paired_models(
        seed=seed,
        vocab_size=160,
        target_steps=t_steps,
        draft_steps=d_steps,
        max_seq_len=256,
    )

    correctness_summary = run_correctness(
        target, draft, output_dir / "correctness.jsonl", hw, max_new_tokens=24, seed=seed
    )
    run_ablation_k(
        target,
        draft,
        output_dir / "ablation_k.jsonl",
        hw,
        k_values=(1, 2, 4) if quick else (1, 2, 4, 6, 8),
        max_new_tokens=28 if quick else 40,
        seed=seed,
    )
    run_prompt_lookup_bench(
        target,
        output_dir / "prompt_lookup.jsonl",
        hw,
        max_new_tokens=28 if quick else 40,
        seed=seed,
    )
    run_tree_vs_linear(
        target,
        draft,
        output_dir / "tree_vs_linear.jsonl",
        hw,
        max_new_tokens=24 if quick else 36,
        seed=seed,
    )
    run_crossover(output_dir / "crossover.jsonl", hw, quick=quick, seed=seed)
    return correctness_summary
