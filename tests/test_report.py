"""Tests for partial and full report rendering (Markdown, README, SVG)."""

from __future__ import annotations

from pathlib import Path

from llm_spec.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    utc_now_iso,
    write_jsonl,
)
from llm_spec.report import RESULTS_END, RESULTS_START, build_results_markdown, generate_reports


def _make_record(
    run_id: str, method: str, is_sim: bool, bsz: int = 1, speedup: float = 1.5
) -> InferenceRecord:
    return InferenceRecord(
        run_id=run_id,
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="simulated" if is_sim else "cpu",
            chip_or_gpu="NVIDIA T4 (16GB)" if is_sim else "Apple Silicon (arm64, shared host)",
            memory_gb=16.0,
            theoretical_bw_gbps=320.0 if is_sim else 100.0,
            load_avg_1m=0.0 if is_sim else 1.5,
            is_simulated=is_sim,
        ),
        model=ModelInfo(
            name="test-model",
            params_m=1.0,
            weight_bits=16.0,
            kv_bits=16.0,
            backend="fake" if is_sim else "pytorch",
        ),
        config=RunConfig(
            method=method,
            context_len=32,
            batch_size=bsz,
            seed=42,
            extra={
                "project": "llm-speculative-decoding",
                "draft_k": 4,
                "temperature": 0.0,
                "acceptance_rate": 0.75,
                "mean_accepted_per_round": 2.5,
                "tokens_per_target_pass": 3.0,
                "target_forward_passes": 10,
                "speedup_vs_ar_wall": speedup,
                "workload": "code_edit",
                "hit_rate": 0.8,
                "baseline_target_passes": 20,
                "pld_target_passes": 10,
                "target_pass_ratio": 2.0,
                "topology": "tree",
                "mean_nodes_per_round": 6.0,
                "speedup": speedup,
                "regime": "memory_bound" if bsz < 16 else "compute_bound",
                "target_step_ms": 1.0,
                "target_verify_ms": 1.5,
                "draft_k_ms": 0.4,
            },
        ),
        quality=QualityMetrics(suite="s", metric="exact_match_rate", value=1.0, n=4),
        latency=LatencyMetrics(decode_tok_s=100.0, tpot_ms_p50=10.0),
    )


def test_partial_run_report(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    write_jsonl(results_dir / "ablation_k.jsonl", [_make_record("a1", "spec_decode_k4", False)])
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{RESULTS_START}\nold\n{RESULTS_END}\n", encoding="utf-8")
    svg = tmp_path / "docs" / "plot.svg"

    md_path = generate_reports(results_dir, svg, readme)
    assert md_path.exists()
    assert svg.exists()
    assert "<svg" in svg.read_text(encoding="utf-8")
    content = readme.read_text(encoding="utf-8")
    assert "Partial run detected (1/5" in content
    assert "old" not in content


def test_full_run_report_separates_sim_and_measured(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    write_jsonl(results_dir / "correctness.jsonl", [_make_record("c1", "greedy_exact_spec", False)])
    write_jsonl(results_dir / "ablation_k.jsonl", [_make_record("a1", "spec_decode_k4", False)])
    write_jsonl(results_dir / "prompt_lookup.jsonl", [_make_record("p1", "prompt_lookup", False)])
    write_jsonl(results_dir / "tree_vs_linear.jsonl", [_make_record("t1", "tree_3x2", False)])
    write_jsonl(
        results_dir / "crossover.jsonl",
        [
            _make_record("x1", "roofline_analytical", True, bsz=1, speedup=2.1),
            _make_record("x2", "roofline_analytical", True, bsz=64, speedup=0.7),
            _make_record("x3", "empirical_tiny_gpt_batch", False, bsz=1, speedup=1.3),
        ],
    )
    md = build_results_markdown(results_dir)
    assert "Partial run detected" not in md
    assert "is_simulated=true" in md
    assert "is_simulated=false" in md
    assert md.index("is_simulated=true") < md.index("is_simulated=false")
