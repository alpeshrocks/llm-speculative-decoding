"""Schema validation tests for ``inference-contract/v1``."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_spec.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
    append_jsonl,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)


def _sample_record(run_id: str = "r1") -> InferenceRecord:
    return InferenceRecord(
        run_id=run_id,
        timestamp_utc=utc_now_iso(),
        hardware=HardwareInfo(
            device="cpu",
            chip_or_gpu="Apple Silicon (arm64, shared host)",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=1.25,
            is_simulated=False,
        ),
        model=ModelInfo(
            name="tiny-gpt",
            params_m=0.82,
            weight_bits=32.0,
            kv_bits=32.0,
            backend="pytorch",
        ),
        config=RunConfig(
            method="spec_decode_k4",
            context_len=64,
            batch_size=1,
            seed=42,
            extra={"project": "llm-speculative-decoding", "draft_k": 4},
        ),
        quality=QualityMetrics(suite="exact", metric="exact_match_rate", value=1.0, n=4),
        latency=LatencyMetrics(decode_tok_s=123.4, tpot_ms_p50=8.1),
    )


def test_round_trip_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "out.jsonl"
    rec1 = _sample_record("r1")
    rec2 = _sample_record("r2")
    write_jsonl(path, [rec1])
    append_jsonl(path, rec2)
    loaded = read_jsonl(path)
    assert loaded == [rec1, rec2]
    assert loaded[0].schema_version == "inference-contract/v1"
    assert loaded[0].repo == "llm-inference-benchmark"


def test_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        HardwareInfo(
            device="cpu",
            chip_or_gpu="test",
            memory_gb=16.0,
            theoretical_bw_gbps=100.0,
            load_avg_1m=0.0,
            is_simulated=False,
            unexpected_field="boom",  # type: ignore[call-arg]
        )


def test_requires_timezone_in_timestamp() -> None:
    with pytest.raises(ValidationError):
        InferenceRecord(
            run_id="bad-ts",
            timestamp_utc="2026-01-01T00:00:00",
            hardware=HardwareInfo(
                device="cpu",
                chip_or_gpu="test",
                memory_gb=16.0,
                theoretical_bw_gbps=100.0,
                load_avg_1m=0.0,
                is_simulated=False,
            ),
            model=ModelInfo(
                name="tiny",
                params_m=1.0,
                weight_bits=16.0,
                kv_bits=16.0,
                backend="pytorch",
            ),
            config=RunConfig(method="m", context_len=16),
        )
