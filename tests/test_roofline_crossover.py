"""Unit tests for analytical roofline crossover monotonicity and bounds."""

from __future__ import annotations

import pytest

from llm_spec.roofline_crossover import (
    ACCELERATORS,
    QWEN_PAIR,
    compute_analytical_crossover,
    expected_accepted_tokens,
)


def test_expected_accepted_tokens_bounds_and_monotonicity() -> None:
    assert expected_accepted_tokens(0.0, 4) == pytest.approx(1.0)
    assert expected_accepted_tokens(1.0, 4) == pytest.approx(5.0)
    vals = [expected_accepted_tokens(a, 4) for a in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert vals == sorted(vals)


def test_crossover_flips_from_speedup_to_slowdown() -> None:
    pts = compute_analytical_crossover(
        accelerators=ACCELERATORS,
        model_pair=QWEN_PAIR,
        batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        draft_k=4,
        alpha=0.75,
        context_len=1024,
    )
    for accel in ACCELERATORS:
        series = [p for p in pts if p.accelerator == accel.name]
        b1 = next(p for p in series if p.batch_size == 1)
        b_hi = next(p for p in series if p.batch_size == 512)
        assert b1.predicted_speedup > 1.0, f"Expected speedup at B=1 on {accel.name}"
        assert b_hi.predicted_speedup < 1.0, f"Expected slowdown at B=512 on {accel.name}"
        assert b_hi.regime == "compute_bound"
        assert b_hi.arithmetic_intensity > b1.arithmetic_intensity
