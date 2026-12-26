"""Generate SVG plot, ``RESULTS.md``, and README results tables from raw JSONL."""

from __future__ import annotations

import math
from pathlib import Path

from llm_spec.contract import InferenceRecord, read_jsonl

RESULTS_START = "<!-- RESULTS:START -->"
RESULTS_END = "<!-- RESULTS:END -->"


def _load_optional(path: Path) -> list[InferenceRecord]:
    if not path.exists():
        return []
    return read_jsonl(path)


def render_crossover_svg(
    crossover_records: list[InferenceRecord],
    ablation_records: list[InferenceRecord],
    output_path: Path,
) -> None:
    """Render a crisp two-panel SVG chart from raw JSONL records."""
    sim_rows = [r for r in crossover_records if r.hardware.is_simulated]
    emp_rows = [r for r in crossover_records if not r.hardware.is_simulated]

    width, height = 920, 390
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="24" y="28" font-size="15" font-weight="600" fill="#111827">'
        "Speculative decoding crossover: analytical roofline vs. measured host decode</text>",
        '<text x="24" y="46" font-size="11" fill="#4b5563">'
        "Left: analytical FP16 Qwen2.5-3B/0.5B (K=4, alpha=0.75, is_simulated=true). "
        "Right: measured PyTorch TinyGPT on shared Apple M3 (is_simulated=false).</text>",
    ]

    # --- Panel 1: Analytical roofline crossover across accelerators ---
    px, py, pw, ph = 64, 78, 390, 240
    lines.append(
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" '
        'fill="#f9fafb" stroke="#e5e7eb" stroke-width="1"/>'
    )
    lines.append(
        f'<text x="{px + pw / 2:.1f}" y="{py - 10}" font-size="12" font-weight="600" '
        'text-anchor="middle" fill="#1f2937">Analytical speedup vs. batch size (log2 x)</text>'
    )

    batches = sorted({r.config.batch_size for r in sim_rows}) or [1, 2, 4, 8, 16, 32, 64, 128, 256]
    max_speedup = max((float(r.config.extra.get("speedup", 1.0)) for r in sim_rows), default=3.0)
    y_max = max(2.5, math.ceil(max_speedup * 2.0) / 2.0)
    y_min = 0.0

    def x_sim(bsz: int) -> float:
        log_min = math.log2(min(batches))
        log_max = max(log_min + 1.0, math.log2(max(batches)))
        return px + 14 + (math.log2(bsz) - log_min) / (log_max - log_min) * (pw - 28)

    def y_sim(val: float) -> float:
        return py + ph - 12 - (val - y_min) / (y_max - y_min) * (ph - 24)

    # Y ticks and horizontal grid
    tick = 0.0
    while tick <= y_max + 1e-6:
        yt = y_sim(tick)
        lines.append(
            f'<line x1="{px}" y1="{yt:.1f}" x2="{px + pw}" y2="{yt:.1f}" '
            'stroke="#e5e7eb" stroke-width="0.8"/>'
        )
        lines.append(
            f'<text x="{px - 8}" y="{yt + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="#4b5563">{tick:.1f}x</text>'
        )
        tick += 0.5

    # Break-even 1.0x line
    y1 = y_sim(1.0)
    lines.append(
        f'<line x1="{px}" y1="{y1:.1f}" x2="{px + pw}" y2="{y1:.1f}" '
        'stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{px + pw - 6}" y="{y1 - 5:.1f}" font-size="9.5" text-anchor="end" '
        'fill="#b91c1c">1.0x break-even</text>'
    )

    for bsz in batches:
        xt = x_sim(bsz)
        lines.append(
            f'<text x="{xt:.1f}" y="{py + ph + 15}" font-size="9.5" text-anchor="middle" '
            f'fill="#4b5563">{bsz}</text>'
        )
    lines.append(
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 33}" font-size="10.5" text-anchor="middle" '
        'fill="#374151">Batch size (sequences)</text>'
    )

    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
    accels = list(dict.fromkeys(r.hardware.chip_or_gpu for r in sim_rows))
    for i, accel in enumerate(accels):
        pts = sorted(
            (r for r in sim_rows if r.hardware.chip_or_gpu == accel),
            key=lambda r: r.config.batch_size,
        )
        coords = " ".join(
            f"{x_sim(r.config.batch_size):.1f},{y_sim(float(r.config.extra['speedup'])):.1f}"
            for r in pts
        )
        color = palette[i % len(palette)]
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.1" points="{coords}"/>'
        )
        for r in pts:
            cx = x_sim(r.config.batch_size)
            cy = y_sim(float(r.config.extra["speedup"]))
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.7" fill="{color}"/>')

        # Legend row under panel 1
        lx = px + (i % 2) * 195
        ly = py + ph + 50 + (i // 2) * 16
        lines.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 16}" y2="{ly}" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        lines.append(
            f'<text x="{lx + 21}" y="{ly + 3.5}" font-size="10" fill="#1f2937">{accel}</text>'
        )

    if not sim_rows:
        lines.append(
            f'<text x="{px + pw / 2:.1f}" y="{py + ph / 2:.1f}" font-size="11" '
            'text-anchor="middle" fill="#6b7280">No analytical crossover rows found</text>'
        )

    # --- Panel 2: Empirical M3 batch crossover OR acceptance vs K ---
    rx, ry, rw, rh = 504, 78, 390, 240
    lines.append(
        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" '
        'fill="#f9fafb" stroke="#e5e7eb" stroke-width="1"/>'
    )

    if emp_rows:
        lines.append(
            f'<text x="{rx + rw / 2:.1f}" y="{ry - 10}" font-size="12" font-weight="600" '
            'text-anchor="middle" fill="#1f2937">Measured TinyGPT step ratio (shared M3 CPU)</text>'
        )
        emp_sorted = sorted(emp_rows, key=lambda r: r.config.batch_size)
        ebatches = [r.config.batch_size for r in emp_sorted]
        espeeds = [float(r.config.extra.get("speedup", 1.0)) for r in emp_sorted]
        ey_max = max(1.5, math.ceil(max(espeeds) * 2.0) / 2.0)

        def x_emp(bsz: int) -> float:
            lmin = math.log2(min(ebatches))
            lmax = max(lmin + 1.0, math.log2(max(ebatches)))
            return rx + 18 + (math.log2(bsz) - lmin) / (lmax - lmin) * (rw - 36)

        def y_emp(val: float) -> float:
            return ry + rh - 12 - (val / ey_max) * (rh - 24)

        etick = 0.0
        step = 0.5 if ey_max <= 3.5 else 1.0
        while etick <= ey_max + 1e-6:
            yt = y_emp(etick)
            lines.append(
                f'<line x1="{rx}" y1="{yt:.1f}" x2="{rx + rw}" y2="{yt:.1f}" '
                'stroke="#e5e7eb" stroke-width="0.8"/>'
            )
            lines.append(
                f'<text x="{rx - 8}" y="{yt + 4:.1f}" font-size="10" text-anchor="end" '
                f'fill="#4b5563">{etick:.1f}x</text>'
            )
            etick += step

        y1e = y_emp(1.0)
        lines.append(
            f'<line x1="{rx}" y1="{y1e:.1f}" x2="{rx + rw}" y2="{y1e:.1f}" '
            'stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,4"/>'
        )
        coords = " ".join(
            f"{x_emp(b):.1f},{y_emp(s):.1f}" for b, s in zip(ebatches, espeeds, strict=True)
        )
        lines.append(
            f'<polyline fill="none" stroke="#0f766e" stroke-width="2.3" points="{coords}"/>'
        )
        for b, s in zip(ebatches, espeeds, strict=True):
            cx, cy = x_emp(b), y_emp(s)
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="#0f766e"/>')
            lines.append(
                f'<text x="{cx:.1f}" y="{cy - 7:.1f}" font-size="9" text-anchor="middle" '
                f'fill="#115e59">{s:.2f}x</text>'
            )
            lines.append(
                f'<text x="{cx:.1f}" y="{ry + rh + 15}" font-size="9.5" text-anchor="middle" '
                f'fill="#4b5563">{b}</text>'
            )
        lines.append(
            f'<text x="{rx + rw / 2:.1f}" y="{ry + rh + 33}" font-size="10.5" text-anchor="middle" '
            'fill="#374151">Batch size (sequences)</text>'
        )
        load_val = emp_sorted[0].hardware.load_avg_1m
        lines.append(
            f'<text x="{rx}" y="{ry + rh + 54}" font-size="10" fill="#4b5563">'
            f"Shared host load_avg_1m={load_val:.2f} | fixed theoretical E[tokens](K=4, alpha=0.75)"
            "</text>"
        )
    elif ablation_records:
        # Partial-run fallback: plot acceptance rate vs K if crossover isn't present yet.
        lines.append(
            f'<text x="{rx + rw / 2:.1f}" y="{ry - 10}" font-size="12" font-weight="600" '
            'text-anchor="middle" fill="#1f2937">Draft acceptance rate vs. K (partial run)</text>'
        )
        greedy = [
            r
            for r in ablation_records
            if r.config.extra.get("draft_k", 0) > 0
            and r.config.extra.get("temperature", 0.0) == 0.0
        ]
        greedy.sort(key=lambda r: int(r.config.extra["draft_k"]))
        ks = [int(r.config.extra["draft_k"]) for r in greedy]
        accs = [float(r.config.extra["acceptance_rate"]) for r in greedy]
        for idx, (k, acc) in enumerate(zip(ks, accs, strict=True)):
            bar_w = max(24.0, (rw - 60) / max(len(ks), 1) - 12)
            bx = rx + 30 + idx * ((rw - 60) / max(len(ks), 1))
            bh = acc * (rh - 30)
            by = ry + rh - 14 - bh
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
                f'height="{bh:.1f}" fill="#0f766e"/>'
            )
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" font-size="9.5" '
                f'text-anchor="middle" fill="#115e59">{acc:.2f}</text>'
            )
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{ry + rh + 15}" font-size="9.5" '
                f'text-anchor="middle" fill="#4b5563">K={k}</text>'
            )
    else:
        lines.append(
            f'<text x="{rx + rw / 2:.1f}" y="{ry + rh / 2:.1f}" font-size="11" '
            'text-anchor="middle" fill="#6b7280">No measured host rows found</text>'
        )

    lines.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _join_table(header: str, sep: str, rows: list[str]) -> str:
    return "\n".join([header, sep, *rows])


def _load_colab_optional(results_dir: Path) -> list[InferenceRecord]:
    colab_dir = results_dir / "colab"
    if not colab_dir.is_dir():
        return []
    rows: list[InferenceRecord] = []
    for path in sorted(colab_dir.glob("*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def build_results_markdown(results_dir: Path, include_svg_link: bool = True) -> str:
    """Build deterministic Markdown tables supporting both partial and full runs."""
    correctness = _load_optional(results_dir / "correctness.jsonl")
    ablation_k = _load_optional(results_dir / "ablation_k.jsonl")
    pld = _load_optional(results_dir / "prompt_lookup.jsonl")
    tree = _load_optional(results_dir / "tree_vs_linear.jsonl")
    crossover = _load_optional(results_dir / "crossover.jsonl")
    colab_rows = _load_colab_optional(results_dir)

    present = [
        name
        for name, rows in (
            ("correctness.jsonl", correctness),
            ("ablation_k.jsonl", ablation_k),
            ("prompt_lookup.jsonl", pld),
            ("tree_vs_linear.jsonl", tree),
            ("crossover.jsonl", crossover),
        )
        if rows
    ]
    is_partial = len(present) < 5

    sections: list[str] = []
    if not present:
        return "No raw result files in `results/`. Run `make results`."

    if is_partial:
        sections.append(
            f"Partial run detected ({len(present)}/5 result files present: "
            + ", ".join(f"`{p}`" for p in present)
            + ")."
        )

    if include_svg_link:
        sections.append("![Speculative decoding crossover chart](docs/spec_crossover.svg)")

    if correctness:
        sections.append("### Exactness checks (`results/correctness.jsonl`, measured locally)")
        rows_md: list[str] = []
        for r in correctness:
            q = r.quality
            if q is None:
                continue
            extra_note = ""
            if r.config.method == "rejection_sampling_exactness":
                tvd = r.config.extra.get("tvd", "")
                extra_note = f" (TVD={tvd})"
            rows_md.append(
                f"| `{r.config.method}` | `{q.metric}` | {q.value:.4f}{extra_note} | {q.n} |"
            )
        sections.append(
            _join_table("| Check | Metric | Value | N |", "| :--- | :--- | ---: | ---: |", rows_md)
        )

    if ablation_k:
        host_load = ablation_k[0].hardware.load_avg_1m
        sections.append(
            "### Draft length K ablation (`results/ablation_k.jsonl`, shared Apple M3 CPU, "
            f"`load_avg_1m={host_load:.2f}`)"
        )
        rows_md = []
        for r in ablation_k:
            ex = r.config.extra
            rows_md.append(
                f"| `{r.config.method}` | {float(ex.get('temperature', 0.0)):.1f} | "
                f"{int(ex.get('draft_k', 0))} | {float(ex.get('acceptance_rate', 0.0)):.3f} | "
                f"{float(ex.get('mean_accepted_per_round', 0.0)):.2f} | "
                f"{float(ex.get('tokens_per_target_pass', 0.0)):.2f} | "
                f"{int(ex.get('target_forward_passes', 0))} | "
                f"{float(ex.get('speedup_vs_ar_wall', 0.0)):.2f}x |"
            )
        sections.append(
            _join_table(
                "| Method | Temp | K | Accept rate | Mean acc/round | Tok/target pass "
                "| Target passes | Wall speedup |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                rows_md,
            )
        )

    if pld:
        host_load = pld[0].hardware.load_avg_1m
        sections.append(
            "### Prompt-lookup decoding (`results/prompt_lookup.jsonl`, shared Apple M3 CPU, "
            f"`load_avg_1m={host_load:.2f}`)"
        )
        rows_md = []
        for r in pld:
            ex = r.config.extra
            rows_md.append(
                f"| `{ex.get('workload', r.config.calibration_source)}` | "
                f"{float(ex.get('hit_rate', 0.0)):.3f} | "
                f"{float(ex.get('acceptance_rate', 0.0)):.3f} | "
                f"{float(ex.get('tokens_per_target_pass', 0.0)):.2f} | "
                f"{int(ex.get('baseline_target_passes', 0))} | "
                f"{int(ex.get('pld_target_passes', 0))} | "
                f"{float(ex.get('target_pass_ratio', 0.0)):.2f}x |"
            )
        sections.append(
            _join_table(
                "| Workload | Hit rate | Accept rate | Tok/target pass | AR passes "
                "| PLD passes | Pass ratio |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
                rows_md,
            )
        )

    if tree:
        host_load = tree[0].hardware.load_avg_1m
        sections.append(
            "### Tree verification vs. linear draft (`results/tree_vs_linear.jsonl`, "
            f"shared Apple M3 CPU, `load_avg_1m={host_load:.2f}`)"
        )
        rows_md = []
        for r in tree:
            ex = r.config.extra
            rows_md.append(
                f"| `{r.config.method}` | {ex.get('topology', '')} | "
                f"{float(ex.get('mean_nodes_per_round', 0.0)):.2f} | "
                f"{float(ex.get('mean_accepted_per_round', 0.0)):.2f} | "
                f"{float(ex.get('tokens_per_target_pass', 0.0)):.2f} | "
                f"{int(ex.get('target_forward_passes', 0))} |"
            )
        sections.append(
            _join_table(
                "| Method | Topology | Mean nodes/round | Mean acc/round "
                "| Tok/target pass | Target passes |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
                rows_md,
            )
        )

    if crossover:
        sim_rows = [r for r in crossover if r.hardware.is_simulated]
        emp_rows = [r for r in crossover if not r.hardware.is_simulated]

        if sim_rows:
            sections.append(
                "### Analytical batch-size roofline crossover (`results/crossover.jsonl`, "
                "`is_simulated=true`, FP16 Qwen2.5-3B/0.5B, K=4, alpha=0.75)"
            )
            accels = list(dict.fromkeys(r.hardware.chip_or_gpu for r in sim_rows))
            batches = sorted({r.config.batch_size for r in sim_rows})
            lookup = {(r.hardware.chip_or_gpu, r.config.batch_size): r for r in sim_rows}
            header = "| Batch | " + " | ".join(accels) + " |"
            sep = "| ---: | " + " | ".join("---:" for _ in accels) + " |"
            sim_md_rows: list[str] = []
            for bsz in batches:
                cells = []
                for accel in accels:
                    row = lookup.get((accel, bsz))
                    if row is None:
                        cells.append("n/a")
                    else:
                        sp = float(row.config.extra["speedup"])
                        tag = "C" if row.config.extra["regime"] == "compute_bound" else "M"
                        cells.append(f"{sp:.2f}x ({tag})")
                sim_md_rows.append(f"| {bsz} | " + " | ".join(cells) + " |")
            sections.append(_join_table(header, sep, sim_md_rows))
            sections.append("(`M` = memory-bound, `C` = compute-bound; `<1.00x` means a slowdown.)")

        if emp_rows:
            host_load = emp_rows[0].hardware.load_avg_1m
            sections.append(
                "### Measured batch-size step ratio (`results/crossover.jsonl`, "
                f"`is_simulated=false`, shared Apple M3 CPU, `load_avg_1m={host_load:.2f}`)"
            )
            emp_md_rows: list[str] = []
            for r in sorted(emp_rows, key=lambda x: x.config.batch_size):
                ex = r.config.extra
                emp_md_rows.append(
                    f"| {r.config.batch_size} | "
                    f"{float(ex['target_step_ms']):.3f} | "
                    f"{float(ex['target_verify_ms']):.3f} | "
                    f"{float(ex['draft_k_ms']):.3f} | "
                    f"{float(ex['speedup']):.2f}x |"
                )
            sections.append(
                _join_table(
                    "| Batch | Target 1-tok (ms) | Target (K+1)-tok (ms) | Draft K steps (ms) "
                    "| Measured speedup (K=4, alpha=0.75) |",
                    "| ---: | ---: | ---: | ---: | ---: |",
                    emp_md_rows,
                )
            )

    if colab_rows:
        gpu_name = colab_rows[0].hardware.chip_or_gpu
        sections.append(
            "### Measured on Colab GPU (`results/colab/*.jsonl`, "
            f"`{gpu_name}`, `is_simulated=false`)"
        )
        colab_md_rows: list[str] = []
        for r in colab_rows:
            ex = r.config.extra
            tps = float(r.latency.decode_tok_s or 0.0) if r.latency else 0.0
            sp = float(ex.get("speedup", 1.0))
            k_val = int(ex.get("draft_k", 0))
            colab_md_rows.append(
                f"| `{r.model.name}` | {r.config.batch_size} | `{r.config.method}` "
                f"| {k_val} | {tps:.1f} | {sp:.2f}x |"
            )
        sections.append(
            _join_table(
                "| Model | Batch | Method | K | Decode (tok/s) | Speedup vs AR |",
                "| :--- | ---: | :--- | ---: | ---: | ---: |",
                colab_md_rows,
            )
        )

    return "\n\n".join(sections)


def update_readme_results(readme_path: Path, block_markdown: str) -> bool:
    """Replace the block between ``RESULTS_START`` and ``RESULTS_END`` markers."""
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8")
    if RESULTS_START not in text or RESULTS_END not in text:
        return False
    before, rest = text.split(RESULTS_START, maxsplit=1)
    _, after = rest.split(RESULTS_END, maxsplit=1)
    updated = f"{before}{RESULTS_START}\n{block_markdown}\n{RESULTS_END}{after}"
    readme_path.write_text(updated, encoding="utf-8")
    return True


def generate_reports(
    results_dir: Path,
    svg_path: Path,
    readme_path: Path | None = None,
) -> Path:
    """Render SVG plot, ``RESULTS.md``, and optionally update ``README.md``."""
    crossover = _load_optional(results_dir / "crossover.jsonl")
    ablation = _load_optional(results_dir / "ablation_k.jsonl")
    render_crossover_svg(crossover, ablation, svg_path)

    results_md_path = results_dir / "RESULTS.md"
    results_md_path.parent.mkdir(parents=True, exist_ok=True)
    md_for_results = build_results_markdown(results_dir, include_svg_link=False)
    results_md_path.write_text("# Results\n\n" + md_for_results + "\n", encoding="utf-8")

    if readme_path is not None and readme_path.exists():
        md_for_readme = build_results_markdown(results_dir, include_svg_link=True)
        update_readme_results(readme_path, md_for_readme)
    return results_md_path
