"""Command-line entry point for ``llm-spec``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from llm_spec.bench import build_synthetic_workloads, run_all_benchmarks
from llm_spec.prompt_lookup import prompt_lookup_decode
from llm_spec.report import generate_reports
from llm_spec.speculative import (
    speculative_decode,
    target_autoregressive_decode,
    verify_rejection_sampling_distribution,
)
from llm_spec.tiny_gpt import train_paired_models
from llm_spec.tree_spec import tree_speculative_decode


def _cmd_demo(args: argparse.Namespace) -> int:
    torch.set_num_threads(4)
    print("Training tiny paired target/draft GPT models offline...")
    target, draft = train_paired_models(
        seed=args.seed,
        vocab_size=160,
        target_steps=45,
        draft_steps=30,
        max_seq_len=256,
    )
    workloads = build_synthetic_workloads(target.cfg.vocab_size)
    prompt = workloads["code_edit"]
    max_new = 24

    base_toks, base_st = target_autoregressive_decode(target, prompt, max_new, temperature=0.0)
    spec_toks, spec_st = speculative_decode(
        target, draft, prompt, max_new, draft_k=4, temperature=0.0
    )
    pld_toks, pld_st = prompt_lookup_decode(
        target, prompt, max_new, max_ngram=4, min_ngram=2, max_draft_len=6
    )
    tree_toks, tree_st = tree_speculative_decode(target, draft, prompt, max_new, branching=(3, 2))

    assert spec_toks == base_toks, "Speculative greedy output diverged from target"
    assert pld_toks == base_toks, "Prompt-lookup greedy output diverged from target"
    assert tree_toks == base_toks, "Tree-spec greedy output diverged from target"

    print(
        f"Greedy exactness PASS (code_edit, {max_new} tokens): "
        "target == speculative == prompt_lookup == tree_spec"
    )
    print(
        f"  autoregressive: {base_st.target_forward_passes} target passes "
        f"({base_st.tokens_per_target_pass:.2f} tok/pass)"
    )
    print(
        f"  spec_decode K=4: {spec_st.target_forward_passes} target passes, "
        f"accept={spec_st.acceptance_rate:.2f}, {spec_st.tokens_per_target_pass:.2f} tok/pass"
    )
    print(
        f"  prompt_lookup:   {pld_st.target_forward_passes} target passes, "
        f"hit={pld_st.hit_rate:.2f}, accept={pld_st.acceptance_rate:.2f}, "
        f"{pld_st.tokens_per_target_pass:.2f} tok/pass"
    )
    print(
        f"  tree_spec (3,2): {tree_st.target_forward_passes} target passes, "
        f"mean_acc={tree_st.mean_accepted_per_round:.2f}, "
        f"{tree_st.tokens_per_target_pass:.2f} tok/pass"
    )

    p_dist = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
    q_dist = [0.15, 0.30, 0.20, 0.10, 0.15, 0.10]
    dist = verify_rejection_sampling_distribution(p_dist, q_dist, n_samples=40_000, seed=args.seed)
    print(
        "Stochastic rejection sampling (40,000 draws, 6-way oracle): "
        f"TVD={dist['tvd']:.5f}, chi2={dist['chi2']:.2f}, p={dist['p_value']:.4f}, "
        f"accept_obs={dist['observed_accept_rate']:.3f} vs exp={dist['expected_accept_rate']:.3f}"
    )
    return 0


def _cmd_results(args: argparse.Namespace) -> int:
    summary = run_all_benchmarks(
        output_dir=Path(args.output_dir),
        quick=bool(args.quick),
        seed=int(args.seed),
    )
    results_md = generate_reports(
        results_dir=Path(args.output_dir),
        svg_path=Path(args.svg),
        readme_path=Path(args.readme) if args.readme else None,
    )
    print(f"Wrote raw JSONL files to {args.output_dir}/")
    print(f"Wrote chart to {args.svg}")
    print(f"Wrote summary to {results_md}")
    print(f"Correctness summary: {summary}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    results_md = generate_reports(
        results_dir=Path(args.results_dir),
        svg_path=Path(args.svg),
        readme_path=Path(args.readme) if args.readme else None,
    )
    print(f"Regenerated {results_md} and {args.svg}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-spec",
        description="Speculative decoding, prompt-lookup, tree verification, and roofline lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline exactness and lookup demo.")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_demo)

    p_res = sub.add_parser("results", help="Run local ablations and generate reports.")
    p_res.add_argument("--output-dir", default="results")
    p_res.add_argument("--svg", default="docs/spec_crossover.svg")
    p_res.add_argument("--readme", default="README.md")
    p_res.add_argument("--seed", type=int, default=42)
    p_res.add_argument("--quick", action="store_true")
    p_res.set_defaults(func=_cmd_results)

    p_rep = sub.add_parser("report", help="Regenerate SVG, RESULTS.md, and README tables.")
    p_rep.add_argument("--results-dir", default="results")
    p_rep.add_argument("--svg", default="docs/spec_crossover.svg")
    p_rep.add_argument("--readme", default="README.md")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
