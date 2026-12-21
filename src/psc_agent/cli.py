"""Command-line interface for PSC-Agent (`psc-agent` / `python -m psc_agent`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from psc_agent.config import load_config
from psc_agent.experiments.analyzer import export_report_and_figures, paired_track_comparison
from psc_agent.experiments.dataset_builder import build_all_datasets
from psc_agent.experiments.runner_exp1 import run_exp1_batch
from psc_agent.experiments.runner_exp2 import run_exp2_batch
from psc_agent.llm.client import GeminiClient, resolve_api_key
from psc_agent.openfoam.runner import OpenFOAMRunner


def _parse_filter(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    return {x.strip() for x in raw.split(",") if x.strip()}


def _parse_seeds(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="psc-agent", description="PSC-Agent CLI (FoamBench 126, zero template leakage)")
    p.add_argument("--config", default="configs/default.yaml", help="Path to YAML configuration file")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_prep = sub.add_parser("prepare", help="Build Track A1/A2/A2-Mesh, Exp 2 (80 prompts), external assets (option a), and zero-leakage RAG corpus")
    sp_prep.add_argument("--source-repo", required=True, help="Path to v1 FoamBench repo (e.g. /path/to/FoamBench)")
    sp_prep.add_argument("--data-dir", default=None, help="Target data directory (defaults to config.data_dir)")

    sp_env = sub.add_parser("check-env", help="Verify OpenFOAM 10 (WSL2/native), reference bundles, and Gemini API connectivity")
    sp_env.add_argument("--list-models", action="store_true", help="Query configured Gemini API endpoint for available model IDs")

    sp_e1 = sub.add_parser("run-exp1", help="Run Exp 1 (Track A1_full_spec | A2_physics_only | A2_open_mesh)")
    sp_e1.add_argument("--track", required=True, choices=["A1_full_spec", "A2_physics_only", "A2_open_mesh"])
    sp_e1.add_argument("--method", default="psc_agent", choices=["psc_agent", "b1_single_shot", "b2_unconstrained_react"])
    sp_e1.add_argument("--batch-name", default=None)
    sp_e1.add_argument("--cases", default=None, help="Comma-separated case_id, slug, or solver names to filter")
    sp_e1.add_argument("--limit", type=int, default=None)
    sp_e1.add_argument("--workers", type=int, default=None, help="Fixed concurrency >= 1")
    sp_e1.add_argument("--seeds", default=None, help="Comma-separated integer seeds, e.g. 1,2,3")
    sp_e1.add_argument("--lang", choices=["en", "zh"], default=None)
    sp_e1.add_argument("--no-resume", action="store_true")
    sp_e1.add_argument("--contracts-dir", default=None, help="Workspaces dir containing frozen contract.json files for offline baseline auditing")

    sp_e2 = sub.add_parser("run-exp2", help="Run Exp 2 (80 upstream NL contract compilation / provenance / SI prompts)")
    sp_e2.add_argument("--method", default="psc_agent", choices=["psc_agent", "b2_unconstrained_check"])
    sp_e2.add_argument("--batch-name", default=None)
    sp_e2.add_argument("--categories", default=None, help="Comma-separated exp2_category or exp2_id filter")
    sp_e2.add_argument("--limit", type=int, default=None)
    sp_e2.add_argument("--workers", type=int, default=None)
    sp_e2.add_argument("--seeds", default=None)
    sp_e2.add_argument("--lang", choices=["en", "zh"], default=None)
    sp_e2.add_argument("--no-resume", action="store_true")

    sp_sum = sub.add_parser("summarize", help="Generate JSON/CSV summary tables and PNG charts from a batch directory")
    sp_sum.add_argument("batch_dir", help="Path to runs/<batch_name>")
    sp_sum.add_argument("--out", default=None)

    sp_pair = sub.add_parser("compare-tracks", help="Paired McNemar comparison between Track A1 and Track A2 batch dirs")
    sp_pair.add_argument("batch_a1")
    sp_pair.add_argument("batch_a2")
    sp_pair.add_argument("--out", default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict = {}
    if getattr(args, "lang", None):
        overrides["prompt_language"] = args.lang
    cfg_path = Path(args.config)
    config = load_config(cfg_path if cfg_path.is_file() else None, overrides=overrides or None)

    if args.cmd == "prepare":
        target = Path(args.data_dir) if args.data_dir else config.data_path
        res = build_all_datasets(source_repo_dir=Path(args.source_repo), target_data_dir=target)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "check-env":
        of_runner = OpenFOAMRunner(config.openfoam)
        of_info = of_runner.check_environment()
        ref_count = len(list((config.data_path / "reference").glob("*/reference.json"))) if (config.data_path / "reference").is_dir() else 0
        api_key_val, api_key_source = resolve_api_key(config.llm)
        key_set = bool(api_key_val)
        surface_map = {
            "openai_responses": "v1/responses",
            "openai_compatible": "v1/chat/completions",
            "gemini_native": "v1/interactions",
            "mock": "mock",
        }
        report = {
            "llm_display_name": config.llm.display_name,
            "llm_provider": config.llm.provider,
            "llm_api_surface": surface_map.get(config.llm.provider, config.llm.provider),
            "llm_model": config.llm.model,
            "llm_base_url": config.llm.base_url,
            "llm_thinking_level": config.llm.thinking_level if config.llm.provider == "gemini_native" else config.llm.reasoning_effort,
            "llm_max_output_tokens": config.llm.max_output_tokens,
            "llm_store_interactions": config.llm.store_interactions,
            "llm_use_env_proxy": config.llm.use_env_proxy,
            "llm_strict_model_identity": config.llm.strict_model_identity,
            "api_key_env": config.llm.api_key_env,
            "api_key_set": key_set,
            "api_key_source": api_key_source,
            "reference_bundles_found": ref_count,
            "openfoam": of_info,
        }
        if args.list_models:
            try:
                client = GeminiClient(config.llm)
                report["available_models"] = client.list_available_models()
            except Exception as exc:
                report["list_models_error"] = str(exc)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if of_info.get("ok") else 1

    if args.cmd == "run-exp1":
        meta = run_exp1_batch(
            config=config,
            track=args.track,
            method=args.method,
            batch_name=args.batch_name,
            case_filter=_parse_filter(args.cases),
            limit=args.limit,
            resume=not args.no_resume,
            max_workers=args.workers,
            seeds=_parse_seeds(args.seeds),
            contracts_dir_for_baseline=Path(args.contracts_dir) if args.contracts_dir else None,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "run-exp2":
        meta = run_exp2_batch(
            config=config,
            method=args.method,
            batch_name=args.batch_name,
            category_filter=_parse_filter(args.categories),
            limit=args.limit,
            resume=not args.no_resume,
            max_workers=args.workers,
            seeds=_parse_seeds(args.seeds),
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "summarize":
        out = export_report_and_figures(Path(args.batch_dir), Path(args.out) if args.out else None)
        print(f"Summary written to: {out}")
        print(out.read_text(encoding="utf-8")[:2000])
        return 0

    if args.cmd == "compare-tracks":
        res = paired_track_comparison(Path(args.batch_a1), Path(args.batch_a2))
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
