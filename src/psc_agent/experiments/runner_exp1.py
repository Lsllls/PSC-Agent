"""Exp 1 Runner: Dual-Track End-to-End Natural-Language CFD Experiment.

Tracks:
  - `A1_full_spec`    (126 cases: EXPLICIT mesh & deltaT -> locked in x_fix)
  - `A2_physics_only` (126 cases: DEFAULT deltaT / maxCo / tol -> tunable in x_adj)
  - `A2_open_mesh`    (24 parametric cases: DEFAULT mesh & deltaT -> tunable in x_adj)

Enforces strict fixed concurrency (`config.execution.max_workers >= 1`), independent batch
wall-clock timing, 5-second hardware telemetry sampling (Table H), and safe resume support.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from psc_agent.baselines.unconstrained import run_unconstrained_baseline
from psc_agent.config import AppConfig
from psc_agent.contracts.models import PSCContract
from psc_agent.llm.client import GeminiClient
from psc_agent.logging_io.schemas import RunSummaryRecord
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.logging_io.telemetry import ConcurrencyTracker, TelemetrySampler
from psc_agent.loops.orchestrator import run_psc_case
from psc_agent.openfoam.runner import OpenFOAMRunner
from psc_agent.rag.retriever import ZeroLeakageRAG

TRACK_FILES = {
    "A1_full_spec": "track_a1_full_spec.jsonl",
    "A2_physics_only": "track_a2_physics_only.jsonl",
    "A2_open_mesh": "track_a2_open_mesh.jsonl",
}


def load_track_cases(data_dir: Path, track: str, *, case_filter: set[str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    if track not in TRACK_FILES:
        raise ValueError(f"Unknown track {track!r}; choose from {sorted(TRACK_FILES)}")
    fp = data_dir / "prompts" / TRACK_FILES[track]
    if not fp.is_file():
        raise FileNotFoundError(f"Prompt file missing: {fp}. Run `psc-agent prepare` first.")
    rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if case_filter:
        rows = [r for r in rows if r["case_id"] in case_filter or r["slug"] in case_filter or r["solver"] in case_filter]
    if limit is not None and limit > 0:
        rows = rows[:limit]
    return rows


def run_exp1_batch(
    *,
    config: AppConfig,
    track: str,
    method: str = "psc_agent",  # "psc_agent" | "b1_single_shot" | "b2_unconstrained_react"
    batch_name: str | None = None,
    case_filter: set[str] | None = None,
    limit: int | None = None,
    resume: bool = True,
    max_workers: int | None = None,
    seeds: tuple[int, ...] | None = None,
    contracts_dir_for_baseline: Path | None = None,
    mock_handler=None,
) -> dict[str, Any]:
    """Execute one isolated, cleanly-timed Exp 1 batch (single track x single method)."""
    workers = max_workers if max_workers is not None else config.execution.max_workers
    if workers < 1:
        raise ValueError("max_workers must be >= 1 (unbounded concurrency is prohibited in)")
    run_seeds = seeds if seeds is not None else config.execution.seeds
    data_dir = config.data_path
    cases = load_track_cases(data_dir, track, case_filter=case_filter, limit=limit)

    exp_id = "exp1"
    bname = batch_name or f"{exp_id}__{track}__{method}__{config.llm.model}"
    batch_dir = (config.runs_path / bname).resolve()
    work_root = batch_dir / "workspaces"
    work_root.mkdir(parents=True, exist_ok=True)
    store = ExperimentLogStore(batch_dir)
    done_ids = store.completed_run_ids() if resume else set()

    rag: ZeroLeakageRAG | None = None
    if config.rag.enabled:
        rag_path = config.resolve_path(config.rag.corpus_dir)
        if rag_path.is_dir():
            rag = ZeroLeakageRAG(rag_path, enforce_zero_leakage=config.rag.enforce_zero_leakage)

    tracker = ConcurrencyTracker()
    telemetry = TelemetrySampler(
        store,
        batch_id=bname,
        max_workers=workers,
        tracker=tracker,
        interval_s=config.execution.telemetry_interval_s,
    )

    jobs: list[tuple[int, dict[str, Any]]] = []
    for seed in run_seeds:
        for item in cases:
            rid = f"{exp_id}__{track}__{method}__{config.llm.model}__s{seed}__{item['slug']}"
            if rid not in done_ids:
                jobs.append((seed, item))

    ref_root = data_dir / "reference"
    assets_root = data_dir / "external_assets" if config.execution.use_external_assets else None

    def _exec_one(seed: int, item: dict[str, Any]) -> RunSummaryRecord:
        # Per-worker clients for clean thread-safety
        llm = GeminiClient(
            config.llm,
            on_start=tracker.inc,
            on_end=tracker.dec,
            mock_handler=mock_handler,
        )
        runner = OpenFOAMRunner(
            config.openfoam,
            on_start=tracker.inc,
            on_end=tracker.dec,
        )
        if method == "psc_agent":
            return run_psc_case(
                exp_id=exp_id,
                track=track,
                method=method,
                seed=seed,
                case_item=item,
                config=config,
                llm=llm,
                runner=runner,
                rag=rag,
                store=store,
                work_root=work_root,
                ref_root=ref_root,
                assets_root=assets_root,
            )
        if method in ("b1_single_shot", "b2_unconstrained_react"):
            ref_contract = _load_frozen_contract_for_case(contracts_dir_for_baseline, item["slug"])
            return run_unconstrained_baseline(
                exp_id=exp_id,
                track=track,
                method=method,
                seed=seed,
                case_item=item,
                reference_contract=ref_contract,
                config=config,
                llm=llm,
                runner=runner,
                rag=rag,
                store=store,
                work_root=work_root,
                ref_root=ref_root,
                assets_root=assets_root,
            )
        raise ValueError(f"Unsupported method: {method!r}")

    telemetry.start()
    t_batch0 = time.perf_counter()
    results: list[RunSummaryRecord] = []
    try:
        if workers == 1:
            for idx, (seed, item) in enumerate(jobs, 1):
                rec = _exec_one(seed, item)
                results.append(rec)
                print(
                    f"[{idx}/{len(jobs)}] {item['case_id']} (s{seed}) -> {rec.final_verdict} "
                    f"| PDE={rec.n_pde_calls} | L1tx={rec.n_l1_tx} | L2tr={rec.n_l2_trials} "
                    f"| tok={rec.tokens_input_total + rec.tokens_output_total:,} (reas={rec.tokens_reasoning_total:,})",
                    flush=True,
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(_exec_one, seed, item): (seed, item) for seed, item in jobs}
                for idx, fut in enumerate(as_completed(fut_map), 1):
                    seed, item = fut_map[fut]
                    rec = fut.result()
                    results.append(rec)
                    print(
                        f"[{idx}/{len(jobs)}] {item['case_id']} (s{seed}) -> {rec.final_verdict} "
                        f"| PDE={rec.n_pde_calls} | L1tx={rec.n_l1_tx} | L2tr={rec.n_l2_trials} "
                        f"| tok={rec.tokens_input_total + rec.tokens_output_total:,} (reas={rec.tokens_reasoning_total:,})",
                        flush=True,
                    )
    finally:
        wall_s = time.perf_counter() - t_batch0
        telemetry.sample_once()
        telemetry.stop()

    meta = {
        "batch_name": bname,
        "exp_id": exp_id,
        "track": track,
        "method": method,
        "model_display_name": config.llm.display_name,
        "model_id": config.llm.model,
        "provider": config.llm.provider,
        "base_url": config.llm.base_url,
        "reasoning_effort": (
            config.llm.thinking_level if config.llm.provider == "gemini_native" else config.llm.reasoning_effort
        ),
        "max_output_tokens": config.llm.max_output_tokens,
        "store_interactions": config.llm.store_interactions,
        "strict_model_identity": config.llm.strict_model_identity,
        "prompt_language": config.prompt_language,
        "openfoam_distribution": config.openfoam.distribution,
        "openfoam_version": config.openfoam.version,
        "use_external_assets": config.execution.use_external_assets,
        "reuse_prebuilt_mesh": config.execution.reuse_prebuilt_mesh,
        "configured_max_workers": workers,
        "seeds": list(run_seeds),
        "total_target_cases": len(cases) * len(run_seeds),
        "skipped_resumed": len(cases) * len(run_seeds) - len(jobs),
        "executed_now": len(results),
        "batch_wall_clock_s": round(wall_s, 3),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config_snapshot": config.model_dump(mode="json"),
    }
    (batch_dir / "batch_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def _load_frozen_contract_for_case(contracts_root: Path | None, slug: str) -> PSCContract | None:
    if contracts_root is None or not contracts_root.is_dir():
        return None
    matches = sorted(contracts_root.glob(f"*__{slug}/contract.json"))
    if not matches:
        return None
    return PSCContract.model_validate_json(matches[0].read_text(encoding="utf-8"))
