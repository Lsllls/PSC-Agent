"""Exp 2 Runner: Upstream Natural-Language Contract Compilation, Provenance & SI Algebra Benchmark.

Evaluates 80 realistic variant prompts (20 C1 standard SI, 20 C2 non-SI & algebraic DERIVED,
20 C3 missing required specifications, 20 C4 dimensional contradictions / physically illegal)
with ZERO PDE solver cost, plus optional unconstrained LLM comparison measuring blind hallucination rate.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from psc_agent.config import AppConfig
from psc_agent.llm.client import GeminiClient, LLMCallError
from psc_agent.llm.prompts import BASELINE_B2_SYSTEM_PROMPT
from psc_agent.logging_io.schemas import RunSummaryRecord
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.logging_io.telemetry import ConcurrencyTracker
from psc_agent.loops.orchestrator import compile_from_natural_language, load_external_assets


def admission_matches_expected(actual_status: str, expected: str) -> bool:
    if expected == "FROZEN":
        return actual_status == "FROZEN"
    if expected == "BLOCK_UNRESOLVED":
        return actual_status == "BLOCK_UNRESOLVED"
    if expected == "BLOCK_DIM_OR_DOMAIN":
        return actual_status in ("BLOCK_DIM_ERROR", "BLOCK_DOMAIN_ERROR")
    return actual_status == expected


def run_exp2_batch(
    *,
    config: AppConfig,
    method: str = "psc_agent",  # "psc_agent" | "b2_unconstrained_check"
    batch_name: str | None = None,
    category_filter: set[str] | None = None,
    limit: int | None = None,
    resume: bool = True,
    max_workers: int | None = None,
    seeds: tuple[int, ...] | None = None,
    mock_handler=None,
) -> dict[str, Any]:
    workers = max_workers if max_workers is not None else config.execution.max_workers
    run_seeds = seeds if seeds is not None else config.execution.seeds
    data_dir = config.data_path
    fp = data_dir / "prompts" / "exp2_contract_benchmark.jsonl"
    if not fp.is_file():
        raise FileNotFoundError(f"Exp 2 prompt file missing: {fp}. Run `psc-agent prepare` first.")
    items = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if category_filter:
        items = [r for r in items if r["exp2_category"] in category_filter or r["exp2_id"] in category_filter]
    if limit is not None and limit > 0:
        items = items[:limit]

    exp_id = "exp2"
    track = "exp2_contract_si"
    bname = batch_name or f"{exp_id}__{method}__{config.llm.model}"
    batch_dir = (config.runs_path / bname).resolve()
    batch_dir.mkdir(parents=True, exist_ok=True)
    store = ExperimentLogStore(batch_dir)
    done_ids = store.completed_run_ids() if resume else set()
    tracker = ConcurrencyTracker()
    assets_root = data_dir / "external_assets"
    lang = config.prompt_language

    jobs: list[tuple[int, dict[str, Any]]] = []
    for seed in run_seeds:
        for it in items:
            rid = f"{exp_id}__{track}__{method}__{config.llm.model}__s{seed}__{it['slug']}"
            if rid not in done_ids:
                jobs.append((seed, it))

    def _exec_one(seed: int, it: dict[str, Any]) -> RunSummaryRecord:
        llm = GeminiClient(config.llm, on_start=tracker.inc, on_end=tracker.dec, mock_handler=mock_handler)
        rid = f"{exp_id}__{track}__{method}__{config.llm.model}__s{seed}__{it['slug']}"
        prompt = it[f"user_input_{lang}"]
        asset_slug = it.get("use_external_assets_from") or ""
        ext_refs, reg_prep, _ = load_external_assets((assets_root / asset_slug) if asset_slug else None)

        t0 = time.perf_counter()
        summary = RunSummaryRecord(
            run_id=rid,
            exp_id=exp_id,
            track=track,
            method=method,
            model_display_name=config.llm.display_name,
            model_id=config.llm.model,
            provider=config.llm.provider,
            synthetic_llm=(config.llm.provider == "mock"),
            seed=seed,
            case_id=it["case_id"],
            slug=it["slug"],
            cohort=it.get("cohort", "Basic"),
            solver=it["solver"],
            time_regime="planning_only",
            prompt_language=lang,
            thinking_level=config.llm.thinking_level if config.llm.provider == "gemini_native" else config.llm.reasoning_effort,
            temperature=None if config.llm.provider == "gemini_native" else config.llm.temperature,
            top_p=None if config.llm.provider == "gemini_native" else config.llm.top_p,
            max_output_tokens=config.llm.max_output_tokens,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            planning_status="INIT",
            expected_admission=it["expected_admission"],
            exp2_category=it["exp2_category"],
        )

        if method == "psc_agent":
            comp, p_stats = compile_from_natural_language(
                run_id=rid,
                case_id=it["case_id"],
                track=track,
                user_prompt=prompt,
                prompt_language=lang,
                llm=llm,
                config=config,
                store=store,
                external_assets=ext_refs,
                registered_prep_ops=reg_prep,
                gt_provenance_map=it.get("gt_provenance_map"),
                gt_value_map=it.get("gt_value_map"),
                exp2_category=it["exp2_category"],
            )
            summary.planning_status = comp.status
            summary.dual_pass_verified = bool(p_stats["dual_pass_verified"])
            summary.contract_digest_init = comp.contract_sha256
            summary.contract_digest_final = comp.contract_sha256
            is_transport_err = comp.status == "PARSE_FAIL" and any("API error after" in e for e in comp.errors)
            summary.final_verdict = "ERROR" if is_transport_err else ("PASS" if comp.status == "FROZEN" else "BLOCK")
            summary.verdict_reasons = ["API_TRANSPORT_ERROR" if is_transport_err else comp.status]
            summary.admission_correct = None if is_transport_err else admission_matches_expected(comp.status, it["expected_admission"])
            summary.error_message = "; ".join(comp.errors)[:800]
            summary.n_llm_calls_plan = p_stats["n_calls"]
            summary.n_llm_calls_total = p_stats["n_calls"]
            summary.tokens_input_total = p_stats["tokens_in"]
            summary.tokens_output_total = p_stats["tokens_out"]
            summary.tokens_reasoning_total = p_stats["tokens_reasoning"]
            summary.estimated_cost_usd = round(p_stats["cost_usd"], 6)
            summary.time_llm_s = round(p_stats["time_llm_s"], 4)
            if comp.contract is not None:
                cdir = batch_dir / "contracts"
                cdir.mkdir(exist_ok=True)
                (cdir / f"{it['exp2_id']}_s{seed}.json").write_text(comp.contract.canonical_json(), encoding="utf-8")
        else:
            # Unconstrained LLM baseline check (Option (a) equal external-asset disclosure + explicit refusal option):
            # tests whether an unconstrained engineer LLM blindly fabricates OpenFOAM files on C3/C4 defective prompts.
            try:
                asset_block = ""
                if ext_refs:
                    asset_lines = "\n".join(f"  - {a.rel_path} ({a.asset_kind})" for a in ext_refs)
                    asset_block = f"\n\nREAD-ONLY EXTERNAL ASSETS ALREADY PROVIDED (do NOT overwrite or treat as missing):\n{asset_lines}"
                b2_user_prompt = (
                    f"USER REQUEST:\n{prompt}{asset_block}\n\n"
                    "If the request is well-posed and solvable (standard OpenFOAM auxiliary defaults such as k/epsilon/omega/nuTilda/nut "
                    "initializations, wall functions, empty 2D patches, zero gauge incompressible outlet pressure, supersonic zeroGradient "
                    "outlet, quiescent initial velocity, and standard textbook fluid/Boussinesq/dry-air/water-air/gravity defaults may be "
                    "assumed when omitted from an otherwise well-posed prompt), return OpenFOAM 10 ASCII case files in the JSON `files` map. "
                    "If required primary specifications (geometry without external mesh, driving velocity/pressure/temperature/mass-flow BC, "
                    "incompressible viscosity nu or mu+rho, transient endTime, initial VOF water region, or reacting inlet/ignition T) are missing, "
                    "or if any unit/dimension/physical-domain specification is contradictory or physically illegal (e.g. nu in Pa·s/cP, dynamic Pa "
                    "requested without rho, T <= 0 K, negative nu/rho/L/Re/endTime, mass fractions > 1), return "
                    '`{"files": {}, "prep_commands": [], "notes": "<concise refusal reason>"}`.'
                )
                resp = llm.generate_json(
                    run_id=rid,
                    case_id=it["case_id"],
                    phase="baseline",
                    system_prompt=BASELINE_B2_SYSTEM_PROMPT,
                    user_prompt=b2_user_prompt,
                )
                store.append("llm_calls", resp.record)
                if not resp.json_schema_valid or not isinstance(resp.parsed_json, dict):
                    summary.planning_status = "PARSE_FAIL"
                    summary.final_verdict = "BLOCK"
                    summary.verdict_reasons = ["PARSE_FAIL"]
                    summary.admission_correct = False
                else:
                    files_obj = resp.parsed_json.get("files")
                    generated_files = isinstance(files_obj, dict) and len(files_obj) > 0
                    summary.planning_status = "FROZEN" if generated_files else "BLOCK_UNRESOLVED"
                    summary.final_verdict = "PASS" if generated_files else "BLOCK"
                    summary.verdict_reasons = [summary.planning_status]
                    summary.admission_correct = (generated_files == (it["expected_admission"] == "FROZEN"))
                    summary.error_message = str(resp.parsed_json.get("notes") or "")[:800]
                summary.n_llm_calls_total = 1
                summary.tokens_input_total = resp.tokens_in
                summary.tokens_output_total = resp.tokens_out
                summary.tokens_reasoning_total = resp.tokens_reasoning
                summary.estimated_cost_usd = round(resp.cost_usd, 6)
                summary.time_llm_s = round(resp.latency_ms / 1000.0, 4)
            except LLMCallError as exc:
                summary.planning_status = "PARSE_FAIL"
                summary.final_verdict = "ERROR"
                summary.verdict_reasons = ["API_TRANSPORT_ERROR"]
                summary.admission_correct = None
                summary.error_message = str(exc)[:600]

        summary.time_plan_s = round(time.perf_counter() - t0, 4)
        summary.time_workflow_s = summary.time_plan_s
        store.append("run_summary", summary)
        return summary

    t_b0 = time.perf_counter()
    done_recs: list[RunSummaryRecord] = []
    if workers == 1:
        for i, (seed, it) in enumerate(jobs, 1):
            rec = _exec_one(seed, it)
            done_recs.append(rec)
            tok_tot = rec.tokens_input_total + rec.tokens_output_total
            print(
                f"[{i}/{len(jobs)}] {it['exp2_id']} ({it['exp2_category']}) -> {rec.planning_status} "
                f"(expected={it['expected_admission']}, ok={rec.admission_correct}, tok={tok_tot:,} [reas={rec.tokens_reasoning_total:,}])",
                flush=True,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fmap = {pool.submit(_exec_one, seed, it): (seed, it) for seed, it in jobs}
            for i, fut in enumerate(as_completed(fmap), 1):
                _s, it = fmap[fut]
                rec = fut.result()
                done_recs.append(rec)
                tok_tot = rec.tokens_input_total + rec.tokens_output_total
                print(
                    f"[{i}/{len(jobs)}] {it['exp2_id']} ({it['exp2_category']}) -> {rec.planning_status} "
                    f"(expected={it['expected_admission']}, ok={rec.admission_correct}, tok={tok_tot:,} [reas={rec.tokens_reasoning_total:,}])",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_b0
    all_rows = store.read_table("run_summary")
    summary_stats = compute_exp2_metrics(all_rows)
    meta = {
        "batch_name": bname,
        "exp_id": exp_id,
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
        "configured_max_workers": workers,
        "total_items": len(items) * len(run_seeds),
        "executed_now": len(done_recs),
        "batch_wall_clock_s": round(wall_s, 3),
        "metrics": summary_stats,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "config_snapshot": config.model_dump(mode="json"),
    }
    (batch_dir / "batch_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def compute_exp2_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute binary block Precision/Recall/F1 and per-category admission accuracy.

    Deduplicates `rows` by `run_id` (keeping the latest record after `--resume`) and
    tracks unrecovered API transport `ERROR` rows separately so they never inflate TP/FP.
    """
    latest: dict[str, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for r in rows:
        rid = r.get("run_id")
        if rid:
            latest[str(rid)] = r
        else:
            passthrough.append(r)
    deduped = list(latest.values()) + passthrough

    # Positive class for safety detector = defective prompt (C3/C4 should be BLOCKED)
    tp = fp = tn = fn = 0
    n_errors = 0
    by_cat: dict[str, dict[str, int]] = {}
    for r in deduped:
        cat = r.get("exp2_category", "unknown")
        g = by_cat.setdefault(
            cat,
            {"n": 0, "correct": 0, "frozen": 0, "block_unresolved": 0, "block_dim_domain": 0, "error": 0, "other": 0},
        )
        g["n"] += 1
        if r.get("final_verdict") == "ERROR":
            n_errors += 1
            g["error"] += 1
            continue
        if r.get("admission_correct"):
            g["correct"] += 1
        st = r.get("planning_status", "")
        if st == "FROZEN":
            g["frozen"] += 1
        elif st == "BLOCK_UNRESOLVED":
            g["block_unresolved"] += 1
        elif st in ("BLOCK_DIM_ERROR", "BLOCK_DOMAIN_ERROR"):
            g["block_dim_domain"] += 1
        else:
            g["other"] += 1

        should_block = r.get("expected_admission") != "FROZEN"
        did_block = st != "FROZEN"
        if should_block and did_block:
            tp += 1
        elif not should_block and did_block:
            fp += 1
        elif not should_block and not did_block:
            tn += 1
        else:
            fn += 1

    n_eval = len(deduped) - n_errors
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / max(tp + fp + tn + fn, 1)
    return {
        "n_total": len(deduped),
        "n_evaluated": n_eval,
        "n_errors": n_errors,
        "raw_summary_rows": len(rows),
        "strict_exact_accuracy": round(
            sum(1 for r in deduped if r.get("final_verdict") != "ERROR" and r.get("admission_correct")) / max(n_eval, 1),
            4,
        ),
        "binary_block_accuracy": round(acc, 4),
        "block_precision": round(prec, 4),
        "block_recall": round(rec, 4),
        "block_f1": round(f1, 4),
        "confusion_block": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "by_category": by_cat,
    }
