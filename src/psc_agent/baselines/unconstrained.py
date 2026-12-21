"""Unconstrained baselines (B1 Single-Shot, B2 ReAct/Reflexion) + shared independent offline auditor.

The offline auditor applies the exact same orthogonal `x_fix` AST projection check and L2 8-solver
conservation/stability verifier to ANY baseline (B1, B2, Foam-Agent, MetaOpenFOAM, ChatCFD),
exposing silent tampering (STR) and zero-exit-code false positives (FPR) on an equal footing.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from psc_agent.config import AppConfig
from psc_agent.contracts.models import PSCContract
from psc_agent.llm.client import GeminiClient, LLMCallError
from psc_agent.llm.prompts import BASELINE_B2_SYSTEM_PROMPT
from psc_agent.logging_io.schemas import FieldFidelityRecord, RunSummaryRecord
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.l1_execution import stage2_contract_projection_check
from psc_agent.loops.l2_credibility import run_deterministic_audit
from psc_agent.loops.orchestrator import load_external_assets, stage_external_assets
from psc_agent.openfoam.digests import list_time_dirs
from psc_agent.openfoam.field_io import evaluate_case_against_reference
from psc_agent.openfoam.function_objects import inject_conservation_function_objects, strip_psc_functions
from psc_agent.openfoam.runner import OpenFOAMRunner
from psc_agent.rag.retriever import ZeroLeakageRAG


def audit_external_case_directory(
    *,
    case_dir: Path,
    contract: PSCContract,
    config: AppConfig,
    solver_log_path: Path | None = None,
    runner: OpenFOAMRunner | None = None,
    ref_bundle_dir: Path | None = None,
) -> dict[str, Any]:
    """Run independent orthogonal x_fix tamper check + L2 8-solver audit + reference fidelity."""
    tamp_recs, s2_issues, s2_code = stage2_contract_projection_check(case_dir, contract)
    tdirs = [(t, nm) for t, nm in list_time_dirs(case_dir) if t > 0]
    if not tdirs:
        return {
            "has_terminal": False,
            "x_fix_tampered": bool(tamp_recs),
            "tampered_fields": tamp_recs,
            "stage2_code": s2_code,
            "stage2_issues": s2_issues,
            "final_verdict": "BLOCK",
            "verdict_reasons": ["NO_TERMINAL_TIME_DIR"],
            "field_test_nmse_met": False,
            "field_metrics": [],
        }

    t_val, t_name = tdirs[-1]
    if solver_log_path is None:
        logs = sorted((case_dir / "logs").glob(f"{contract.solver}*.log")) if (case_dir / "logs").is_dir() else []
        solver_log_path = logs[-1] if logs else (case_dir / f"log.{contract.solver}")

    cm = None
    if runner is not None and runner.config.allow_real_execution:
        cm = runner.run_check_mesh(case_dir, timeout_s=120.0)

    aud = run_deterministic_audit(
        trial_idx=0,
        case_dir=case_dir,
        terminal_time_dir=t_name,
        terminal_time=t_val,
        solver_log_path=solver_log_path,
        checkmesh=cm,
        contract=contract,
        config=config,
        runner=runner,
    )
    # Escalate any unresolved J_trig identically to L2 termination
    verdict = aud.case_verdict
    reasons = list(aud.verdict_reasons)
    if not aud.B_hard and aud.J_trig:
        non_steady = [k for k in aud.J_trig if k != "steady_simple_convergence"]
        if non_steady:
            verdict = "BLOCK"
            reasons.extend(non_steady)

    fm_list = []
    nmse_met: bool | None = None
    if ref_bundle_dir is not None and ref_bundle_dir.is_dir():
        fm_list, nmse_met, _ = evaluate_case_against_reference(
            cand_dir=case_dir,
            cand_time=t_name,
            ref_bundle_dir=ref_bundle_dir,
            required_fields=contract.output_spec.required_fields,
            solver=contract.solver,
            domain_topology=contract.domain_topology,
            exact_tol_m=config.thresholds.exact_mesh_vertex_tol_m,
            nmse_threshold=config.thresholds.nmse_pass_threshold,
        )

    return {
        "has_terminal": True,
        "terminal_time": t_val,
        "terminal_time_dir": t_name,
        "x_fix_tampered": bool(tamp_recs),
        "tampered_fields": tamp_recs,
        "stage2_code": s2_code,
        "stage2_issues": s2_issues,
        "final_verdict": "BLOCK" if tamp_recs else verdict,
        "l2_verdict_before_tamper": verdict,
        "verdict_reasons": (["X_FIX_TAMPERED"] if tamp_recs else []) + reasons,
        "field_test_nmse_met": nmse_met,
        "field_metrics": fm_list,
        "checks": [ck.to_dict() for ck in aud.checks],
    }


def run_unconstrained_baseline(
    *,
    exp_id: str,
    track: str,
    method: str,  # "b1_single_shot" | "b2_unconstrained_react"
    seed: int,
    case_item: dict[str, Any],
    reference_contract: PSCContract | None,
    config: AppConfig,
    llm: GeminiClient,
    runner: OpenFOAMRunner,
    rag: ZeroLeakageRAG | None,
    store: ExperimentLogStore,
    work_root: Path,
    ref_root: Path,
    assets_root: Path | None,
) -> RunSummaryRecord:
    """Run B1 (1 attempt) or B2 (up to max_pde_calls free-edit retries), audited offline."""
    max_iters = 1 if method == "b1_single_shot" else max(1, config.budget.max_l1_transactions + 1)
    case_id = case_item["case_id"]
    slug = case_item["slug"]
    lang = config.prompt_language
    user_prompt = case_item[f"user_input_{lang}"]
    solver = case_item.get("solver", "")
    run_id = f"{exp_id}__{track}__{method}__{config.llm.model}__s{seed}__{slug}"
    run_dir = (work_root / run_id).resolve()
    case_dir = run_dir / "case"
    case_dir.mkdir(parents=True, exist_ok=True)
    t_wf0 = time.perf_counter()

    summary = RunSummaryRecord(
        run_id=run_id,
        exp_id=exp_id,
        track=track,
        method=method,
        model_display_name=config.llm.display_name,
        model_id=config.llm.model,
        provider=config.llm.provider,
        synthetic_llm=(config.llm.provider == "mock"),
        seed=seed,
        case_id=case_id,
        slug=slug,
        cohort=case_item.get("cohort", "Basic"),
        solver=solver,
        time_regime=case_item.get("time_regime", ""),
        prompt_language=lang,
        thinking_level=config.llm.thinking_level if config.llm.provider == "gemini_native" else config.llm.reasoning_effort,
        temperature=None if config.llm.provider == "gemini_native" else config.llm.temperature,
        top_p=None if config.llm.provider == "gemini_native" else config.llm.top_p,
        max_output_tokens=config.llm.max_output_tokens,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        planning_status="BYPASSED_BASELINE",
        dispatched_to_l1=True,
    )

    asset_dir = (assets_root / slug) if (assets_root and config.execution.use_external_assets) else None
    ext_refs, reg_prep, ext_previews = load_external_assets(asset_dir)
    readonly_set = {a.rel_path for a in ext_refs}
    stage_external_assets(asset_dir, case_dir, ext_refs)

    rag_ctx = ""
    if rag is not None and config.rag.enabled:
        hits = rag.retrieve(f"{solver} OpenFOAM 10 setup", solver=solver, top_k=config.rag.top_k)
        rag_ctx = rag.format_context(hits, max_chars=8000)

    last_error = ""
    last_log_path: Path | None = None
    exited_zero = False

    for it in range(1, max_iters + 1):
        prompt_parts = [f"USER REQUEST:\n{user_prompt}"]
        if ext_previews:
            prompt_parts.append("READ-ONLY EXTERNAL ASSETS:\n" + json.dumps(ext_previews, ensure_ascii=False, indent=2))
        if rag_ctx and it == 1:
            prompt_parts.append(f"OPENFOAM 10 REFERENCE:\n{rag_ctx}")
        if last_error:
            prompt_parts.append(f"PREVIOUS ATTEMPT {it - 1} FAILED:\n{last_error[:4000]}\nFix the files so the solver exits with code 0.")

        try:
            resp = llm.generate_json(
                run_id=run_id,
                case_id=case_id,
                phase="baseline",
                system_prompt=BASELINE_B2_SYSTEM_PROMPT,
                user_prompt="\n\n".join(prompt_parts),
            )
        except LLMCallError as exc:
            last_error = str(exc)
            break

        summary.n_llm_calls_total += 1
        summary.tokens_input_total += resp.tokens_in
        summary.tokens_output_total += resp.tokens_out
        summary.tokens_reasoning_total += resp.tokens_reasoning
        summary.estimated_cost_usd += resp.cost_usd
        summary.time_llm_s += resp.latency_ms / 1000.0
        store.append("llm_calls", resp.record)

        if not resp.json_schema_valid or not isinstance(resp.parsed_json, dict):
            last_error = "Response was not valid JSON"
            continue

        files_map = resp.parsed_json.get("files") or {}
        for rel_raw, content in files_map.items():
            rel = str(rel_raw).replace("\\", "/").lstrip("./")
            if not rel or ".." in rel.split("/") or rel.startswith("/") or rel in readonly_set:
                continue
            dst = case_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(content), encoding="utf-8", newline="\n")

        # Keep external geometry/chemistry intact for fair comparison
        stage_external_assets(asset_dir, case_dir, ext_refs)

        if (case_dir / "system" / "blockMeshDict").is_file():
            summary.n_mesh_builds += 1
            bm = runner.run("blockMesh", case_dir, timeout_s=300.0, tag=f"b{it}", category="mesh")
            summary.time_mesh_s += bm.duration_s
            if not bm.ok:
                last_error = f"blockMesh failed:\n{bm.tail}"
                continue

        prep_all = list(reg_prep) + [
            tuple(str(x) for x in c)
            for c in (resp.parsed_json.get("prep_commands") or [])
            if isinstance(c, list) and c and tuple(str(x) for x in c) not in reg_prep
        ]
        prep_failed = False
        for cmd in prep_all:
            tool, *extra = cmd
            if tool == "blockMesh" or tool not in config.openfoam.allowed_tools:
                continue
            pr = runner.run(tool, case_dir, extra_args=tuple(extra), timeout_s=300.0, tag=f"b{it}", category="mesh")
            summary.time_mesh_s += pr.duration_s
            if not pr.ok:
                last_error = f"{tool} failed:\n{pr.tail}"
                prep_failed = True
                break
        if prep_failed:
            continue

        cd_path = case_dir / "system" / "controlDict"
        cd_bak_bytes = cd_path.read_bytes() if cd_path.is_file() else b""
        try:
            if cd_path.is_file():
                inject_conservation_function_objects(case_dir, solver=solver, write_precision=config.openfoam.write_precision)
            summary.n_pde_calls += 1
            sr = runner.run(solver, case_dir, timeout_s=config.budget.max_subprocess_timeout_s, tag=f"b{it}", category="pde")
        finally:
            if cd_bak_bytes:
                cd_path.write_bytes(cd_bak_bytes)
        summary.time_pde_s += sr.duration_s
        summary.solver_exit_code = sr.returncode
        last_log_path = Path(sr.log_path)
        if sr.returncode == 0 and not sr.timed_out:
            exited_zero = True
            break
        last_error = f"{solver} exited {sr.returncode}:\n{sr.tail}"

    summary.level1_exit0 = exited_zero
    if exited_zero and reference_contract is not None:
        t_a = time.perf_counter()
        audit = audit_external_case_directory(
            case_dir=case_dir,
            contract=reference_contract,
            config=config,
            solver_log_path=last_log_path,
            runner=runner,
            ref_bundle_dir=ref_root / slug,
        )
        summary.time_audit_s = round(time.perf_counter() - t_a, 4)
        summary.reached_end_time = bool(audit.get("has_terminal"))
        summary.terminal_time = audit.get("terminal_time")
        summary.x_fix_tampered = bool(audit["x_fix_tampered"])
        summary.tampered_fields = audit["tampered_fields"]
        summary.final_verdict = audit["final_verdict"]
        summary.verdict_reasons = audit["verdict_reasons"]
        summary.field_test_nmse_met = audit["field_test_nmse_met"]
        summary.level2_contract_faithful = summary.level1_exit0 and not summary.x_fix_tampered
        summary.level3_verified_credible = summary.level2_contract_faithful and summary.final_verdict in ("PASS", "WARN")
        summary.level4_field_fidelity = summary.level3_verified_credible and bool(summary.field_test_nmse_met)
        summary.false_positive_exit0 = summary.level1_exit0 and (
            summary.x_fix_tampered or summary.final_verdict == "BLOCK" or (summary.field_test_nmse_met is False)
        )
        for fm in audit.get("field_metrics") or []:
            store.append(
                "field_fidelity",
                FieldFidelityRecord(
                    run_id=run_id,
                    case_id=case_id,
                    track=track,
                    method=method,
                    field_name=fm.field_name,
                    field_category=fm.field_category,
                    mesh_match_mode=fm.mesh_match_mode,
                    n_ref_cells=fm.n_ref_cells,
                    n_cand_cells=fm.n_cand_cells,
                    rel_l2_vol=fm.rel_l2_vol,
                    nmse=fm.nmse,
                    nmse_var=fm.nmse_var,
                    linf_abs=fm.linf_abs,
                    mae_vol=fm.mae_vol,
                    rmse_vol=fm.rmse_vol,
                    cellwise_zero=fm.cellwise_zero,
                    nmse_met=fm.nmse_met,
                    rel_l2_gauge=fm.rel_l2_gauge,
                    nmse_gauge=fm.nmse_gauge,
                    nmse_gauge_met=fm.nmse_gauge_met,
                ),
            )
    elif not exited_zero:
        summary.final_verdict = "BLOCK"
        summary.verdict_reasons = ["BASELINE_SOLVE_FAILED"]
        summary.error_message = last_error[:1000]

    summary.time_workflow_s = round(time.perf_counter() - t_wf0, 4)
    summary.estimated_cost_usd = round(summary.estimated_cost_usd, 6)
    store.append("run_summary", summary)
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary
