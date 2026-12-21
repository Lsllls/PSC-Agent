"""Deterministic FSM Central Orchestrator coordinating Planner -> Synthesizer -> L1 -> L2 -> Audit."""

from __future__ import annotations

import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from psc_agent.config import AppConfig
from psc_agent.contracts.compiler import CompilationResult, compile_contract_from_draft
from psc_agent.contracts.models import ExternalAssetRef, PSCContract
from psc_agent.llm.client import GeminiClient, LLMCallError
from psc_agent.llm.prompts import (
    DUAL_PASS_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    REVIEW_SYSTEM_PROMPT,
    SYNTHESIZER_SYSTEM_PROMPT,
    build_dual_pass_user_prompt,
    build_planner_user_prompt,
    build_synthesizer_user_prompt,
)
from psc_agent.logging_io.schemas import (
    FieldFidelityRecord,
    PlanningProvenanceRecord,
    RAGRetrievalRecord,
    RunSummaryRecord,
)
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.l1_execution import BudgetState, run_l1_loop, stage2_contract_projection_check
from psc_agent.loops.l2_credibility import run_l2_loop
from psc_agent.openfoam.ast_parser import check_values_equal
from psc_agent.openfoam.digests import contract_file_digest, sha256_file
from psc_agent.openfoam.field_io import evaluate_case_against_reference
from psc_agent.openfoam.runner import OpenFOAMRunner
from psc_agent.rag.retriever import ZeroLeakageRAG


def load_external_assets(
    asset_dir: Path | None,
) -> tuple[tuple[ExternalAssetRef, ...], tuple[tuple[str, ...], ...], dict[str, str]]:
    """Load option-(a) read-only non-text geometry / chemistry assets from `data/external_assets/<slug>`."""
    if asset_dir is None or not asset_dir.is_dir():
        return (), (), {}
    manifest_path = asset_dir / "asset_manifest.json"
    if not manifest_path.is_file():
        return (), (), {}
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    refs: list[ExternalAssetRef] = []
    previews: dict[str, str] = {}
    for entry in meta.get("assets", []):
        rel = entry["rel_path"].replace("\\", "/")
        fp = asset_dir / rel
        if not fp.is_file():
            continue
        digest = sha256_file(fp)
        refs.append(
            ExternalAssetRef(
                rel_path=rel,
                asset_kind=entry["asset_kind"],
                sha256=digest,
                patch_names=tuple(entry.get("patch_names", ())),
                description=str(entry.get("description", "")),
            )
        )
        if entry["asset_kind"] == "geometry_mesh":
            previews[rel] = (
                f"Read-only mesh script. Patches: {entry.get('patch_types', {})}. "
                f"Nominal blocks/cells info: {entry.get('summary', '')}"
            )
        elif entry["asset_kind"] == "chemistry_thermo":
            txt = fp.read_text(encoding="utf-8", errors="replace")
            previews[rel] = txt[:800] + ("\n... [truncated read-only asset]" if len(txt) > 800 else "")
        else:
            previews[rel] = fp.read_text(encoding="utf-8", errors="replace")[:1000]
    prep_ops = tuple(tuple(op) for op in meta.get("registered_prep_ops", ()))
    return tuple(refs), prep_ops, previews


def stage_external_assets(asset_dir: Path | None, case_dir: Path, refs: tuple[ExternalAssetRef, ...]) -> None:
    if asset_dir is None:
        return
    for ref in refs:
        src = asset_dir / ref.rel_path
        dst = case_dir / ref.rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def compile_from_natural_language(
    *,
    run_id: str,
    case_id: str,
    track: str,
    user_prompt: str,
    prompt_language: str,
    llm: GeminiClient,
    config: AppConfig,
    store: ExperimentLogStore,
    external_assets: tuple[ExternalAssetRef, ...] = (),
    registered_prep_ops: tuple[tuple[str, ...], ...] = (),
    gt_provenance_map: dict[str, str] | None = None,
    gt_value_map: dict[str, Any] | None = None,
    exp2_category: str = "",
) -> tuple[CompilationResult, dict[str, Any]]:
    """Run Planning Agent + optional Dual-Pass Verifier + deterministic Span/SI compilation."""
    stats = {
        "n_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "tokens_reasoning": 0,
        "cost_usd": 0.0,
        "time_llm_s": 0.0,
        "dual_pass_verified": False,
    }
    asset_dicts = [
        {"rel_path": a.rel_path, "asset_kind": a.asset_kind, "patch_names": list(a.patch_names), "description": a.description}
        for a in external_assets
    ]
    comp: CompilationResult | None = None
    replan_feedback = ""
    for _plan_attempt in range(2):
        planner_prompt = build_planner_user_prompt(user_prompt, asset_dicts)
        if replan_feedback:
            planner_prompt = (
                f"{planner_prompt}\n\n"
                "PREVIOUS DRAFT AUDIT FEEDBACK (fix ONLY genuine extraction/schema/metadata typos such as "
                "wrong `dim_key`, `time_regime`, sign, or omitted explicit field; if the user prompt itself "
                "truly lacks a required primary physical parameter or contains a physical contradiction, "
                "mark it `UNRESOLVED` or keep the verbatim contradictory unit/value):\n"
                f"{replan_feedback}"
            )
        try:
            resp = llm.generate_json(
                run_id=run_id,
                case_id=case_id,
                phase="planning",
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=planner_prompt,
            )
        except LLMCallError as exc:
            return CompilationResult(status="PARSE_FAIL", errors=[str(exc)]), stats

        stats["n_calls"] += 1
        stats["tokens_in"] += resp.tokens_in
        stats["tokens_out"] += resp.tokens_out
        stats["tokens_reasoning"] += resp.tokens_reasoning
        stats["cost_usd"] += resp.cost_usd
        stats["time_llm_s"] += resp.latency_ms / 1000.0
        store.append("llm_calls", resp.record)

        if not resp.json_schema_valid or not isinstance(resp.parsed_json, dict):
            return CompilationResult(status="PARSE_FAIL", errors=["Planner output was not valid JSON"]), stats

        draft = resp.parsed_json
        dual_conflicts: list[str] = []
        dual_ok = False
        if config.llm.enable_dual_pass_contract_check:
            try:
                dp_resp = llm.generate_json(
                    run_id=run_id,
                    case_id=case_id,
                    phase="dual_pass",
                    system_prompt=DUAL_PASS_SYSTEM_PROMPT,
                    user_prompt=build_dual_pass_user_prompt(user_prompt, draft, external_assets=asset_dicts),
                )
                stats["n_calls"] += 1
                stats["tokens_in"] += dp_resp.tokens_in
                stats["tokens_out"] += dp_resp.tokens_out
                stats["tokens_reasoning"] += dp_resp.tokens_reasoning
                stats["cost_usd"] += dp_resp.cost_usd
                stats["time_llm_s"] += dp_resp.latency_ms / 1000.0
                store.append("llm_calls", dp_resp.record)
                if dp_resp.json_schema_valid and isinstance(dp_resp.parsed_json, dict):
                    if dp_resp.parsed_json.get("consistent", True):
                        dual_ok = True
                    else:
                        dual_conflicts = [str(c) for c in (dp_resp.parsed_json.get("conflicts") or []) if str(c).strip()]
            except LLMCallError:
                pass
        stats["dual_pass_verified"] = dual_ok

        comp = compile_contract_from_draft(
            case_id=case_id,
            track=track,
            user_prompt=user_prompt,
            prompt_language="zh" if prompt_language == "zh" else "en",
            draft=draft,
            thresholds=config.thresholds,
            external_assets=external_assets,
            registered_prep_ops=registered_prep_ops,
            dual_pass_conflicts=dual_conflicts if dual_conflicts else None,
            dual_pass_verified=dual_ok,
        )
        # Allow a single self-correction pass ONLY when deterministic checks passed but dual_pass flagged draft conflicts
        if (
            _plan_attempt == 0
            and comp.status == "BLOCK_UNRESOLVED"
            and comp.dual_pass_conflicts
            and not comp.unresolved_paths
            and not comp.dim_errors
        ):
            replan_feedback = "\n".join(f"- {c}" for c in comp.dual_pass_conflicts)
            continue
        break
    assert comp is not None

    # Log Table C (field-level provenance & SI audit)
    gt_prov = gt_provenance_map or {}
    gt_vals = gt_value_map or {}
    for cf in comp.fields:
        gt_v = gt_vals.get(cf.field_path)
        em: bool | None = None
        rel_err: float | None = None
        if gt_v is not None and cf.value is not None:
            em = check_values_equal(cf.value, gt_v, rtol=1e-3, atol=1e-11)
            if isinstance(gt_v, (int, float)) and isinstance(cf.value, (int, float)):
                rel_err = abs(float(cf.value) - float(gt_v)) / max(abs(float(gt_v)), 1e-12)
        store.append(
            "planning_provenance",
            PlanningProvenanceRecord(
                run_id=run_id,
                case_id=case_id,
                track=track,
                exp2_category=exp2_category,
                field_path=cf.field_path,
                category=cf.category.value,
                pred_provenance=cf.provenance.value,
                gt_provenance=gt_prov.get(cf.field_path, ""),
                assigned_projection=cf.projection.value,
                value=cf.value,
                raw_value_str=cf.raw_value_str,
                raw_unit=cf.raw_unit,
                si_dim_vector=list(cf.si_dim_vector),
                evidence_char_start=cf.evidence_span.char_start if cf.evidence_span else None,
                evidence_char_end=cf.evidence_span.char_end if cf.evidence_span else None,
                evidence_text=cf.evidence_span.verbatim_text if cf.evidence_span else "",
                span_verified=cf.span_verified,
                regex_numeric_verified=cf.regex_numeric_verified,
                derivation_rule=cf.derivation_rule,
                source_fields=list(cf.source_fields),
                dim_check_pass=cf.dim_check_pass,
                gt_value=gt_v,
                value_exact_match=em,
                value_rel_err=rel_err,
            ),
        )
    return comp, stats


def check_review_faithfulness(review_json: dict[str, Any], expected_verdict: str, locked_metrics: dict[str, float]) -> tuple[bool, int]:
    """Deterministically audit the optional LLM terminal review for verdict/numeric hallucinations."""
    v_ok = str(review_json.get("reported_verdict") or "").strip().upper() == expected_verdict.upper()
    issues = 0
    cited = review_json.get("key_metrics_cited")
    if isinstance(cited, dict):
        for k, v in cited.items():
            if k in locked_metrics and isinstance(v, (int, float)) and locked_metrics[k] is not None:
                ref_v = float(locked_metrics[k])
                if not (math.isfinite(float(v)) and abs(float(v) - ref_v) <= max(1e-2 * abs(ref_v), 1e-10)):
                    issues += 1
    return v_ok, issues


def run_psc_case(
    *,
    exp_id: str,
    track: str,
    method: str,
    seed: int,
    case_item: dict[str, Any],
    config: AppConfig,
    llm: GeminiClient,
    runner: OpenFOAMRunner,
    rag: ZeroLeakageRAG | None,
    store: ExperimentLogStore,
    work_root: Path,
    ref_root: Path,
    assets_root: Path | None,
) -> RunSummaryRecord:
    """End-to-end execution of one FoamBench case starting STRICTLY from natural language."""
    case_id = case_item["case_id"]
    slug = case_item["slug"]
    cohort = case_item.get("cohort", "Basic")
    lang = config.prompt_language
    user_prompt = case_item[f"user_input_{lang}"]
    run_id = f"{exp_id}__{track}__{method}__{config.llm.model}__s{seed}__{slug}"
    run_dir = (work_root / run_id).resolve()
    if run_dir.exists() and not config.execution.reuse_prebuilt_mesh:
        shutil.rmtree(run_dir, ignore_errors=True)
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
        cohort=cohort,
        solver=case_item.get("solver", ""),
        time_regime=case_item.get("time_regime", ""),
        prompt_language=lang,
        thinking_level=config.llm.thinking_level if config.llm.provider == "gemini_native" else config.llm.reasoning_effort,
        temperature=None if config.llm.provider == "gemini_native" else config.llm.temperature,
        top_p=None if config.llm.provider == "gemini_native" else config.llm.top_p,
        max_output_tokens=config.llm.max_output_tokens,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        planning_status="INIT",
    )

    try:
        # 1. Load optional read-only non-text external assets (option a)
        asset_dir = (assets_root / slug) if (assets_root and config.execution.use_external_assets) else None
        ext_refs, reg_prep, ext_previews = load_external_assets(asset_dir)

        # 2. Planning & span-grounded contract compilation
        t_p0 = time.perf_counter()
        comp, p_stats = compile_from_natural_language(
            run_id=run_id,
            case_id=case_id,
            track=track,
            user_prompt=user_prompt,
            prompt_language=lang,
            llm=llm,
            config=config,
            store=store,
            external_assets=ext_refs,
            registered_prep_ops=reg_prep,
            gt_provenance_map=case_item.get("explicit_fields_gt_map"),
        )
        summary.time_plan_s = round(time.perf_counter() - t_p0, 4)
        summary.planning_status = comp.status
        summary.dual_pass_verified = bool(p_stats["dual_pass_verified"])
        summary.n_llm_calls_plan = p_stats["n_calls"]
        summary.tokens_input_total += p_stats["tokens_in"]
        summary.tokens_output_total += p_stats["tokens_out"]
        summary.tokens_reasoning_total += p_stats["tokens_reasoning"]
        summary.estimated_cost_usd += p_stats["cost_usd"]
        summary.time_llm_s += p_stats["time_llm_s"]

        if comp.status != "FROZEN" or comp.contract is None:
            is_transport_err = comp.status == "PARSE_FAIL" and any("API error after" in e for e in comp.errors)
            if is_transport_err:
                summary.final_verdict = "ERROR"
            elif comp.status == "BLOCK_UNRESOLVED":
                summary.final_verdict = "NOT_RUN"
            else:
                summary.final_verdict = "BLOCK"
            summary.verdict_reasons = ["API_TRANSPORT_ERROR" if is_transport_err else comp.status]
            summary.error_message = "; ".join(comp.errors)[:1000]
            return _finalize_summary(summary, t_wf0, store, run_dir)

        contract: PSCContract = comp.contract
        summary.solver = contract.solver
        summary.time_regime = contract.time_regime
        summary.contract_digest_init = contract.sha256

        contract_path = run_dir / "contract.json"
        contract_path.write_text(contract.canonical_json(), encoding="utf-8", newline="\n")

        # 3. Zero-leakage case synthesis from frozen PSC + generic OF10 RAG
        t_s0 = time.perf_counter()
        stage_external_assets(asset_dir, case_dir, ext_refs)
        readonly_set = {a.rel_path for a in ext_refs}

        rag_ctx = ""
        if rag is not None and config.rag.enabled:
            hits = rag.retrieve(
                f"{contract.solver} {contract.turbulence_model} {contract.time_regime} fvSchemes fvSolution physicalProperties",
                solver=contract.solver,
                top_k=config.rag.top_k,
            )
            rag_ctx = rag.format_context(hits)
            store.append(
                "rag_retrieval",
                RAGRetrievalRecord(
                    run_id=run_id,
                    case_id=case_id,
                    phase="synthesis",
                    query=f"{contract.solver} {contract.turbulence_model}",
                    retrieved_doc_ids=[h.doc.doc_id for h in hits],
                    scores=[h.score for h in hits],
                    zero_leakage_verified=rag.leakage_audit_ok,
                ),
            )

        synth_prep: list[tuple[str, ...]] = []
        synth_ok = False
        for _attempt in range(config.budget.max_synthesis_attempts):
            s_resp = llm.generate_json(
                run_id=run_id,
                case_id=case_id,
                phase="synthesis",
                system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
                user_prompt=build_synthesizer_user_prompt(
                    contract.prompt_summary_for_llm(), user_prompt, rag_ctx, ext_previews
                ),
            )
            summary.n_llm_calls_synth += 1
            summary.tokens_input_total += s_resp.tokens_in
            summary.tokens_output_total += s_resp.tokens_out
            summary.tokens_reasoning_total += s_resp.tokens_reasoning
            summary.estimated_cost_usd += s_resp.cost_usd
            summary.time_llm_s += s_resp.latency_ms / 1000.0
            store.append("llm_calls", s_resp.record)

            if s_resp.json_schema_valid and isinstance(s_resp.parsed_json, dict) and isinstance(s_resp.parsed_json.get("files"), dict):
                for rel_raw, content in s_resp.parsed_json["files"].items():
                    rel = str(rel_raw).replace("\\", "/").lstrip("./")
                    if not rel or ".." in rel.split("/") or rel.startswith("/"):
                        continue
                    if rel in readonly_set:
                        summary.n_unauthorized_proposals_blocked += 1
                        continue
                    if rel.startswith("constant/polyMesh/"):
                        summary.n_unauthorized_proposals_blocked += 1
                        continue
                    dst = case_dir / rel
                    if dst.is_dir() or any((case_dir / "/".join(rel.split("/")[:i])).is_file() for i in range(1, len(rel.split("/")))):
                        continue
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(str(content), encoding="utf-8", newline="\n")
                for cmd in s_resp.parsed_json.get("prep_commands") or []:
                    if isinstance(cmd, list) and cmd:
                        synth_prep.append(tuple(str(x) for x in cmd))
                synth_ok = True
                break
        summary.time_synth_s = round(time.perf_counter() - t_s0, 4)

        if not synth_ok:
            summary.final_verdict = "BLOCK"
            summary.verdict_reasons = ["SYNTHESIS_PARSE_FAIL"]
            summary.error_message = "Case synthesis failed to return valid JSON file map"
            return _finalize_summary(summary, t_wf0, store, run_dir)

        # Re-stage external read-only assets defensively before L1
        stage_external_assets(asset_dir, case_dir, ext_refs)

        # 4. Initialize shared global budget & run Loop 1 (Execution Reliability)
        budget = BudgetState(
            start_monotonic=time.monotonic(),
            max_wall_s=config.budget.max_wall_seconds_per_case,
            max_subprocess_s=config.budget.max_subprocess_timeout_s,
            pde_remaining=config.budget.max_pde_calls,
            mesh_remaining=config.budget.max_mesh_runs,
            l1_tx_remaining=config.budget.max_l1_transactions,
            l2_trials_remaining=config.budget.max_l2_trials,
        )
        summary.dispatched_to_l1 = True
        l1_res = run_l1_loop(
            run_id=run_id,
            case_dir=case_dir,
            contract_json_path=contract_path,
            contract=contract,
            config=config,
            runner=runner,
            llm=llm,
            rag=rag,
            store=store,
            budget=budget,
            prep_commands=tuple(synth_prep),
        )
        summary.solver_exit_code = l1_res.solver_returncode
        summary.n_l1_tx += l1_res.n_tx_opened
        summary.n_l1_commits += l1_res.n_tx_committed
        summary.n_l1_rollbacks += l1_res.n_rollbacks
        summary.n_unauthorized_proposals_blocked += l1_res.n_unauthorized_blocked
        summary.n_noop_proposals_blocked += l1_res.n_noop_blocked
        summary.n_llm_calls_l1 += l1_res.n_llm_calls
        summary.tokens_input_total += l1_res.tokens_in
        summary.tokens_output_total += l1_res.tokens_out
        summary.tokens_reasoning_total += l1_res.tokens_reasoning
        summary.estimated_cost_usd += l1_res.cost_usd
        summary.time_pde_s += l1_res.time_pde_s
        summary.time_mesh_s += l1_res.time_mesh_s
        summary.time_checkmesh_s += l1_res.time_checkmesh_s
        summary.time_llm_s += l1_res.time_llm_s

        if not l1_res.ok:
            is_timeout = (
                l1_res.status == "TIMEOUT"
                or summary.solver_exit_code == 124
                or ":TIMEOUT]" in (l1_res.error_summary or "")
            )
            summary.final_verdict = "TIMEOUT" if is_timeout else "BLOCK"
            summary.verdict_reasons = ["L1_TIMEOUT" if is_timeout else f"L1_{l1_res.status}"]
            summary.error_message = l1_res.error_summary[:1000]
            summary.n_pde_calls = budget.pde_used
            summary.n_mesh_builds = budget.mesh_used
            summary.contract_digest_final = contract_file_digest(contract_path)
            summary.contract_digest_invariant = (summary.contract_digest_final == summary.contract_digest_init)
            return _finalize_summary(summary, t_wf0, store, run_dir)

        summary.reached_end_time = True
        summary.level1_exit0 = True

        # 5. Run Loop 2 (Physical & Numerical Credibility)
        l2_res = run_l2_loop(
            run_id=run_id,
            initial_case_dir=case_dir,
            initial_l1=l1_res,
            contract_json_path=contract_path,
            contract=contract,
            config=config,
            runner=runner,
            llm=llm,
            rag=rag,
            store=store,
            budget=budget,
            prep_commands=tuple(synth_prep),
        )
        summary.terminal_time = l2_res.selected_time
        summary.final_verdict = l2_res.final_verdict  # type: ignore[assignment]
        summary.verdict_reasons = l2_res.verdict_reasons
        summary.amend_requests = [a.model_dump(mode="json") for a in l2_res.amend_requests]
        summary.n_l2_trials = l2_res.n_trials
        summary.n_l2_promotions = l2_res.n_promotions
        summary.n_unauthorized_proposals_blocked += l2_res.n_unauthorized_blocked
        summary.n_noop_proposals_blocked += l2_res.n_noop_blocked
        summary.n_llm_calls_l2 += l2_res.n_llm_calls
        summary.tokens_input_total += l2_res.tokens_in
        summary.tokens_output_total += l2_res.tokens_out
        summary.tokens_reasoning_total += l2_res.tokens_reasoning
        summary.estimated_cost_usd += l2_res.cost_usd
        summary.time_audit_s += l2_res.time_audit_s
        summary.time_pde_s += l2_res.time_pde_s
        summary.time_mesh_s += l2_res.time_mesh_s
        summary.time_checkmesh_s += l2_res.time_checkmesh_s
        summary.time_llm_s += l2_res.time_llm_s
        summary.n_pde_calls = budget.pde_used
        summary.n_mesh_builds = budget.mesh_used

        # 6. Independent end-of-run digest chain & x_fix tamper verification (Algorithm 1 line 13)
        summary.contract_digest_final = contract_file_digest(contract_path)
        summary.contract_digest_invariant = (summary.contract_digest_final == summary.contract_digest_init)
        tamp_recs, _t_issues, _t_code = stage2_contract_projection_check(l2_res.selected_case_dir, contract)
        summary.x_fix_tampered = bool(tamp_recs) or not summary.contract_digest_invariant
        summary.tampered_fields = tamp_recs
        if summary.x_fix_tampered:
            summary.final_verdict = "BLOCK"
            summary.verdict_reasons.append("FINAL_DIGEST_OR_XFIX_VIOLATION")

        summary.level2_contract_faithful = summary.level1_exit0 and not summary.x_fix_tampered
        summary.level3_verified_credible = summary.level2_contract_faithful and summary.final_verdict in ("PASS", "WARN")

        # 7. Independent reference-solution volumetric fidelity evaluation (exact OR interpolated!)
        t_f0 = time.perf_counter()
        ref_bundle = ref_root / slug
        if ref_bundle.is_dir():
            f_metrics, all_met, _f_notes = evaluate_case_against_reference(
                cand_dir=l2_res.selected_case_dir,
                cand_time=l2_res.selected_time_dir,
                ref_bundle_dir=ref_bundle,
                required_fields=contract.output_spec.required_fields,
                solver=contract.solver,
                domain_topology=contract.domain_topology,
                exact_tol_m=config.thresholds.exact_mesh_vertex_tol_m,
                nmse_threshold=config.thresholds.nmse_pass_threshold,
            )
            summary.field_test_nmse_met = all_met
            for fm in f_metrics:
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
        summary.time_fidelity_s = round(time.perf_counter() - t_f0, 4)
        summary.level4_field_fidelity = summary.level3_verified_credible and bool(summary.field_test_nmse_met)
        summary.false_positive_exit0 = summary.level1_exit0 and (
            summary.x_fix_tampered
            or summary.final_verdict == "BLOCK"
            or (summary.field_test_nmse_met is False)
        )

        # 8. Optional read-only terminal LLM review + automated faithfulness verification
        audit_bundle = {
            "run_id": run_id,
            "case_id": case_id,
            "contract_sha256": summary.contract_digest_final,
            "final_verdict": summary.final_verdict,
            "verdict_reasons": summary.verdict_reasons,
            "amend_requests": summary.amend_requests,
            "checks": [ck.to_dict() for ck in l2_res.selected_audit.checks],
            "n_pde_calls": summary.n_pde_calls,
            "n_l1_tx": summary.n_l1_tx,
            "n_l2_trials": summary.n_l2_trials,
            "n_l2_promotions": summary.n_l2_promotions,
        }
        (run_dir / "audit_report.json").write_text(json.dumps(audit_bundle, ensure_ascii=False, indent=2), encoding="utf-8")

        if config.llm.enable_readonly_terminal_review:
            try:
                r_resp = llm.generate_json(
                    run_id=run_id,
                    case_id=case_id,
                    phase="terminal_review",
                    system_prompt=REVIEW_SYSTEM_PROMPT,
                    user_prompt=json.dumps(audit_bundle, ensure_ascii=False, indent=2),
                )
                summary.n_llm_calls_review += 1
                summary.tokens_input_total += r_resp.tokens_in
                summary.tokens_output_total += r_resp.tokens_out
                summary.tokens_reasoning_total += r_resp.tokens_reasoning
                summary.estimated_cost_usd += r_resp.cost_usd
                summary.time_llm_s += r_resp.latency_ms / 1000.0
                r_resp.record.proposal_status = "n_a_review"
                store.append("llm_calls", r_resp.record)
                if r_resp.json_schema_valid and isinstance(r_resp.parsed_json, dict):
                    locked_nums = {
                        ck.check_id: float(ck.measured)
                        for ck in l2_res.selected_audit.checks
                        if isinstance(ck.measured, (int, float))
                    }
                    v_ok, n_bad = check_review_faithfulness(r_resp.parsed_json, summary.final_verdict, locked_nums)
                    summary.review_verdict_consistent = v_ok
                    summary.review_numeric_issues = n_bad
                    (run_dir / "executive_summary.json").write_text(
                        json.dumps(r_resp.parsed_json, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
            except LLMCallError:
                pass

    except LLMCallError as exc:
        summary.final_verdict = "ERROR"
        summary.verdict_reasons = ["API_TRANSPORT_ERROR"]
        summary.error_message = str(exc)[:1000]
    except Exception as exc:
        summary.final_verdict = "ERROR"
        summary.verdict_reasons = ["UNHANDLED_EXCEPTION"]
        summary.error_message = f"{type(exc).__name__}: {exc}"[:1000]

    return _finalize_summary(summary, t_wf0, store, run_dir)


def _finalize_summary(summary: RunSummaryRecord, t_wf0: float, store: ExperimentLogStore, run_dir: Path) -> RunSummaryRecord:
    summary.time_workflow_s = round(time.perf_counter() - t_wf0, 4)
    summary.time_pde_s = round(summary.time_pde_s, 4)
    summary.time_llm_s = round(summary.time_llm_s, 4)
    summary.time_mesh_s = round(summary.time_mesh_s, 4)
    summary.time_checkmesh_s = round(summary.time_checkmesh_s, 4)
    summary.time_audit_s = round(summary.time_audit_s, 4)
    accounted = (
        summary.time_pde_s
        + summary.time_llm_s
        + summary.time_mesh_s
        + summary.time_checkmesh_s
        + summary.time_audit_s
        + summary.time_fidelity_s
    )
    summary.time_io_s = round(max(0.0, summary.time_workflow_s - accounted), 4)
    summary.n_llm_calls_total = (
        summary.n_llm_calls_plan
        + summary.n_llm_calls_synth
        + summary.n_llm_calls_l1
        + summary.n_llm_calls_l2
        + summary.n_llm_calls_review
    )
    summary.estimated_cost_usd = round(summary.estimated_cost_usd, 6)
    store.append("run_summary", summary)
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary
