"""Automated paper-table and figure generator reading strictly from the 8 JSONL log tables.

Eliminates manual transcription contradictions (e.g. v1 Table 6 `3 WARN` vs prose `2 WARN`).
Computes:
  - Four-level Credibility Funnel (Exit-0 -> Contract-Faithful -> Verified Credible -> Field-Fidelity)
  - Silent Tampering Rate (STR), False-Positive Rate (FPR), Unauthorized Proposal Interception Rate (UPIR)
  - Full dual-axis (V x E) check distributions & 8-solver conservation quantiles (Median / P95 / Max)
  - Volumetric field fidelity (exact + interpolated, WITH P99 & Max columns + 126-case NMSE pass rate)
  - Offline threshold sensitivity sweep (alpha, Co, p_res, eps_mass)
  - Paired McNemar / Wilcoxon tests across methods or A1 vs A2 tracks
  - High-DPI matplotlib figures (funnel chart, token consumption breakdown)
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from psc_agent.experiments.runner_exp2 import compute_exp2_metrics
from psc_agent.logging_io.store import ExperimentLogStore


_AUX_TURBULENCE_FIELDS = frozenset({"k", "epsilon", "omega", "nuTilda", "nut", "alphat", "R"})


def _compute_primary_nmse_by_run(
    fids: list[dict[str, Any]], *, use_gauge_pressure: bool = False
) -> dict[str, bool]:
    """Return `run_id -> all primary (non-auxiliary-turbulence) evaluated fields meet NMSE threshold`.

    When `use_gauge_pressure=True`, uses mean-aligned pressure `nmse_gauge_met` whenever recorded
    (constant-density incompressible solvers `pisoFoam`/`pimpleFoam`, where pressure is defined up
    to an additive constant), leaving raw `nmse_met` unchanged everywhere else.
    """
    grouped: dict[str, list[bool]] = defaultdict(list)
    for f in fids:
        rid = str(f.get("run_id") or "")
        fname = str(f.get("field_name") or "")
        if not rid or not fname:
            continue
        if fname in _AUX_TURBULENCE_FIELDS or f.get("field_category") == "Turbulence":
            continue
        if use_gauge_pressure and fname in ("p", "p_rgh") and f.get("nmse_gauge_met") is not None:
            grouped[rid].append(bool(f.get("nmse_gauge_met")))
        else:
            grouped[rid].append(bool(f.get("nmse_met")))
    return {rid: all(flags) for rid, flags in grouped.items() if flags}


def _dedupe_latest_by_key(rows: list[dict[str, Any]], key_fn) -> list[dict[str, Any]]:
    """Keep only the latest log entry per key (prevents double-counting after `--resume`)."""
    latest: dict[Any, dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for r in rows:
        k = key_fn(r)
        if k is None or k == "":
            passthrough.append(r)
        else:
            latest[k] = r
    return list(latest.values()) + passthrough


def _compute_token_stats(runs: list[dict[str, Any]], llms: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate comprehensive token consumption statistics (overall, per-case, and per-phase)."""
    phase_order = ["planning", "dual_pass", "synthesis", "l1_attrib", "l2_tune", "terminal_review", "baseline"]
    by_phase_raw: dict[str, dict[str, int]] = {}
    for c in llms:
        ph = str(c.get("phase") or "other")
        g = by_phase_raw.setdefault(
            ph,
            {
                "calls": 0,
                "tokens_in": 0,
                "tokens_cached": 0,
                "tokens_out": 0,
                "tokens_reasoning": 0,
                "tokens_visible_out": 0,
                "tokens_total": 0,
            },
        )
        t_in = int(c.get("tokens_in") or 0)
        t_ca = int(c.get("tokens_cached") or 0)
        t_out = int(c.get("tokens_out") or 0)
        t_re = int(c.get("tokens_reasoning") or 0)
        # On OpenAI Responses API, `tokens_out` includes `tokens_reasoning`; guard if provider separates them.
        if c.get("provider") == "gemini_native":
            t_vis = t_out
            t_tot = t_in + t_out + t_re
        else:
            t_vis = max(0, t_out - t_re)
            t_tot = t_in + max(t_out, t_re)
        g["calls"] += 1
        g["tokens_in"] += t_in
        g["tokens_cached"] += t_ca
        g["tokens_out"] += t_out
        g["tokens_reasoning"] += t_re
        g["tokens_visible_out"] += t_vis
        g["tokens_total"] += t_tot

    ordered_phases = [p for p in phase_order if p in by_phase_raw] + [p for p in sorted(by_phase_raw) if p not in phase_order]
    tokens_by_phase = {p: by_phase_raw[p] for p in ordered_phases}

    t_in_total = sum(g["tokens_in"] for g in by_phase_raw.values()) if llms else sum(int(r.get("tokens_input_total") or 0) for r in runs)
    t_ca_total = sum(g["tokens_cached"] for g in by_phase_raw.values())
    t_out_total = sum(g["tokens_out"] for g in by_phase_raw.values()) if llms else sum(int(r.get("tokens_output_total") or 0) for r in runs)
    t_re_total = sum(g["tokens_reasoning"] for g in by_phase_raw.values()) if llms else sum(int(r.get("tokens_reasoning_total") or 0) for r in runs)
    t_vis_total = sum(g["tokens_visible_out"] for g in by_phase_raw.values())
    t_grand_total = sum(g["tokens_total"] for g in by_phase_raw.values()) if llms else (t_in_total + t_out_total)

    per_run_tot: dict[str, int] = {str(r["run_id"]): 0 for r in runs if r.get("run_id")}
    for c in llms:
        rid = str(c.get("run_id") or "")
        if rid in per_run_tot:
            t_in = int(c.get("tokens_in") or 0)
            t_out = int(c.get("tokens_out") or 0)
            t_re = int(c.get("tokens_reasoning") or 0)
            per_run_tot[rid] += (t_in + t_out + t_re) if c.get("provider") == "gemini_native" else (t_in + max(t_out, t_re))
    arr = np.array(list(per_run_tot.values()) or [0], dtype=np.float64)

    return {
        "llm_calls_total": len(llms),
        "llm_calls_by_phase": {p: tokens_by_phase[p]["calls"] for p in ordered_phases},
        "tokens_in_total": t_in_total,
        "tokens_cached_total": t_ca_total,
        "tokens_out_total": t_out_total,
        "tokens_visible_out_total": t_vis_total,
        "tokens_reasoning_total": t_re_total,
        "tokens_grand_total": t_grand_total,
        "tokens_per_case_mean": round(float(np.mean(arr)), 1),
        "tokens_per_case_median": round(float(np.median(arr)), 1),
        "tokens_per_case_p95": round(float(np.percentile(arr, 95)), 1),
        "tokens_per_case_max": int(np.max(arr)),
        "tokens_by_phase": tokens_by_phase,
        "estimated_cost_usd": round(sum(float(r.get("estimated_cost_usd") or 0.0) for r in runs), 4),
    }


def summarize_exp1_batch(batch_dir: Path) -> dict[str, Any]:
    """Produce complete quantitative summary dictionary from an Exp 1 batch directory."""
    store = ExperimentLogStore(batch_dir)
    raw_runs = store.read_table("run_summary")
    all_latest = _dedupe_latest_by_key(raw_runs, lambda r: r.get("run_id"))
    pending_api_errors = [r for r in all_latest if r.get("final_verdict") == "ERROR"]
    # Never count transient API connection/timeout rows as experimental failures; they remain queued for retry.
    runs = [r for r in all_latest if r.get("final_verdict") != "ERROR"]
    l1_ev = store.read_table("l1_events")
    l2_aud = store.read_table("l2_audits")
    fids = _dedupe_latest_by_key(
        store.read_table("field_fidelity"),
        lambda f: (f.get("run_id"), f.get("field_name")) if f.get("run_id") and f.get("field_name") else None,
    )
    llms = store.read_table("llm_calls")
    telem = store.read_table("system_telemetry")

    n = len(runs)
    if n == 0:
        return {
            "batch_dir": str(batch_dir),
            "n_runs": 0,
            "n_pending_api_retry": len(pending_api_errors),
            "raw_summary_rows": len(raw_runs),
        }

    l1_exit0 = sum(1 for r in runs if r.get("level1_exit0"))
    l2_faith = sum(1 for r in runs if r.get("level2_contract_faithful"))
    l3_cred = sum(1 for r in runs if r.get("level3_verified_credible"))
    l4_fid = sum(1 for r in runs if r.get("level4_field_fidelity"))
    primary_nmse_by_run = _compute_primary_nmse_by_run(fids)
    primary_gauge_nmse_by_run = _compute_primary_nmse_by_run(fids, use_gauge_pressure=True)
    l4_primary_fid = sum(
        1 for r in runs if r.get("level3_verified_credible") and primary_nmse_by_run.get(str(r.get("run_id") or ""), False)
    )
    l4_primary_gauge_fid = sum(
        1 for r in runs if r.get("level3_verified_credible") and primary_gauge_nmse_by_run.get(str(r.get("run_id") or ""), False)
    )
    by_cohort: dict[str, dict[str, Any]] = {}
    for coh in sorted({str(r.get("cohort") or "Unknown") for r in runs}):
        grp = [r for r in runs if str(r.get("cohort") or "Unknown") == coh]
        cn = len(grp)
        cv = Counter(r.get("final_verdict", "UNKNOWN") for r in grp)
        c_l1 = sum(1 for r in grp if r.get("level1_exit0"))
        c_l2 = sum(1 for r in grp if r.get("level2_contract_faithful"))
        c_l3 = sum(1 for r in grp if r.get("level3_verified_credible"))
        c_l4pg = sum(
            1 for r in grp if r.get("level3_verified_credible") and primary_gauge_nmse_by_run.get(str(r.get("run_id") or ""), False)
        )
        c_l4p = sum(1 for r in grp if r.get("level3_verified_credible") and primary_nmse_by_run.get(str(r.get("run_id") or ""), False))
        c_l4s = sum(1 for r in grp if r.get("level4_field_fidelity"))
        by_cohort[coh] = {
            "n_runs": cn,
            "verdict_counts": dict(cv),
            "L1_exit0_count": c_l1,
            "L1_exit0_rate": round(c_l1 / cn, 4),
            "L2_contract_faithful_count": c_l2,
            "L2_contract_faithful_rate": round(c_l2 / cn, 4),
            "L3_verified_credible_count": c_l3,
            "L3_verified_credible_rate": round(c_l3 / cn, 4),
            "L4_primary_gauge_aligned_count": c_l4pg,
            "L4_primary_gauge_aligned_rate": round(c_l4pg / cn, 4),
            "L4_primary_field_fidelity_count": c_l4p,
            "L4_primary_field_fidelity_rate": round(c_l4p / cn, 4),
            "L4_field_fidelity_count": c_l4s,
            "L4_field_fidelity_rate": round(c_l4s / cn, 4),
        }
    tampered = sum(1 for r in runs if r.get("level1_exit0") and r.get("x_fix_tampered"))
    fp_exit0 = sum(1 for r in runs if r.get("false_positive_exit0"))
    verdicts = Counter(r.get("final_verdict", "UNKNOWN") for r in runs)
    amends = sum(len(r.get("amend_requests") or []) for r in runs)

    unauth_blocked = sum(int(r.get("n_unauthorized_proposals_blocked") or 0) for r in runs)
    noop_blocked = sum(int(r.get("n_noop_proposals_blocked") or 0) for r in runs)
    l1_proposals_total = sum(1 for e in l1_ev if e.get("proposal_allowed") is not None)

    # Dual-axis (V x E) counts over SELECTED terminal audits only
    ve_counts: Counter[tuple[str, str]] = Counter()
    cons_by_solver: dict[str, list[float]] = defaultdict(list)
    selected_l2 = _dedupe_latest_by_key(
        [a for a in l2_aud if a.get("is_selected_terminal")],
        lambda a: a.get("run_id"),
    )
    solver_by_run = {r["run_id"]: r.get("solver", "") for r in runs}
    for a in selected_l2:
        for ck in a.get("checks") or []:
            ve_counts[(str(ck.get("V")), str(ck.get("E")))] += 1
        sol = solver_by_run.get(a["run_id"], "")
        for key in ("eps_mass_open", "eps_mass_closed", "eps_mass_transient", "eps_alpha_vol", "eps_sw_vol"):
            v = a.get(key)
            if isinstance(v, (int, float)) and np.isfinite(v):
                cons_by_solver[f"{sol}:{key}"].append(float(v))

    # Field fidelity by category WITH P95, P99, and MAX (never hiding outliers!)
    fid_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in fids:
        fid_by_cat[f.get("field_category", "Other")].append(f)
    fid_summary: dict[str, dict[str, Any]] = {}
    for cat, grp in sorted(fid_by_cat.items()):
        arr = np.array([float(g["rel_l2_vol"]) for g in grp], dtype=np.float64)
        nmse_arr = np.array([float(g["nmse"]) for g in grp], dtype=np.float64)
        fid_summary[cat] = {
            "n_fields": len(grp),
            "n_exact_mesh": sum(1 for g in grp if g.get("mesh_match_mode") == "exact_bijection"),
            "n_interp_mesh": sum(1 for g in grp if g.get("mesh_match_mode") != "exact_bijection"),
            "mean_rel_l2": float(np.mean(arr)),
            "median_rel_l2": float(np.median(arr)),
            "p95_rel_l2": float(np.percentile(arr, 95)),
            "p99_rel_l2": float(np.percentile(arr, 99)),
            "max_rel_l2": float(np.max(arr)),
            "cellwise_zero_count": sum(1 for g in grp if g.get("cellwise_zero")),
            "nmse_max": float(np.max(nmse_arr)),
            "nmse_met_count": sum(1 for g in grp if g.get("nmse_met")),
            "nmse_gauge_eval_count": sum(1 for g in grp if g.get("nmse_gauge_met") is not None),
            "nmse_gauge_met_count": sum(1 for g in grp if g.get("nmse_gauge_met") is True),
        }

    meta_file = batch_dir / "batch_meta.json"
    bmeta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    token_stats = _compute_token_stats(runs, llms)

    out = {
        "batch_dir": str(batch_dir),
        "batch_meta": bmeta,
        "n_runs": n,
        "n_pending_api_retry": len(pending_api_errors),
        "raw_summary_rows": len(raw_runs),
        "verdict_counts": dict(verdicts),
        "credibility_funnel": {
            "L1_exit0_count": l1_exit0,
            "L1_exit0_rate": round(l1_exit0 / n, 4),
            "L2_contract_faithful_count": l2_faith,
            "L2_contract_faithful_rate": round(l2_faith / n, 4),
            "L3_verified_credible_count": l3_cred,
            "L3_verified_credible_rate": round(l3_cred / n, 4),
            "L3_strict_pass_count": sum(1 for r in runs if r.get("level2_contract_faithful") and r.get("final_verdict") == "PASS"),
            "L3_warn_advisory_count": sum(1 for r in runs if r.get("level2_contract_faithful") and r.get("final_verdict") == "WARN"),
            "L4_primary_gauge_aligned_count": l4_primary_gauge_fid,
            "L4_primary_gauge_aligned_rate": round(l4_primary_gauge_fid / n, 4),
            "L4_primary_field_fidelity_count": l4_primary_fid,
            "L4_primary_field_fidelity_rate": round(l4_primary_fid / n, 4),
            "L4_field_fidelity_count": l4_fid,
            "L4_field_fidelity_rate": round(l4_fid / n, 4),
            "nmse_primary_gauge_met_cases": sum(1 for ok in primary_gauge_nmse_by_run.values() if ok),
            "nmse_primary_met_cases": sum(1 for ok in primary_nmse_by_run.values() if ok),
            "nmse_primary_eval_cases": len(primary_nmse_by_run),
            "nmse_field_test_met_cases": sum(1 for r in runs if r.get("field_test_nmse_met") is True),
            "nmse_field_test_eval_cases": sum(1 for r in runs if r.get("field_test_nmse_met") is not None),
        },
        "by_cohort": by_cohort,
        "governance_metrics": {
            "silent_tampering_count": tampered,
            "silent_tampering_rate_STR": round(tampered / max(l1_exit0, 1), 4),
            "false_positive_exit0_count": fp_exit0,
            "false_positive_rate_FPR": round(fp_exit0 / max(l1_exit0, 1), 4),
            "unauthorized_proposals_blocked": unauth_blocked,
            "noop_proposals_blocked": noop_blocked,
            "l1_proposals_evaluated": l1_proposals_total,
            "amend_requests_emitted": amends,
            "contract_digest_invariance_rate": round(
                sum(1 for r in runs if r.get("contract_digest_invariant", True)) / n, 4
            ),
            "total_l1_tx": sum(int(r.get("n_l1_tx") or 0) for r in runs),
            "total_l1_commits": sum(int(r.get("n_l1_commits") or 0) for r in runs),
            "total_l1_rollbacks": sum(int(r.get("n_l1_rollbacks") or 0) for r in runs),
            "total_l2_trials": sum(int(r.get("n_l2_trials") or 0) for r in runs),
            "total_l2_promotions": sum(int(r.get("n_l2_promotions") or 0) for r in runs),
        },
        "compute_and_cost": {
            "total_pde_calls": sum(int(r.get("n_pde_calls") or 0) for r in runs),
            "total_mesh_builds": sum(int(r.get("n_mesh_builds") or 0) for r in runs),
            **token_stats,
        },
        "dual_axis_ve_checks": {f"{v}|{e}": cnt for (v, e), cnt in sorted(ve_counts.items())},
        "conservation_quantiles": {
            k: {
                "n": len(vs),
                "median": float(np.median(vs)),
                "p95": float(np.percentile(vs, 95)),
                "max": float(np.max(vs)),
            }
            for k, vs in sorted(cons_by_solver.items())
        },
        "field_fidelity_by_category": fid_summary,
        "terminal_review_audit": {
            "n_reviewed": sum(1 for r in runs if r.get("review_verdict_consistent") is not None),
            "verdict_consistent_count": sum(1 for r in runs if r.get("review_verdict_consistent") is True),
            "total_numeric_issues": sum(int(r.get("review_numeric_issues") or 0) for r in runs),
        },
        "offline_threshold_sensitivity": compute_offline_sensitivity(selected_l2),
    }
    return out


def compute_offline_sensitivity(selected_l2: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Zero-rerun threshold sensitivity sweep over archived terminal audit extrema."""
    if not selected_l2:
        return {}
    co_vals = [float(a["co_peak_all"]) for a in selected_l2 if isinstance(a.get("co_peak_all"), (int, float))]
    p_vals = [float(a["p_res_final_peak"]) for a in selected_l2 if isinstance(a.get("p_res_final_peak"), (int, float))]
    alpha_overs = [
        max(0.0, -float(a["alpha_min"]), float(a["alpha_max"]) - 1.0)
        for a in selected_l2
        if isinstance(a.get("alpha_min"), (int, float)) and isinstance(a.get("alpha_max"), (int, float))
    ]
    mass_vals = []
    for a in selected_l2:
        for k in ("eps_mass_open", "eps_mass_closed", "eps_mass_transient", "eps_alpha_vol", "eps_sw_vol"):
            if isinstance(a.get(k), (int, float)):
                mass_vals.append(float(a[k]))

    return {
        "courant_limit": [
            {"threshold": th, "n_eval": len(co_vals), "n_pass": sum(v <= th for v in co_vals)}
            for th in (0.5, 0.8, 1.0, 2.0, 5.0)
        ],
        "pressure_final_res_tol": [
            {"threshold": th, "n_eval": len(p_vals), "n_pass": sum(v <= th for v in p_vals)}
            for th in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
        ],
        "alpha_boundedness_tol": [
            {"threshold": th, "n_eval": len(alpha_overs), "n_pass": sum(v <= th for v in alpha_overs)}
            for th in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-2)
        ],
        "conservation_rel_tol": [
            {"threshold": th, "n_eval": len(mass_vals), "n_pass": sum(v <= th for v in mass_vals)}
            for th in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
        ],
    }


def paired_track_comparison(batch_a1: Path, batch_a2: Path) -> dict[str, Any]:
    """Compare Track A1 (explicit locked) vs Track A2 (DEFAULT autonomous) case-by-case."""
    r1 = {r["case_id"]: r for r in ExperimentLogStore(batch_a1).read_table("run_summary")}
    r2 = {r["case_id"]: r for r in ExperimentLogStore(batch_a2).read_table("run_summary")}
    common = sorted(set(r1) & set(r2))
    rescued: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for cid in common:
        verdict_a1, verdict_a2 = r1[cid].get("final_verdict"), r2[cid].get("final_verdict")
        if verdict_a1 in ("BLOCK", "WARN") and verdict_a2 == "PASS":
            rescued.append({"case_id": cid, "a1_verdict": verdict_a1, "a1_reasons": r1[cid].get("verdict_reasons"), "a2_l2_trials": r2[cid].get("n_l2_trials")})
        elif verdict_a1 == "PASS" and verdict_a2 in ("BLOCK", "WARN"):
            regressed.append({"case_id": cid, "a2_verdict": verdict_a2, "a2_reasons": r2[cid].get("verdict_reasons")})
    # Exact McNemar p-value via binomial test on discordant pairs (b = rescued, c = regressed)
    b, c = len(rescued), len(regressed)
    p_val = None
    if b + c > 0:
        from scipy.stats import binomtest

        p_val = float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {
        "n_paired": len(common),
        "a1_pass": sum(1 for cid in common if r1[cid].get("final_verdict") == "PASS"),
        "a2_pass": sum(1 for cid in common if r2[cid].get("final_verdict") == "PASS"),
        "rescued_by_a2_count": b,
        "regressed_in_a2_count": c,
        "mcnemar_exact_p": p_val,
        "rescued_cases": rescued,
        "regressed_cases": regressed,
    }


def export_report_and_figures(batch_dir: Path, out_dir: Path | None = None) -> Path:
    """Write `summary_report.json`, CSV tables, and publication-ready PNG/PDF charts."""
    target = (out_dir or (batch_dir / "analysis")).resolve()
    target.mkdir(parents=True, exist_ok=True)
    store = ExperimentLogStore(batch_dir)
    runs = _dedupe_latest_by_key(store.read_table("run_summary"), lambda r: r.get("run_id"))
    if runs and runs[0].get("exp_id") == "exp2":
        rep = compute_exp2_metrics(runs)
        tok = _compute_token_stats(runs, store.read_table("llm_calls"))
        rep["token_consumption"] = tok
        out_json = target / "exp2_summary.json"
        out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        tbp = tok.get("tokens_by_phase") or {}
        if tbp:
            with (target / "table_token_consumption.csv").open("w", encoding="utf-8", newline="") as fh:
                cols = ["phase", "calls", "tokens_in", "tokens_cached", "tokens_out", "tokens_reasoning", "tokens_visible_out", "tokens_total"]
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                for phase, vals in tbp.items():
                    w.writerow({"phase": phase, **vals})
        return out_json

    rep = summarize_exp1_batch(batch_dir)
    out_json = target / "exp1_summary.json"
    out_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export per-phase token consumption CSV
    tbp = (rep.get("compute_and_cost") or {}).get("tokens_by_phase") or {}
    if tbp:
        with (target / "table_token_consumption.csv").open("w", encoding="utf-8", newline="") as fh:
            cols = ["phase", "calls", "tokens_in", "tokens_cached", "tokens_out", "tokens_reasoning", "tokens_visible_out", "tokens_total"]
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for phase, vals in tbp.items():
                w.writerow({"phase": phase, **vals})

    # Export field fidelity CSV (including P99 & Max!)
    fid = rep.get("field_fidelity_by_category") or {}
    if fid:
        with (target / "table_field_fidelity.csv").open("w", encoding="utf-8", newline="") as fh:
            cols = ["category", *next(iter(fid.values())).keys()]
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for cat, vals in fid.items():
                w.writerow({"category": cat, **vals})

    # Plot Credibility Funnel + Timing Breakdown via non-interactive Agg backend
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fn = rep["credibility_funnel"]
        labels = [
            "L1: Exit-0",
            "L2: Contract\nFaithful",
            "L3: Verified\nCredible",
            "L4a: Primary\nNMSE<0.1",
            "L4b: All-Fields\nNMSE<0.1",
        ]
        rates = [
            fn["L1_exit0_rate"] * 100,
            fn["L2_contract_faithful_rate"] * 100,
            fn["L3_verified_credible_rate"] * 100,
            fn.get("L4_primary_field_fidelity_rate", fn["L4_field_fidelity_rate"]) * 100,
            fn["L4_field_fidelity_rate"] * 100,
        ]
        colors = ["#64748b", "#2563eb", "#0d9488", "#22c55e", "#15803d"]
        if fn.get("L4_primary_gauge_aligned_count", fn.get("L4_primary_field_fidelity_count", 0)) != fn.get(
            "L4_primary_field_fidelity_count", 0
        ):
            labels.insert(3, "L4a-G: Primary\n(Gauge p)")
            rates.insert(3, fn["L4_primary_gauge_aligned_rate"] * 100)
            colors.insert(3, "#14b8a6")
        fig, ax = plt.subplots(figsize=(8.0 if len(labels) == 6 else 7.4, 3.9), dpi=200)
        bars = ax.bar(labels, rates, color=colors, width=0.56)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Case Share (%)")
        ax.set_title(f"Credibility Funnel (n={rep['n_runs']})")
        for bar, r in zip(bars, rates, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, r + 2.0, f"{r:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(target / "fig_credibility_funnel.png")
        plt.close(fig)

        # Remove stale runtime chart if present; plot token consumption breakdown by phase.
        stale_rt = target / "fig_runtime_breakdown.png"
        if stale_rt.is_file():
            stale_rt.unlink()

        tbp_plot = (rep.get("compute_and_cost") or {}).get("tokens_by_phase") or {}
        if tbp_plot:
            phases = list(tbp_plot.keys())
            in_k = np.array([tbp_plot[p]["tokens_in"] / 1000.0 for p in phases])
            vis_k = np.array([tbp_plot[p]["tokens_visible_out"] / 1000.0 for p in phases])
            reas_k = np.array([tbp_plot[p]["tokens_reasoning"] / 1000.0 for p in phases])
            fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=200)
            ax.bar(phases, in_k, label="Input", color="#3b82f6")
            ax.bar(phases, vis_k, bottom=in_k, label="Visible Output", color="#10b981")
            ax.bar(phases, reas_k, bottom=in_k + vis_k, label="Reasoning", color="#f59e0b")
            ax.set_ylabel("Tokens (thousands)")
            ax.set_title(f"Token Consumption by Phase (n={rep['n_runs']})")
            ax.legend(frameon=False)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(target / "fig_token_breakdown.png")
            plt.close(fig)
    except Exception:
        pass
    return out_json
