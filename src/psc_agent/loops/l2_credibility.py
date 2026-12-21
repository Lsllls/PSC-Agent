"""Loop 2 (L2): Dual-axis (V x E) adjudication, lexicographic non-regressive promotion, and AMEND_REQUEST.

Key upgrades (fixing Algorithm 3 & v1 paradoxes):
  1. 100% 8-solver conservation auditing via `conservation.py`.
  2. Three-tier physical boundedness (roundoff PASS / weak overshoot TRIGGER / severe BLOCK).
  3. Solver-regime-aware Courant evaluation separating startup step-1 from marching steps,
     and strictly respecting EXPLICIT prompt maxCo (e.g. pitzDaily/2 maxCo=5).
  4. Lexicographic non-regressive promotion (Eq. 7): allows multi-step monotone progress
     (R(x_new) <= gamma * R(x_old)) with zero regression on passed metrics/warnings/hard checks,
     while final PASS strictly requires J_trig(x*) == empty.
  5. Tried-history deduplication so accept=0 never repeats the exact same parameter config.
  6. Structured read-only `AMEND_REQUEST` whenever a triggered metric needs modifying an
     EXPLICIT parameter locked in x_fix.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from psc_agent.config import AppConfig
from psc_agent.contracts.models import AmendRequest, PSCContract
from psc_agent.llm.client import GeminiClient, LLMCallError
from psc_agent.llm.prompts import L2_TUNE_SYSTEM_PROMPT, build_l2_tune_user_prompt
from psc_agent.logging_io.schemas import L2AuditRecord
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.conservation import TrajectoryStats, audit_all_conservation, parse_solver_log
from psc_agent.loops.l1_execution import BudgetState, L1Result, run_l1_loop
from psc_agent.openfoam.ast_parser import extract_scalar, extract_string, get_key_path, parse_foam_dict
from psc_agent.openfoam.function_objects import strip_psc_functions
from psc_agent.openfoam.patch_dsl import PatchOp, PatchProposal, apply_staged_files, validate_and_stage_patch
from psc_agent.openfoam.runner import CheckMeshReport, OpenFOAMRunner
from psc_agent.rag.retriever import ZeroLeakageRAG


@dataclass
class DualAxisCheck:
    check_id: str
    severity: str       # "PASS" | "WARN" | "BLOCK" | "UNCHECKED" | "N/A"
    evidence: str       # "VERIFIED" | "UNVERIFIED" | "NOT_APPLICABLE"
    measured: Any = None
    threshold: Any = None
    unit: str = ""
    tunable: bool = False
    exceedance_ratio: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "V": self.severity,
            "E": self.evidence,
            "measured": self.measured,
            "threshold": self.threshold,
            "unit": self.unit,
            "tunable": self.tunable,
            "exceedance_ratio": round(self.exceedance_ratio, 6),
            "note": self.note,
        }


@dataclass
class CandidateAudit:
    trial_idx: int
    case_dir: Path
    terminal_time_dir: str
    terminal_time: float
    param_config: dict[str, Any]
    checks: list[DualAxisCheck]
    B_hard: set[str]
    W_set: set[str]
    J_trig: dict[str, float]   # check_id -> normalized ratio m_j / tau_j (> 1.0)
    max_exceedance_ratio: float
    case_verdict: str          # "PASS" | "WARN" | "BLOCK" | "UNVERIFIED"
    cons_data: dict[str, Any]
    traj_stats: TrajectoryStats
    trajectory_csv: str = ""
    verdict_reasons: list[str] = field(default_factory=list)


@dataclass
class L2Result:
    selected_case_dir: Path
    selected_time_dir: str
    selected_time: float
    selected_audit: CandidateAudit
    final_verdict: str
    verdict_reasons: list[str] = field(default_factory=list)
    amend_requests: list[AmendRequest] = field(default_factory=list)
    n_trials: int = 0
    n_promotions: int = 0
    n_unauthorized_blocked: int = 0
    n_noop_blocked: int = 0
    n_llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0
    cost_usd: float = 0.0
    time_audit_s: float = 0.0
    time_pde_s: float = 0.0
    time_mesh_s: float = 0.0
    time_checkmesh_s: float = 0.0
    time_llm_s: float = 0.0


def extract_param_snapshot(case_dir: Path) -> dict[str, Any]:
    """Snapshot tunable numerical parameters in a candidate directory for history deduplication."""
    snap: dict[str, Any] = {}
    cd = case_dir / "system" / "controlDict"
    if cd.is_file():
        try:
            ast = parse_foam_dict(strip_psc_functions(cd.read_text(encoding="utf-8")))
            for k in ("deltaT", "endTime", "maxCo", "maxAlphaCo"):
                v = extract_scalar(ast.get(k))
                if v is not None:
                    snap[f"controlDict.{k}"] = v
        except Exception:
            pass
    fvs = case_dir / "system" / "fvSolution"
    if fvs.is_file():
        try:
            ast = parse_foam_dict(fvs.read_text(encoding="utf-8"))
            for kp in (
                "solvers.pFinal.tolerance",
                "solvers.p_rghFinal.tolerance",
                "PISO.nCorrectors",
                "PIMPLE.nCorrectors",
                "PIMPLE.nOuterCorrectors",
                "PIMPLE.nNonOrthogonalCorrectors",
                "PISO.nNonOrthogonalCorrectors",
                "SIMPLE.nNonOrthogonalCorrectors",
                "solvers.\"alpha.water.*\".nAlphaSubCycles",
                "solvers.\"alpha.fuel.*\".nAlphaSubCycles",
                "solvers.alpha.fuel.nAlphaSubCycles",
                "relaxationFactors.fields.p",
                "relaxationFactors.fields.rho",
                "relaxationFactors.equations.p",
                "relaxationFactors.equations.U",
                "relaxationFactors.equations.h",
                "relaxationFactors.equations.e",
                "relaxationFactors.equations.k",
                "relaxationFactors.equations.epsilon",
                "relaxationFactors.equations.omega",
            ):
                v = extract_scalar(get_key_path(ast, kp))
                if v is not None:
                    snap[f"fvSolution.{kp}"] = v
            for kp in ("SIMPLE.transonic", "SIMPLE.consistent", "solvers.p.solver", "solvers.p.smoother"):
                sv = extract_string(get_key_path(ast, kp))
                if sv is not None:
                    snap[f"fvSolution.{kp}"] = sv.strip()
            solvers_dict = ast.get("solvers")
            if isinstance(solvers_dict, dict):
                for sk, sval in solvers_dict.items():
                    if isinstance(sval, dict) and "alpha" in sk.lower():
                        for ak in ("nAlphaSubCycles", "nAlphaCorr", "nLimiterIter"):
                            av = extract_scalar(sval.get(ak))
                            if av is not None:
                                snap[f"fvSolution.solvers.{sk}.{ak}"] = av
                        mc = extract_string(sval.get("MULESCorr"))
                        if mc is not None:
                            snap[f"fvSolution.solvers.{sk}.MULESCorr"] = mc.strip()
        except Exception:
            pass
    return snap


def aggregate_verdict(checks: list[DualAxisCheck]) -> tuple[str, list[str]]:
    """Monotonic severity precedence BLOCK > WARN > PASS over VERIFIED checks only."""
    blocks = [c.check_id for c in checks if c.evidence == "VERIFIED" and c.severity == "BLOCK"]
    if blocks:
        return "BLOCK", blocks
    warns = [c.check_id for c in checks if c.evidence == "VERIFIED" and c.severity == "WARN"]
    if warns:
        return "WARN", warns
    passes = [c.check_id for c in checks if c.evidence == "VERIFIED" and c.severity == "PASS"]
    if passes:
        return "PASS", []
    return "UNVERIFIED", ["no_verified_checks"]


def evaluate_lexicographic_promotion(
    old: CandidateAudit,
    new: CandidateAudit,
    *,
    gamma: float = 0.85,
) -> tuple[bool, str, float | None]:
    """Upgraded Eq. (7): Lexicographic non-regressive partial-order promotion criterion.

    Allows multi-step gradual progress when R(x_new) <= gamma * R(x_old) without any
    regression on passed metrics, warnings, or hard physical constraints.
    """
    if new.B_hard:
        return False, f"hard_violation:{','.join(sorted(new.B_hard))}", None
    if not new.W_set.issubset(old.W_set):
        added = sorted(new.W_set - old.W_set)
        return False, f"new_warning:{','.join(added)}", None
    old_keys = set(old.J_trig.keys())
    new_keys = set(new.J_trig.keys())
    if not new_keys.issubset(old_keys):
        regressed = sorted(new_keys - old_keys)
        return False, f"metric_regressed:{','.join(regressed)}", None

    ratio = (new.max_exceedance_ratio / old.max_exceedance_ratio) if old.max_exceedance_ratio > 0 else 0.0
    if new_keys < old_keys:
        return True, "strict_subset_reduction", ratio
    if old.max_exceedance_ratio > 0 and new.max_exceedance_ratio <= gamma * old.max_exceedance_ratio:
        return True, "sufficient_severity_reduction", ratio
    return False, "insufficient_progress", ratio


def run_deterministic_audit(
    *,
    trial_idx: int,
    case_dir: Path,
    terminal_time_dir: str,
    terminal_time: float,
    solver_log_path: Path,
    checkmesh: CheckMeshReport | None,
    contract: PSCContract,
    config: AppConfig,
    runner: OpenFOAMRunner | None = None,
    trajectory_csv_out: Path | None = None,
) -> CandidateAudit:
    """Execute deterministic dual-axis (V x E) audit covering all 8 solvers."""
    th = config.thresholds
    ospec = contract.output_spec
    checks: list[DualAxisCheck] = []
    B_hard: set[str] = set()
    W_set: set[str] = set()
    J_trig: dict[str, float] = {}

    traj = parse_solver_log(solver_log_path, trajectory_csv_out=trajectory_csv_out)
    cons = audit_all_conservation(
        case_dir=case_dir,
        time_dir=terminal_time_dir,
        solver=contract.solver,
        domain_topology=contract.domain_topology,
        thresholds=th,
        runner=runner,
        steady_audit_binary=config.openfoam.steady_audit_binary,
    )

    # 1. Mesh topology quality check
    if checkmesh is not None:
        if checkmesh.verdict == "BLOCK":
            checks.append(DualAxisCheck("mesh_quality", "BLOCK", "VERIFIED", checkmesh.max_skewness, th.max_skewness_block, note="; ".join(checkmesh.issues)))
            B_hard.add("mesh_quality")
        elif checkmesh.verdict == "WARN":
            checks.append(DualAxisCheck("mesh_quality", "WARN", "VERIFIED", checkmesh.max_skewness, th.max_skewness_warn, note="; ".join(checkmesh.issues)))
            W_set.add("mesh_quality")
        else:
            checks.append(DualAxisCheck("mesh_quality", "PASS", "VERIFIED", checkmesh.max_non_ortho, th.max_non_orthogonality_warn))
    else:
        checks.append(DualAxisCheck("mesh_quality", "UNCHECKED", "UNVERIFIED"))

    # 2. Positive cell volumes & field finiteness / array lengths
    vmin = cons.get("V_cell_min")
    if vmin is not None and vmin > 0.0:
        checks.append(DualAxisCheck("positive_cell_volume", "PASS", "VERIFIED", vmin, 0.0, unit="m3"))
    else:
        checks.append(DualAxisCheck("positive_cell_volume", "BLOCK", "VERIFIED", vmin, 0.0, unit="m3"))
        B_hard.add("positive_cell_volume")

    bad_fin = cons.get("nonfinite_fields") or []
    bad_len = cons.get("length_mismatch_fields") or []
    if not bad_fin and not bad_len:
        checks.append(DualAxisCheck("field_finiteness_and_shape", "PASS", "VERIFIED", 0, 0))
    else:
        checks.append(DualAxisCheck("field_finiteness_and_shape", "BLOCK", "VERIFIED", len(bad_fin) + len(bad_len), 0, note=f"nonfinite={bad_fin}, bad_len={bad_len}"))
        B_hard.add("field_finiteness_and_shape")

    # 3. Required terminal fields completeness
    tpath = case_dir / terminal_time_dir
    missing_req = [rf for rf in ospec.required_fields if not (tpath / rf).is_file()]
    if not missing_req:
        checks.append(DualAxisCheck("required_fields_complete", "PASS", "VERIFIED", len(ospec.required_fields), len(ospec.required_fields)))
    else:
        checks.append(DualAxisCheck("required_fields_complete", "BLOCK", "VERIFIED", missing_req, list(ospec.required_fields), note=f"Missing {missing_req}"))
        B_hard.add("required_fields_complete")

    # 4. Physical boundedness (T>0, rho>0, three-tier alpha & species)
    is_thermal = contract.solver in ("buoyantFoam", "reactingFoam", "rhoCentralFoam", "rhoSimpleFoam")
    if is_thermal:
        tmin = cons.get("T_min")
        if tmin is None:
            checks.append(DualAxisCheck("temperature_positivity", "UNCHECKED", "UNVERIFIED"))
        elif tmin > 0.0:
            checks.append(DualAxisCheck("temperature_positivity", "PASS", "VERIFIED", tmin, 0.0, unit="K"))
        else:
            checks.append(DualAxisCheck("temperature_positivity", "BLOCK", "VERIFIED", tmin, 0.0, unit="K"))
            B_hard.add("temperature_positivity")
        rmin = cons.get("rho_min")
        if rmin is not None:
            if rmin > 0.0:
                checks.append(DualAxisCheck("density_positivity", "PASS", "VERIFIED", rmin, 0.0, unit="kg/m3"))
            else:
                checks.append(DualAxisCheck("density_positivity", "BLOCK", "VERIFIED", rmin, 0.0, unit="kg/m3"))
                B_hard.add("density_positivity")
    else:
        checks.append(DualAxisCheck("thermal_energy_equation", "N/A", "NOT_APPLICABLE", note="Isothermal solver"))

    if contract.solver == "interFoam":
        tier = cons.get("alpha_tier")
        over = float(cons.get("alpha_overshoot") or 0.0)
        if tier is None:
            checks.append(DualAxisCheck("alpha_boundedness", "UNCHECKED", "UNVERIFIED"))
        elif tier == "PASS":
            checks.append(DualAxisCheck("alpha_boundedness", "PASS", "VERIFIED", over, ospec.boundedness_fp_tol, note=f"[{cons['alpha_min']:.3e}, {cons['alpha_max']:.6f}]"))
        elif tier == "TRIGGER":
            ratio = over / max(ospec.boundedness_fp_tol, 1e-12)
            checks.append(DualAxisCheck("alpha_weak_boundedness", "WARN", "VERIFIED", over, ospec.boundedness_fp_tol, tunable=True, exceedance_ratio=ratio, note="Weak numerical overshoot eligible for L2 tuning"))
            J_trig["alpha_weak_boundedness"] = ratio
        else:
            checks.append(DualAxisCheck("alpha_boundedness", "BLOCK", "VERIFIED", over, ospec.boundedness_hard_tol, note=f"Severe VOF violation [{cons['alpha_min']:.3e}, {cons['alpha_max']:.3e}]"))
            B_hard.add("alpha_boundedness")

    if contract.solver == "reactingFoam":
        serr = cons.get("max_species_sum_err")
        if serr is not None:
            if serr <= th.species_sum_tol:
                checks.append(DualAxisCheck("species_normalization", "PASS", "VERIFIED", serr, th.species_sum_tol))
            else:
                checks.append(DualAxisCheck("species_normalization", "BLOCK", "VERIFIED", serr, th.species_sum_tol))
                B_hard.add("species_normalization")
        if cons.get("species_bounded_block"):
            checks.append(DualAxisCheck("species_boundedness", "BLOCK", "VERIFIED", cons["species_bounded_block"], th.boundedness_hard_tol))
            B_hard.add("species_boundedness")

    # 5. Full 8-solver finite-volume conservation checks (100% solver coverage!)
    solver = contract.solver
    if solver == "pimpleFoam":
        em = cons.get("eps_mass_open")
        _add_conservation_check(checks, B_hard, J_trig, "mass_open", em, th.mass_open_rel_tol, hard=True)
    elif solver in ("pisoFoam", "buoyantFoam"):
        ec = cons.get("eps_mass_closed")
        cid = "mass_closed" if solver == "pisoFoam" else "boussinesq_mass_closed"
        _add_conservation_check(checks, B_hard, J_trig, cid, ec, th.mass_closed_rel_tol, hard=False)
    elif solver == "rhoSimpleFoam":
        # When SIMPLE has not yet converged (`simple_converged == False`), budget imbalances
        # are routed to J_trig so L2 can extend steadyEndTime (if adjustable) or tune
        # relaxationFactors; unresolved budget checks still escalate to BLOCK at L2 termination.
        # If SIMPLE already claimed convergence yet budgets violate tolerance, keep hard=True.
        steady_budget_hard = bool(traj.simple_converged)
        em = cons.get("eps_mass_open")
        _add_conservation_check(checks, B_hard, J_trig, "mass_open", em, th.mass_open_rel_tol, hard=steady_budget_hard)
        sb = cons.get("steady_budget")
        if sb is not None:
            m_res = max(sb["momentum_face_res"], sb["momentum_op_res"])
            e_res = max(sb["energy_face_res"], sb["energy_op_res"])
            _add_conservation_check(checks, B_hard, J_trig, "steady_momentum_budget", m_res, th.steady_momentum_rel_tol, hard=steady_budget_hard)
            _add_conservation_check(checks, B_hard, J_trig, "steady_energy_budget", e_res, th.steady_energy_rel_tol, hard=steady_budget_hard)
        else:
            checks.append(DualAxisCheck("steady_momentum_budget", "UNCHECKED", "UNVERIFIED", note="steadyBudgetAudit binary unavailable"))
            checks.append(DualAxisCheck("steady_energy_budget", "UNCHECKED", "UNVERIFIED", note="steadyBudgetAudit binary unavailable"))
    elif solver == "interFoam":
        ev = cons.get("eps_alpha_vol")
        _add_conservation_check(checks, B_hard, J_trig, "vof_phase_volume_conservation", ev, th.volume_alpha_rel_tol, hard=False)
    elif solver == "shallowWaterFoam":
        esw = cons.get("eps_sw_vol")
        _add_conservation_check(checks, B_hard, J_trig, "shallow_water_volume_conservation", esw, th.volume_shallow_rel_tol, hard=False)
    elif solver in ("rhoCentralFoam", "reactingFoam"):
        etr = cons.get("eps_mass_transient")
        _add_conservation_check(checks, B_hard, J_trig, "transient_mass_conservation", etr, th.mass_transient_rel_tol, hard=False)

    # 6. Solver-regime-aware full-trajectory stability & iterative convergence checks (Scheme B)
    _IMPLICIT_SOLVERS = {"pisoFoam", "pimpleFoam", "buoyantFoam"}
    if contract.time_regime != "steady":
        is_adaptive = contract.time_regime == "transient_adaptive"
        is_implicit = solver in _IMPLICIT_SOLVERS
        lag_mult = th.adaptive_co_lag_factor if is_adaptive else 1.0

        if traj.co_peak_all is not None:
            co_lim = ospec.courant_limit
            eff_lim = co_lim * lag_mult
            co_all = traj.co_peak_all
            co_after = traj.co_peak_after_step1
            eps = 1.0 + 1e-6

            if is_implicit:
                # Implicit PISO/PIMPLE/buoyant: <= warn_lim PASS; warn_lim < Co <= implicit_ceil WARN; > ceil trigger L2/BLOCK
                warn_lim = min(co_lim, th.courant_implicit_warn) if ospec.courant_limit_source == "solver_default" else eff_lim
                hard_ceil = max(eff_lim, th.courant_implicit_default * lag_mult)
                if co_all <= warn_lim * eps:
                    note = f"source={ospec.courant_limit_source}"
                    if is_adaptive and co_all > co_lim * eps:
                        note = f"within_adaptive_lag_{lag_mult:.2f}x; {note}"
                    checks.append(DualAxisCheck("peak_courant", "PASS", "VERIFIED", co_all, co_lim, note=note))
                elif co_all <= hard_ceil * eps:
                    checks.append(DualAxisCheck(
                        "peak_courant", "WARN", "VERIFIED", co_all, th.courant_implicit_warn,
                        note=f"implicit_solver_advisory (ceil={hard_ceil:.2f}, step1={traj.co_peak_first_step}, after={co_after})",
                    ))
                    W_set.add("peak_courant")
                elif is_adaptive and co_after is not None and co_after <= hard_ceil * eps:
                    checks.append(DualAxisCheck(
                        "startup_courant", "WARN", "VERIFIED", co_all, hard_ceil,
                        note=f"step1_startup_spike (step1={traj.co_peak_first_step}, after={co_after} <= {hard_ceil:.2f})",
                    ))
                    W_set.add("startup_courant")
                else:
                    ratio = (co_after if (is_adaptive and co_after is not None) else co_all) / max(hard_ceil, 1e-12)
                    checks.append(DualAxisCheck(
                        "peak_courant", "WARN", "VERIFIED", co_all, hard_ceil, tunable=True,
                        exceedance_ratio=max(ratio, co_all / max(hard_ceil, 1e-12)),
                        note=f"implicit_exceeds_ceil={hard_ceil:.2f} (step1={traj.co_peak_first_step}, after={co_after})",
                    ))
                    J_trig["peak_courant"] = max(ratio, co_all / max(hard_ceil, 1e-12))
            else:
                # Explicit / interface / reacting solvers: enforce maxCo with 1-step adaptive lag tolerance & step-1 WARN
                if co_all <= co_lim * eps:
                    checks.append(DualAxisCheck("peak_courant", "PASS", "VERIFIED", co_all, co_lim, note=f"source={ospec.courant_limit_source}"))
                elif is_adaptive and co_all <= eff_lim * eps:
                    checks.append(DualAxisCheck(
                        "peak_courant", "PASS", "VERIFIED", co_all, eff_lim,
                        note=f"within_adaptive_lag_{lag_mult:.2f}x (nominal_maxCo={co_lim}, source={ospec.courant_limit_source})",
                    ))
                elif is_adaptive and co_after is not None and co_after <= eff_lim * eps:
                    checks.append(DualAxisCheck(
                        "startup_courant", "WARN", "VERIFIED", co_all, eff_lim,
                        note=f"step1_startup_spike (step1={traj.co_peak_first_step}, after={co_after} <= {eff_lim:.4g})",
                    ))
                    W_set.add("startup_courant")
                else:
                    ratio = co_all / max(eff_lim, 1e-12)
                    checks.append(DualAxisCheck(
                        "peak_courant", "WARN", "VERIFIED", co_all, eff_lim, tunable=True,
                        exceedance_ratio=ratio,
                        note=f"step1={traj.co_peak_first_step}, after={co_after}, nominal_maxCo={co_lim}",
                    ))
                    J_trig["peak_courant"] = ratio
        else:
            checks.append(DualAxisCheck("peak_courant", "UNCHECKED", "UNVERIFIED"))

        if solver == "interFoam" and traj.alpha_co_peak is not None:
            aco_lim = ospec.courant_limit
            acf = contract.get_field("control.maxAlphaCo")
            if acf is not None and isinstance(acf.value, (int, float)):
                aco_lim = float(acf.value)
            eff_aco = aco_lim * lag_mult
            if traj.alpha_co_peak <= aco_lim * (1.0 + 1e-6):
                checks.append(DualAxisCheck("alpha_courant", "PASS", "VERIFIED", traj.alpha_co_peak, aco_lim))
            elif is_adaptive and traj.alpha_co_peak <= eff_aco * (1.0 + 1e-6):
                checks.append(DualAxisCheck(
                    "alpha_courant", "PASS", "VERIFIED", traj.alpha_co_peak, eff_aco,
                    note=f"within_adaptive_lag_{lag_mult:.2f}x (nominal_maxAlphaCo={aco_lim})",
                ))
            else:
                ratio = traj.alpha_co_peak / max(eff_aco, 1e-12)
                checks.append(DualAxisCheck("alpha_courant", "WARN", "VERIFIED", traj.alpha_co_peak, eff_aco, tunable=True, exceedance_ratio=ratio))
                J_trig["alpha_courant"] = ratio

        if solver != "rhoCentralFoam" and traj.p_res_final_peak is not None:
            plim = ospec.pressure_residual_limit
            if traj.p_res_final_peak <= plim * (1.0 + 1e-6):
                checks.append(DualAxisCheck("pressure_final_residual", "PASS", "VERIFIED", traj.p_res_final_peak, plim))
            else:
                ratio = traj.p_res_final_peak / plim
                checks.append(DualAxisCheck("pressure_final_residual", "WARN", "VERIFIED", traj.p_res_final_peak, plim, tunable=True, exceedance_ratio=ratio))
                J_trig["pressure_final_residual"] = ratio
    else:
        # Steady SIMPLE convergence eligibility
        if traj.simple_converged:
            checks.append(DualAxisCheck("steady_simple_convergence", "PASS", "VERIFIED", True, True, note=f"limiter_active={traj.limiter_active}"))
        else:
            if contract.is_adjustable("control.steadyEndTime"):
                checks.append(DualAxisCheck("steady_simple_convergence", "WARN", "VERIFIED", False, True, tunable=True, exceedance_ratio=2.0, note=f"Unconverged at {terminal_time_dir}; limiter={traj.limiter_active}"))
                J_trig["steady_simple_convergence"] = 2.0
            else:
                checks.append(DualAxisCheck("steady_simple_convergence", "WARN", "VERIFIED", False, True, note=f"Reached fixed pseudo-time cap {terminal_time_dir}; limiter={traj.limiter_active}"))
                W_set.add("steady_simple_convergence")

    max_ratio = max(J_trig.values()) if J_trig else 0.0
    verdict, reasons = aggregate_verdict(checks)
    return CandidateAudit(
        trial_idx=trial_idx,
        case_dir=case_dir,
        terminal_time_dir=terminal_time_dir,
        terminal_time=terminal_time,
        param_config=extract_param_snapshot(case_dir),
        checks=checks,
        B_hard=B_hard,
        W_set=W_set,
        J_trig=J_trig,
        max_exceedance_ratio=max_ratio,
        case_verdict=verdict,
        cons_data=cons,
        traj_stats=traj,
        trajectory_csv=str(trajectory_csv_out) if trajectory_csv_out and trajectory_csv_out.is_file() else "",
        verdict_reasons=reasons,
    )


def _add_conservation_check(
    checks: list[DualAxisCheck],
    B_hard: set[str],
    J_trig: dict[str, float],
    check_id: str,
    val: float | None,
    tol: float,
    *,
    hard: bool,
) -> None:
    if val is None or not math.isfinite(val):
        checks.append(DualAxisCheck(check_id, "UNCHECKED", "UNVERIFIED", threshold=tol))
    elif val <= tol:
        checks.append(DualAxisCheck(check_id, "PASS", "VERIFIED", val, tol))
    elif hard:
        checks.append(DualAxisCheck(check_id, "BLOCK", "VERIFIED", val, tol, exceedance_ratio=val / tol))
        B_hard.add(check_id)
    else:
        ratio = val / tol
        checks.append(DualAxisCheck(check_id, "WARN", "VERIFIED", val, tol, tunable=True, exceedance_ratio=ratio))
        J_trig[check_id] = ratio


def _build_deterministic_fallback_ops(
    audit: CandidateAudit, contract: PSCContract, config: AppConfig, tried_sigs: set[str]
) -> tuple[PatchProposal | None, list[AmendRequest]]:
    """Compute mechanism-matched fallback tuning ops OR emit AMEND_REQUEST when parameter is locked."""
    ops: list[PatchOp] = []
    amends: list[AmendRequest] = []
    th = config.thresholds
    nd = contract.numerical_domain
    snap = audit.param_config

    # Priority 1: Algebraic / closed continuity errors
    if any(k in audit.J_trig for k in ("pressure_final_residual", "mass_closed", "boussinesq_mass_closed")):
        for key in ("solvers.pFinal.tolerance", "solvers.p_rghFinal.tolerance"):
            cur = snap.get(f"fvSolution.{key}")
            if cur is not None:
                nxt = max(nd.pfinal_tol_min, cur * 0.1)
                if nxt < cur * 0.99:
                    ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path=key, value=f"{nxt:.3g}", rationale="Tighten final pressure residual tolerance"))
        if not ops:
            ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path="solvers.pFinal.tolerance", value="1e-7", rationale="Tighten pFinal tolerance to 1e-7"))

    # Priority 2: Courant exceedance (respect x_fix EXPLICIT lock)
    if not ops and any(k in audit.J_trig for k in ("peak_courant", "startup_courant", "alpha_courant")):
        cur_dt = snap.get("controlDict.deltaT")
        if not contract.is_adjustable("control.deltaT"):
            amends.append(
                AmendRequest(
                    case_id=contract.case_id,
                    contract_digest=contract.sha256,
                    locked_field="control.deltaT",
                    current_value=cur_dt,
                    reason=(
                        f"Peak Courant {audit.traj_stats.co_peak_all:.4g} exceeds limit {contract.output_spec.courant_limit}, "
                        "but control.deltaT is EXPLICIT (frozen in x_fix)."
                    ),
                    suggested_action="Authorize unlocking control.deltaT into x_adj (allow monotonic shrinkage).",
                    suggested_interval=(
                        f"[{cur_dt * 0.05:.3g}, {cur_dt:.3g}] s" if cur_dt else "allow deltaT shrinkage"
                    ),
                )
            )
            return None, amends
        if cur_dt is not None and cur_dt > 0:
            co_now = audit.traj_stats.co_peak_all or 2.0
            scale_target = (th.courant_safety_target * contract.output_spec.courant_limit) / max(co_now, 1e-9)
            cand_dt = cur_dt * max(scale_target, 0.1)
            # Pick largest allowed shrunk value satisfying dt_min and (if fixed) exact divisibility
            for factor in th.dt_shrink_factors:
                dt_try = cur_dt * factor
                if nd.dt_min is not None and dt_try < nd.dt_min * (1.0 - 1e-9):
                    continue
                if dt_try <= cand_dt * 1.15 or factor == th.dt_shrink_factors[-1]:
                    if contract.time_regime == "transient_fixed":
                        n_steps = max(1, round(contract.end_time / dt_try))
                        dt_try = contract.end_time / n_steps
                    sig_test = dict(snap)
                    sig_test["controlDict.deltaT"] = float(f"{dt_try:.8g}")
                    if _config_signature(sig_test) not in tried_sigs:
                        ops.append(PatchOp(op="set_entry", file="system/controlDict", key_path="deltaT", value=f"{dt_try:.8g}", rationale=f"Shrink deltaT to bring Co from {co_now:.3g} toward <= {th.courant_safety_target * contract.output_spec.courant_limit:.3g}"))
                        break

    # Priority 3: Weak boundedness or transient volume conservation
    if not ops and any(k in audit.J_trig for k in ("alpha_weak_boundedness", "vof_phase_volume_conservation", "shallow_water_volume_conservation", "transient_mass_conservation")):
        # For VOF (`interFoam`), first tune authorized fvSolution MULES/PIMPLE knobs (respecting x_fix-locked deltaT)
        if contract.solver == "interFoam" and any(k in audit.J_trig for k in ("alpha_weak_boundedness", "vof_phase_volume_conservation")):
            locked_foam = contract.locked_foam_paths()
            sub_keys = [k for k in snap if k.startswith("fvSolution.solvers.") and k.endswith(".nAlphaSubCycles") and "alpha" in k.lower()]
            if sub_keys:
                sub_snap_key = sub_keys[0]
                sub_kp = sub_snap_key[len("fvSolution."):]
                alpha_prefix_snap = sub_snap_key[: -len(".nAlphaSubCycles")]
                alpha_prefix_kp = sub_kp[: -len(".nAlphaSubCycles")]
                cur_sub = int(round(float(snap[sub_snap_key])))
                cur_mules = str(snap.get(f"{alpha_prefix_snap}.MULESCorr", "")).lower()

                # Candidate 1: increase nAlphaSubCycles -> 4 (+ non-ortho & p_rghFinal tol)
                # Candidate 2: switch semi-implicit MULESCorr yes -> no (strict explicit FCT boundedness) with nAlphaSubCycles = 4
                # Candidate 3: increase nAlphaSubCycles -> 8
                vof_candidates: list[tuple[int, str | None]] = []
                if cur_sub < 4:
                    vof_candidates.append((4, None))
                if cur_mules in ("yes", "true", "on"):
                    vof_candidates.append((max(cur_sub, 4), "no"))
                if cur_sub < 8:
                    vof_candidates.append((8, "no" if cur_mules in ("yes", "true", "on") else None))

                for nxt_sub, nxt_mules in vof_candidates:
                    sig_test = dict(snap)
                    cand_ops: list[PatchOp] = []
                    if nxt_sub != cur_sub and ("system/fvSolution", sub_kp) not in locked_foam:
                        cand_ops.append(
                            PatchOp(op="set_entry", file="system/fvSolution", key_path=sub_kp, value=str(nxt_sub), rationale=f"Increase VOF MULES nAlphaSubCycles {cur_sub} -> {nxt_sub} to eliminate weak alpha overshoot")
                        )
                        sig_test[sub_snap_key] = float(nxt_sub)
                    if nxt_mules is not None and cur_mules != nxt_mules and ("system/fvSolution", f"{alpha_prefix_kp}.MULESCorr") not in locked_foam:
                        cand_ops.append(
                            PatchOp(op="set_entry", file="system/fvSolution", key_path=f"{alpha_prefix_kp}.MULESCorr", value=nxt_mules, rationale="Switch to explicit MULES FCT limiter (MULESCorr no) for strict [0,1] VOF boundedness")
                        )
                        sig_test[f"{alpha_prefix_snap}.MULESCorr"] = nxt_mules
                    cur_nno = snap.get("fvSolution.PIMPLE.nNonOrthogonalCorrectors")
                    if cur_nno is not None and int(round(float(cur_nno))) < 1 and ("system/fvSolution", "PIMPLE.nNonOrthogonalCorrectors") not in locked_foam:
                        cand_ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path="PIMPLE.nNonOrthogonalCorrectors", value="1", rationale="Add 1 non-orthogonal corrector on wedge/skewed mesh to tighten flux boundedness"))
                        sig_test["fvSolution.PIMPLE.nNonOrthogonalCorrectors"] = 1.0
                    cur_prgh_tol = snap.get("fvSolution.solvers.p_rghFinal.tolerance")
                    if cur_prgh_tol is not None and float(cur_prgh_tol) > 1e-8 and ("system/fvSolution", "solvers.p_rghFinal.tolerance") not in locked_foam:
                        cand_ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path="solvers.p_rghFinal.tolerance", value="1e-08", rationale="Tighten p_rghFinal tolerance to improve divergence-free flux for MULES"))
                        sig_test["fvSolution.solvers.p_rghFinal.tolerance"] = 1e-8
                    if cand_ops and _config_signature(sig_test) not in tried_sigs:
                        ops.extend(cand_ops)
                        break

        if not ops:
            cur_dt = snap.get("controlDict.deltaT")
            if contract.is_adjustable("control.deltaT") and cur_dt and (nd.dt_min is None or cur_dt * 0.5 >= nd.dt_min):
                dt_try = cur_dt * 0.5
                if contract.time_regime == "transient_fixed":
                    dt_try = contract.end_time / max(1, round(contract.end_time / dt_try))
                ops.append(PatchOp(op="set_entry", file="system/controlDict", key_path="deltaT", value=f"{dt_try:.8g}", rationale="Halve deltaT to tighten transient conservation/boundedness"))
            else:
                amends.append(
                    AmendRequest(
                        case_id=contract.case_id,
                        contract_digest=contract.sha256,
                        locked_field="control.deltaT",
                        current_value=cur_dt,
                        reason=f"Triggered {sorted(audit.J_trig.keys())} cannot be reduced because control.deltaT is locked or at lower bound.",
                        suggested_action="Unlock or lower control.deltaT minimum bound.",
                    )
                )
                return None, amends

    # Priority 4: Steady SIMPLE convergence & unconverged steady budgets
    _steady_trig = ("steady_simple_convergence", "mass_open", "steady_momentum_budget", "steady_energy_budget")
    if not ops and contract.time_regime == "steady" and any(k in audit.J_trig for k in _steady_trig):
        locked_foam = contract.locked_foam_paths()
        transonic_val = str(snap.get("fvSolution.SIMPLE.transonic", "no")).lower()
        consistent_val = str(snap.get("fvSolution.SIMPLE.consistent", "no")).lower()
        has_eq_p = "fvSolution.relaxationFactors.equations.p" in snap
        if (
            contract.solver == "rhoSimpleFoam"
            and (
                transonic_val not in ("yes", "true", "on")
                or consistent_val not in ("yes", "true", "on")
                or not has_eq_p
            )
            and ("system/fvSolution", "SIMPLE.transonic") not in locked_foam
            and audit.traj_stats.limiter_active
        ):
            sig_test = dict(snap)
            t_ops: list[PatchOp] = []
            if transonic_val not in ("yes", "true", "on"):
                t_op_kind = "set_entry" if "fvSolution.SIMPLE.transonic" in snap else "add_entry"
                t_ops.append(PatchOp(op=t_op_kind, file="system/fvSolution", key_path="SIMPLE.transonic", value="yes", rationale="Enable compressible transonic pressure advection term fvm::div(phid, p)"))
                sig_test["fvSolution.SIMPLE.transonic"] = "yes"
            if consistent_val not in ("yes", "true", "on") and ("system/fvSolution", "SIMPLE.consistent") not in locked_foam:
                c_op_kind = "set_entry" if "fvSolution.SIMPLE.consistent" in snap else "add_entry"
                t_ops.append(PatchOp(op=c_op_kind, file="system/fvSolution", key_path="SIMPLE.consistent", value="yes", rationale="Enable SIMPLEC consistent velocity correction alongside transonic pressure coupling"))
                sig_test["fvSolution.SIMPLE.consistent"] = "yes"
            p_solver = str(snap.get("fvSolution.solvers.p.solver", ""))
            if p_solver == "GAMG" and snap.get("fvSolution.solvers.p.smoother") != "DILU" and ("system/fvSolution", "solvers.p.smoother") not in locked_foam:
                s_kind = "set_entry" if "fvSolution.solvers.p.smoother" in snap else "add_entry"
                t_ops.append(PatchOp(op=s_kind, file="system/fvSolution", key_path="solvers.p.smoother", value="DILU", rationale="Use asymmetric DILU smoother with transonic pressure matrix"))
                sig_test["fvSolution.solvers.p.smoother"] = "DILU"
            elif p_solver == "PCG" and ("system/fvSolution", "solvers.p.solver") not in locked_foam:
                t_ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path="solvers.p.solver", value="PBiCGStab", rationale="Switch symmetric PCG to asymmetric PBiCGStab for transonic pressure matrix"))
                t_ops.append(PatchOp(op="add_entry", file="system/fvSolution", key_path="solvers.p.preconditioner", value="DILU", rationale="Pair PBiCGStab with DILU preconditioner"))
                sig_test["fvSolution.solvers.p.solver"] = "PBiCGStab"
            for rkp, target_r in (
                ("relaxationFactors.fields.p", nd.relax_max),
                ("relaxationFactors.equations.p", nd.relax_max),
                ("relaxationFactors.equations.U", min(nd.relax_max, 0.9)),
                ("relaxationFactors.equations.h", min(nd.relax_max, 0.9)),
            ):
                if ("system/fvSolution", rkp) in locked_foam:
                    continue
                cur_rv = snap.get(f"fvSolution.{rkp}")
                if cur_rv is None or float(cur_rv) < target_r - 1e-4:
                    rk_op = "set_entry" if cur_rv is not None else "add_entry"
                    rv = round(float(target_r), 4)
                    t_ops.append(PatchOp(op=rk_op, file="system/fvSolution", key_path=rkp, value=f"{rv:.4g}", rationale=f"Apply standard compressible SIMPLEC relaxation {rkp}={rv:.4g}"))
                    sig_test[f"fvSolution.{rkp}"] = rv
            cur_rho_rel = snap.get("fvSolution.relaxationFactors.fields.rho")
            if isinstance(cur_rho_rel, (int, float)) and cur_rho_rel < 0.5 and ("system/fvSolution", "relaxationFactors.fields.rho") not in locked_foam:
                nxt_rho = round(min(nd.relax_max, 0.9), 4)
                t_ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path="relaxationFactors.fields.rho", value=f"{nxt_rho:.4g}", rationale="Release over-damped density under-relaxation factor for compressible SIMPLEC"))
                sig_test["fvSolution.relaxationFactors.fields.rho"] = nxt_rho
            if t_ops and _config_signature(sig_test) not in tried_sigs:
                ops.extend(t_ops)

        if not ops and contract.is_adjustable("control.steadyEndTime"):
            cur_end = snap.get("controlDict.endTime") or contract.end_time
            nxt_end = min(float(nd.steady_endtime_max), cur_end * 2.0)
            if nxt_end > cur_end:
                sig_test = dict(snap)
                sig_test["controlDict.endTime"] = float(int(nxt_end))
                if _config_signature(sig_test) not in tried_sigs:
                    ops.append(PatchOp(op="set_entry", file="system/controlDict", key_path="endTime", value=f"{int(nxt_end)}", rationale="Extend steady SIMPLE pseudo-time cap to drive steady budgets to convergence"))

        # If steadyEndTime is locked (e.g. Track A1) or already at/tried max cap, try under-relaxation tuning
        if not ops and any(k in audit.J_trig for k in ("mass_open", "steady_momentum_budget", "steady_energy_budget")):
            relax_keys = [
                kp for kp in (
                    "relaxationFactors.fields.p",
                    "relaxationFactors.fields.rho",
                    "relaxationFactors.equations.U",
                    "relaxationFactors.equations.h",
                    "relaxationFactors.equations.e",
                )
                if f"fvSolution.{kp}" in snap and ("system/fvSolution", kp) not in locked_foam
            ]
            for scale, label in ((0.7, "damp"), (1.25, "accelerate"), (0.5, "stronger-damp")):
                cand_ops: list[PatchOp] = []
                sig_test = dict(snap)
                for kp in relax_keys:
                    cur_r = float(snap[f"fvSolution.{kp}"])
                    nxt_r = round(min(nd.relax_max, max(nd.relax_min, cur_r * scale)), 4)
                    if abs(nxt_r - cur_r) > 1e-4:
                        sig_test[f"fvSolution.{kp}"] = nxt_r
                        cand_ops.append(PatchOp(op="set_entry", file="system/fvSolution", key_path=kp, value=f"{nxt_r:.4g}", rationale=f"Adjust {kp} ({label}) to improve unconverged steady SIMPLE balance"))
                if cand_ops and _config_signature(sig_test) not in tried_sigs:
                    ops.extend(cand_ops)
                    break

        if not ops and not contract.is_adjustable("control.steadyEndTime"):
            cur_end = snap.get("controlDict.endTime") or contract.end_time
            amends.append(
                AmendRequest(
                    case_id=contract.case_id,
                    contract_digest=contract.sha256,
                    locked_field="control.steadyEndTime",
                    current_value=cur_end,
                    reason=(
                        f"Steady SIMPLE did not converge and triggered {sorted(audit.J_trig.keys())}, "
                        "but control.endTime is EXPLICIT (frozen in x_fix) and no untried relaxation adjustment remains."
                    ),
                    suggested_action="Authorize unlocking control.steadyEndTime into x_adj to allow more SIMPLE iterations.",
                    suggested_interval=f"[{int(cur_end)}, {int(cur_end * th.steady_endtime_max_factor)}]",
                )
            )
            return None, amends

    if not ops:
        return None, amends
    return PatchProposal(diagnosis="Deterministic mechanism-matched fallback tuning", ops=tuple(ops)), amends


def _config_signature(snap: dict[str, Any]) -> str:
    norm = {k: round(float(v), 12) if isinstance(v, (int, float)) else v for k, v in sorted(snap.items())}
    return json.dumps(norm, sort_keys=True, separators=(",", ":"))


def _audit_to_log_record(
    run_id: str,
    contract: PSCContract,
    audit: CandidateAudit,
    *,
    is_selected: bool,
    action: dict[str, Any] | None = None,
    accepted: bool | None = None,
    reject_reason: str = "",
    lex_ratio: float | None = None,
) -> L2AuditRecord:
    c = audit.cons_data
    t = audit.traj_stats
    sb = c.get("steady_budget") or {}
    return L2AuditRecord(
        run_id=run_id,
        case_id=contract.case_id,
        trial_idx=audit.trial_idx,
        is_selected_terminal=is_selected,
        param_config=audit.param_config,
        checks=[ck.to_dict() for ck in audit.checks],
        conservation_law=contract.output_spec.conservation_law,
        eps_mass_open=c.get("eps_mass_open"),
        eps_mass_closed=c.get("eps_mass_closed"),
        eps_mass_transient=c.get("eps_mass_transient"),
        eps_alpha_vol=c.get("eps_alpha_vol"),
        eps_sw_vol=c.get("eps_sw_vol"),
        max_species_sum_err=c.get("max_species_sum_err"),
        alpha_min=c.get("alpha_min"),
        alpha_max=c.get("alpha_max"),
        T_min=c.get("T_min"),
        rho_min=c.get("rho_min"),
        V_cell_min=c.get("V_cell_min"),
        co_peak_all=t.co_peak_all,
        co_peak_first_step=t.co_peak_first_step,
        co_peak_after_step1=t.co_peak_after_step1,
        alpha_co_peak=t.alpha_co_peak,
        co_limit=contract.output_spec.courant_limit,
        p_res_final_peak=t.p_res_final_peak,
        p_res_final_median=t.p_res_final_median,
        p_res_terminal=t.p_res_terminal,
        steady_simple_converged=t.simple_converged if contract.time_regime == "steady" else None,
        steady_limiter_active=t.limiter_active if contract.time_regime == "steady" else None,
        steady_mom_face=sb.get("momentum_face_res"),
        steady_mom_op=sb.get("momentum_op_res"),
        steady_eng_face=sb.get("energy_face_res"),
        steady_eng_op=sb.get("energy_op_res"),
        B_hard=sorted(audit.B_hard),
        W_set=sorted(audit.W_set),
        J_trig=sorted(audit.J_trig.keys()),
        max_exceedance_ratio=round(audit.max_exceedance_ratio, 6),
        l2_action_taken=action or {},
        promotion_accepted=accepted,
        promotion_reject_reason=reject_reason,
        lex_progress_ratio=round(lex_ratio, 6) if lex_ratio is not None else None,
        case_verdict=audit.case_verdict,
        trajectory_csv=audit.trajectory_csv,
    )


def run_l2_loop(
    *,
    run_id: str,
    initial_case_dir: Path,
    initial_l1: L1Result,
    contract_json_path: Path,
    contract: PSCContract,
    config: AppConfig,
    runner: OpenFOAMRunner,
    llm: GeminiClient | None,
    rag: ZeroLeakageRAG | None,
    store: ExperimentLogStore,
    budget: BudgetState,
    prep_commands: tuple[tuple[str, ...], ...] = (),
    enable_tuning: bool = True,
) -> L2Result:
    """Execute Loop 2 (fixed Algorithm 3) with fresh-workspace reruns and lexicographic promotion."""
    assert initial_l1.terminal_time_dir is not None and initial_l1.terminal_time is not None
    t0 = time.perf_counter()
    traj_dir = initial_case_dir.parent / "trajectories"
    cur_audit = run_deterministic_audit(
        trial_idx=0,
        case_dir=initial_case_dir,
        terminal_time_dir=initial_l1.terminal_time_dir,
        terminal_time=initial_l1.terminal_time,
        solver_log_path=Path(initial_l1.solver_log_path),
        checkmesh=initial_l1.checkmesh_report,
        contract=contract,
        config=config,
        runner=runner,
        trajectory_csv_out=traj_dir / "trial_0.csv",
    )
    res = L2Result(
        selected_case_dir=initial_case_dir,
        selected_time_dir=initial_l1.terminal_time_dir,
        selected_time=initial_l1.terminal_time,
        selected_audit=cur_audit,
        final_verdict=cur_audit.case_verdict,
        verdict_reasons=list(cur_audit.verdict_reasons),
        time_audit_s=time.perf_counter() - t0,
    )

    tried_history: list[dict[str, Any]] = [cur_audit.param_config]
    tried_sigs: set[str] = {_config_signature(cur_audit.param_config)}
    audit_records: list[tuple[CandidateAudit, dict[str, Any], bool | None, str, float | None]] = [
        (cur_audit, {}, None, "", None)
    ]

    trial_num = 0
    while (
        enable_tuning
        and not cur_audit.B_hard
        and bool(cur_audit.J_trig)
        and budget.l2_trials_remaining > 0
        and budget.pde_remaining > 0
        and budget.remaining_wall_s > 10.0
    ):
        # First check if all triggered metrics are blocked by x_fix EXPLICIT locks
        fb_proposal, amends = _build_deterministic_fallback_ops(cur_audit, contract, config, tried_sigs)
        if amends and fb_proposal is None:
            res.amend_requests.extend(amends)
            break

        chosen_proposal: PatchProposal | None = None
        action_source = "rule"
        staged_files: dict[str, str] = {}

        if llm is not None:
            try:
                audit_summary = {
                    "trial_idx": cur_audit.trial_idx,
                    "param_config": cur_audit.param_config,
                    "J_trig": cur_audit.J_trig,
                    "W_set": sorted(cur_audit.W_set),
                    "co_peak_all": cur_audit.traj_stats.co_peak_all,
                    "co_peak_first_step": cur_audit.traj_stats.co_peak_first_step,
                    "co_peak_after_step1": cur_audit.traj_stats.co_peak_after_step1,
                    "p_res_final_peak": cur_audit.traj_stats.p_res_final_peak,
                    "eps_mass_open": cur_audit.cons_data.get("eps_mass_open"),
                    "eps_mass_closed": cur_audit.cons_data.get("eps_mass_closed"),
                    "steady_simple_converged": cur_audit.traj_stats.simple_converged if contract.time_regime == "steady" else None,
                    "steady_limiter_active": cur_audit.traj_stats.limiter_active if contract.time_regime == "steady" else None,
                    "steady_budget": cur_audit.cons_data.get("steady_budget"),
                    "alpha_min": cur_audit.cons_data.get("alpha_min"),
                    "alpha_max": cur_audit.cons_data.get("alpha_max"),
                }
                llm_resp = llm.generate_json(
                    run_id=run_id,
                    case_id=contract.case_id,
                    phase="l2_tune",
                    system_prompt=L2_TUNE_SYSTEM_PROMPT,
                    user_prompt=build_l2_tune_user_prompt(
                        contract.prompt_summary_for_llm(), audit_summary, tried_history
                    ),
                )
                res.n_llm_calls += 1
                res.tokens_in += llm_resp.tokens_in
                res.tokens_out += llm_resp.tokens_out
                res.tokens_reasoning += llm_resp.tokens_reasoning
                res.cost_usd += llm_resp.cost_usd
                res.time_llm_s += llm_resp.latency_ms / 1000.0
                rec = llm_resp.record
                if llm_resp.json_schema_valid and isinstance(llm_resp.parsed_json, dict):
                    prop = PatchProposal.model_validate(llm_resp.parsed_json)
                    chk, sf, _st = validate_and_stage_patch(
                        case_dir=res.selected_case_dir,
                        proposal=prop,
                        contract=contract,
                        allowed_tools=config.openfoam.allowed_tools,
                        phase="l2",
                    )
                    if chk.allowed:
                        chosen_proposal = prop
                        staged_files = sf
                        action_source = "llm"
                        rec.proposal_status = "accepted"
                    else:
                        if chk.rejection_reason == "no_op":
                            res.n_noop_blocked += 1
                            rec.proposal_status = "no_op"
                        elif chk.is_unauthorized_attempt:
                            res.n_unauthorized_blocked += 1
                            rec.proposal_status = "unauthorized_blocked"
                        else:
                            rec.proposal_status = chk.rejection_reason
                else:
                    rec.proposal_status = "invalid_json"
                store.append("llm_calls", rec)
            except (LLMCallError, Exception):
                pass

        if chosen_proposal is None and fb_proposal is not None:
            chk, sf, _st = validate_and_stage_patch(
                case_dir=res.selected_case_dir,
                proposal=fb_proposal,
                contract=contract,
                allowed_tools=config.openfoam.allowed_tools,
                phase="l2",
            )
            if chk.allowed:
                chosen_proposal = fb_proposal
                staged_files = sf
                action_source = "deterministic_fallback"

        if chosen_proposal is None or not staged_files:
            break

        # Copy current best case into a FRESH isolated workspace (zero-time rerun!)
        trial_num += 1
        trial_dir = initial_case_dir.parent / f"l2_trial_{trial_num}"
        if trial_dir.exists():
            shutil.rmtree(trial_dir)
        trial_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("0", "constant", "system"):
            src_sub = res.selected_case_dir / sub
            if src_sub.is_dir():
                shutil.copytree(src_sub, trial_dir / sub, ignore=shutil.ignore_patterns("polyMesh"))
        apply_staged_files(trial_dir, staged_files)

        new_snap = extract_param_snapshot(trial_dir)
        new_sig = _config_signature(new_snap)
        if new_sig in tried_sigs:
            # Avoid duplicate parameter trial
            shutil.rmtree(trial_dir, ignore_errors=True)
            if action_source == "llm" and fb_proposal is not None:
                # Retry once with fallback if LLM duplicated a prior config
                chk, sf, _st = validate_and_stage_patch(
                    case_dir=res.selected_case_dir,
                    proposal=fb_proposal,
                    contract=contract,
                    allowed_tools=config.openfoam.allowed_tools,
                    phase="l2",
                )
                if not chk.allowed:
                    break
                trial_dir.mkdir(parents=True, exist_ok=True)
                for sub in ("0", "constant", "system"):
                    src_sub = res.selected_case_dir / sub
                    if src_sub.is_dir():
                        shutil.copytree(src_sub, trial_dir / sub, ignore=shutil.ignore_patterns("polyMesh"))
                apply_staged_files(trial_dir, sf)
                new_snap = extract_param_snapshot(trial_dir)
                new_sig = _config_signature(new_snap)
                if new_sig in tried_sigs:
                    shutil.rmtree(trial_dir, ignore_errors=True)
                    break
                chosen_proposal = fb_proposal
                action_source = "deterministic_fallback"
            else:
                break

        tried_sigs.add(new_sig)
        tried_history.append(new_snap)
        budget.l2_trials_remaining -= 1
        budget.l2_trials_used += 1
        res.n_trials += 1

        action_meta = {
            "source": action_source,
            "diagnosis": chosen_proposal.diagnosis,
            "ops": [op.model_dump(mode="json") for op in chosen_proposal.ops],
        }

        # Complete L1 admission & PDE solve from t=0 inside fresh directory
        trial_l1 = run_l1_loop(
            run_id=run_id,
            case_dir=trial_dir,
            contract_json_path=contract_json_path,
            contract=contract,
            config=config,
            runner=runner,
            llm=None,  # L2 trial must pass cleanly without extra untrusted rewrites
            rag=rag,
            store=store,
            budget=budget,
            prep_commands=prep_commands,
        )
        res.time_pde_s += trial_l1.time_pde_s
        res.time_mesh_s += trial_l1.time_mesh_s
        res.time_checkmesh_s += trial_l1.time_checkmesh_s

        if not trial_l1.ok or trial_l1.terminal_time_dir is None or trial_l1.terminal_time is None:
            # Trial failed in L1 -> reject promotion, keep x_old intact
            failed_audit = CandidateAudit(
                trial_idx=trial_num,
                case_dir=trial_dir,
                terminal_time_dir="",
                terminal_time=0.0,
                param_config=new_snap,
                checks=[DualAxisCheck("trial_l1_validity", "BLOCK", "VERIFIED", note=trial_l1.error_summary[:300])],
                B_hard={"trial_l1_validity"},
                W_set=set(),
                J_trig={},
                max_exceedance_ratio=float("inf"),
                case_verdict="BLOCK",
                cons_data={},
                traj_stats=TrajectoryStats(),
            )
            audit_records.append((failed_audit, action_meta, False, "trial_l1_failed", None))
            continue

        ta = time.perf_counter()
        new_audit = run_deterministic_audit(
            trial_idx=trial_num,
            case_dir=trial_dir,
            terminal_time_dir=trial_l1.terminal_time_dir,
            terminal_time=trial_l1.terminal_time,
            solver_log_path=Path(trial_l1.solver_log_path),
            checkmesh=trial_l1.checkmesh_report,
            contract=contract,
            config=config,
            runner=runner,
            trajectory_csv_out=traj_dir / f"trial_{trial_num}.csv",
        )
        res.time_audit_s += time.perf_counter() - ta

        accepted, reason, lex_ratio = evaluate_lexicographic_promotion(
            cur_audit, new_audit, gamma=config.thresholds.promotion_gamma
        )
        audit_records.append((new_audit, action_meta, accepted, reason, lex_ratio))
        if accepted:
            cur_audit = new_audit
            res.selected_case_dir = trial_dir
            res.selected_time_dir = trial_l1.terminal_time_dir
            res.selected_time = trial_l1.terminal_time
            res.selected_audit = new_audit
            res.n_promotions += 1

    # Fixed Algorithm 3 termination: ONLY escalate unresolved J_trig to BLOCK if we actually tried/lacked B_hard
    final_checks = list(cur_audit.checks)
    if not cur_audit.B_hard and cur_audit.J_trig:
        upgraded: list[DualAxisCheck] = []
        for ck in final_checks:
            if ck.check_id in cur_audit.J_trig:
                # For steady SIMPLE unconverged, keep WARN if pseudo-time cap reached with valid 3-conservation
                new_sev = "WARN" if ck.check_id == "steady_simple_convergence" else "BLOCK"
                upgraded.append(
                    DualAxisCheck(
                        check_id=ck.check_id,
                        severity=new_sev,
                        evidence="VERIFIED",
                        measured=ck.measured,
                        threshold=ck.threshold,
                        unit=ck.unit,
                        tunable=ck.tunable,
                        exceedance_ratio=ck.exceedance_ratio,
                        note=f"{ck.note} [unresolved after L2]",
                    )
                )
            else:
                upgraded.append(ck)
        cur_audit.checks = upgraded

    v_final, reasons_final = aggregate_verdict(cur_audit.checks)
    cur_audit.case_verdict = v_final
    cur_audit.verdict_reasons = reasons_final
    res.final_verdict = v_final
    res.verdict_reasons = reasons_final

    # Emit Table E audit log rows
    for aud, act, acc, rej, lrat in audit_records:
        store.append(
            "l2_audits",
            _audit_to_log_record(
                run_id,
                contract,
                aud,
                is_selected=(aud.trial_idx == cur_audit.trial_idx),
                action=act,
                accepted=acc,
                reject_reason=rej,
                lex_ratio=lrat,
            ),
        )
    return res
