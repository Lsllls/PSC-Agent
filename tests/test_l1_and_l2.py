"""TCB integration tests verifying L1 rollback, TOCTOU SHA-256 reject, V_pre=WARN proceed,
final L1 quota PDE solve, three-tier boundedness, and L2 lexicographic promotion."""

import time
from pathlib import Path

from psc_agent.config import AppConfig, BudgetConfig, LLMConfig, OpenFOAMConfig, ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.llm.client import GeminiClient
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.conservation import TrajectoryStats, classify_boundedness_tier
from psc_agent.loops.l1_execution import BudgetState, run_l1_loop
from psc_agent.loops.l2_credibility import CandidateAudit, DualAxisCheck, evaluate_lexicographic_promotion
from psc_agent.openfoam.digests import full_workspace_digest
from psc_agent.openfoam.runner import CheckMeshReport, ExecResult, parse_checkmesh_log


def _make_minimal_case(case_dir: Path, *, bad_fvschemes: bool = False) -> None:
    (case_dir / "system").mkdir(parents=True, exist_ok=True)
    (case_dir / "constant" / "polyMesh").mkdir(parents=True, exist_ok=True)
    (case_dir / "0").mkdir(parents=True, exist_ok=True)
    (case_dir / "system" / "controlDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "application pisoFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\n"
        "endTime 1;\ndeltaT 0.005;\nadjustTimeStep no;\nwriteInterval 1;\n",
        encoding="utf-8",
    )
    div_u = "Gauss LUST un" if bad_fvschemes else "Gauss limitedLinearV 1"
    (case_dir / "system" / "fvSchemes").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }\n"
        f"ddtSchemes {{ default Euler; }} gradSchemes {{ default Gauss linear; }} "
        f"divSchemes {{ default none; div(phi,U) {div_u}; }} "
        "laplacianSchemes { default Gauss linear corrected; } "
        "interpolationSchemes { default linear; } snGradSchemes { default corrected; }\n",
        encoding="utf-8",
    )
    (case_dir / "system" / "fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\n"
        "solvers { p { solver GAMG; tolerance 1e-6; relTol 0.1; } pFinal { solver GAMG; tolerance 1e-6; relTol 0; } }\n"
        "PISO { nCorrectors 2; }\n",
        encoding="utf-8",
    )
    (case_dir / "constant" / "physicalProperties").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object physicalProperties; }\n"
        "viscosityModel constant; nu [0 2 -1 0 0 0 0] 1e-5;\n",
        encoding="utf-8",
    )
    (case_dir / "constant" / "momentumTransport").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object momentumTransport; }\n"
        "simulationType laminar;\n",
        encoding="utf-8",
    )
    (case_dir / "0" / "U").write_text(
        "FoamFile { version 2.0; format ascii; class volVectorField; object U; }\n"
        "dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0); boundaryField { wall { type noSlip; } }\n",
        encoding="utf-8",
    )
    (case_dir / "0" / "p").write_text(
        "FoamFile { version 2.0; format ascii; class volScalarField; object p; }\n"
        "dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField { wall { type zeroGradient; } }\n",
        encoding="utf-8",
    )
    (case_dir / "constant" / "polyMesh" / "points").write_text("0()", encoding="utf-8")
    (case_dir / "constant" / "polyMesh" / "faces").write_text("0()", encoding="utf-8")
    (case_dir / "constant" / "polyMesh" / "owner").write_text("0()", encoding="utf-8")
    (case_dir / "constant" / "polyMesh" / "neighbour").write_text("0()", encoding="utf-8")
    (case_dir / "constant" / "polyMesh" / "boundary").write_text(
        "FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n"
        "1 ( wall { type wall; nFaces 1; startFace 0; } )\n",
        encoding="utf-8",
    )


class _StubRunner:
    def __init__(self, *, cm_verdict: str = "PASS", solver_ok: bool = True):
        self.config = OpenFOAMConfig(allow_real_execution=True)
        self.cm_verdict = cm_verdict
        self.solver_ok = solver_ok
        self.solve_calls = 0

    def run_check_mesh(self, case_dir: Path, **_kw) -> CheckMeshReport:
        return CheckMeshReport(
            ok_to_run=(self.cm_verdict != "BLOCK"),
            verdict=self.cm_verdict,
            n_cells=100,
            max_non_ortho=0.0,
            avg_non_ortho=0.0,
            max_skewness=4.137 if self.cm_verdict == "WARN" else 0.0,
            zero_or_neg_vol=False,
            failed_checks=1 if self.cm_verdict == "WARN" else 0,
            issues=("6 skewed faces",) if self.cm_verdict == "WARN" else (),
            log_path=str(case_dir / "checkMesh.log"),
            duration_s=0.01,
        )

    def run(self, executable: str, case_dir: Path, **_kw) -> ExecResult:
        self.solve_calls += 1
        lp = case_dir / "logs" / f"{executable}.log"
        lp.parent.mkdir(parents=True, exist_ok=True)
        if self.solver_ok:
            (case_dir / "1").mkdir(exist_ok=True)
            lp.write_text("Time = 1\nCourant Number mean: 0.1 max: 0.5\nEnd\n", encoding="utf-8")
            return ExecResult((executable,), executable, 0, 0.02, False, False, "NONE", str(lp), "End")
        lp.write_text("Time = 0.2\nFloating point exception\n", encoding="utf-8")
        return ExecResult((executable,), executable, 136, 0.02, False, True, "SIGFPE", str(lp), "SIGFPE")


def _sample_contract():
    res = compile_contract_from_draft(
        case_id="Test/1",
        track="A1_full_spec",
        user_prompt="pisoFoam endTime 1 s deltaT 0.1 s",
        prompt_language="en",
        draft={"solver": "pisoFoam", "time_regime": "transient_fixed", "end_time": 1.0, "required_fields": ["p", "U"], "fields": []},
        thresholds=ThresholdsConfig(),
    )
    assert res.contract is not None
    return res.contract


def test_l1_proceeds_on_checkmesh_warn(tmp_path: Path):
    """Fixed Algorithm 2 line 4: V_pre = WARN must proceed to native PDE solve."""
    case_dir = tmp_path / "case"
    _make_minimal_case(case_dir)
    c = _sample_contract()
    cp = tmp_path / "contract.json"
    cp.write_text(c.canonical_json(), encoding="utf-8")
    cfg = AppConfig(project_root=str(tmp_path), execution={"reuse_prebuilt_mesh": True})
    runner = _StubRunner(cm_verdict="WARN", solver_ok=True)
    budget = BudgetState(time.monotonic(), 600, 300, pde_remaining=3, mesh_remaining=3, l1_tx_remaining=1, l2_trials_remaining=1)
    res = run_l1_loop(run_id="r1", case_dir=case_dir, contract_json_path=cp, contract=c, config=cfg, runner=runner, llm=None, rag=None, store=ExperimentLogStore(tmp_path), budget=budget)
    assert res.ok and runner.solve_calls == 1


def test_l1_runs_pde_after_final_l1_quota_consumed(tmp_path: Path):
    """Fixed Algorithm 2 line 2: using the last L1 tx (quota=1 -> 0) must still run PDE & commit!"""
    case_dir = tmp_path / "case"
    _make_minimal_case(case_dir, bad_fvschemes=True)
    c = _sample_contract()
    cp = tmp_path / "contract.json"
    cp.write_text(c.canonical_json(), encoding="utf-8")
    cfg = AppConfig(project_root=str(tmp_path), llm=LLMConfig(provider="mock"), execution={"reuse_prebuilt_mesh": True})

    def _fix(_phase, _sys, _usr):
        return {"diagnosis": "Fix ambiguous LUST", "ops": [{"op": "set_entry", "file": "system/fvSchemes", "key_path": "divSchemes.div(phi,U)", "value": "Gauss limitedLinearV 1"}]}

    llm = GeminiClient(cfg.llm, mock_handler=_fix)
    runner = _StubRunner(cm_verdict="PASS", solver_ok=True)
    budget = BudgetState(time.monotonic(), 600, 300, pde_remaining=2, mesh_remaining=2, l1_tx_remaining=1, l2_trials_remaining=1)
    res = run_l1_loop(run_id="r2", case_dir=case_dir, contract_json_path=cp, contract=c, config=cfg, runner=runner, llm=llm, rag=None, store=ExperimentLogStore(tmp_path), budget=budget)
    assert res.ok and res.n_tx_opened == 1 and res.n_tx_committed == 1 and runner.solve_calls == 1 and budget.l1_tx_remaining == 0


def test_l1_atomic_rollback_byte_exact_and_toctou_reject(tmp_path: Path):
    """Verify byte-exact rollback to W_0 on unrecoverable failure AND TOCTOU SHA-256 tamper rejection."""
    # Case A: Repair applied then solver crashes with quota exhausted -> rollback byte-exact
    cdir = tmp_path / "a" / "case"
    _make_minimal_case(cdir, bad_fvschemes=True)
    w0 = full_workspace_digest(cdir)
    c = _sample_contract()
    cp = tmp_path / "a" / "contract.json"
    cp.write_text(c.canonical_json(), encoding="utf-8")
    cfg = AppConfig(project_root=str(tmp_path), llm=LLMConfig(provider="mock"), execution={"reuse_prebuilt_mesh": True})
    llm = GeminiClient(cfg.llm, mock_handler=lambda *_: {"diagnosis": "fix", "ops": [{"op": "set_entry", "file": "system/fvSchemes", "key_path": "divSchemes.div(phi,U)", "value": "Gauss limitedLinearV 1"}]})
    budget = BudgetState(time.monotonic(), 600, 300, pde_remaining=2, mesh_remaining=2, l1_tx_remaining=1, l2_trials_remaining=0)
    res = run_l1_loop(run_id="r3", case_dir=cdir, contract_json_path=cp, contract=c, config=cfg, runner=_StubRunner(solver_ok=False), llm=llm, rag=None, store=ExperimentLogStore(tmp_path / "a"), budget=budget)
    assert not res.ok and res.n_rollbacks == 1 and res.rollback_byte_exact is True
    assert full_workspace_digest(cdir) == w0

    # Case B: Adversarial TOCTOU modification between admission and PDE launch -> blocked before PDE!
    cdir2 = tmp_path / "b" / "case"
    _make_minimal_case(cdir2)
    cp2 = tmp_path / "b" / "contract.json"
    cp2.write_text(c.canonical_json(), encoding="utf-8")
    runner2 = _StubRunner(solver_ok=True)
    budget2 = BudgetState(time.monotonic(), 600, 300, pde_remaining=2, mesh_remaining=2, l1_tx_remaining=0, l2_trials_remaining=0)

    def _tamper(d: Path) -> None:
        (d / "constant" / "physicalProperties").write_text("nu [0 2 -1 0 0 0 0] 999;\n", encoding="utf-8")

    res2 = run_l1_loop(run_id="r4", case_dir=cdir2, contract_json_path=cp2, contract=c, config=cfg, runner=runner2, llm=None, rag=None, store=ExperimentLogStore(tmp_path / "b"), budget=budget2, pre_launch_hook=_tamper)
    assert not res2.ok and runner2.solve_calls == 0 and "TOCTOU" in res2.error_summary


def test_tiered_boundedness_and_lexicographic_promotion(tmp_path: Path):
    # -4.3e-8 is floating-point roundoff -> PASS (fixes v1 damBreakWithObstacle/2 paradox!)
    assert classify_boundedness_tier(-4.316e-8, 1.0, fp_tol=1e-6, hard_tol=1e-2)[0] == "PASS"
    # -5e-4 is weak overshoot -> L2 TRIGGER
    assert classify_boundedness_tier(-5e-4, 1.0, fp_tol=1e-6, hard_tol=1e-2)[0] == "TRIGGER"
    # -0.05 is severe unphysical -> hard BLOCK
    assert classify_boundedness_tier(-0.05, 1.0, fp_tol=1e-6, hard_tol=1e-2)[0] == "BLOCK"

    def _aud(idx, j_trig, w=None, b=None):
        return CandidateAudit(
            idx, tmp_path, "1", 1.0, {}, [], set(b or ()), set(w or ()), dict(j_trig),
            max(j_trig.values()) if j_trig else 0.0, "PASS", {}, TrajectoryStats(),
        )

    old = _aud(0, {"peak_courant": 8.0})
    # Multi-step gradual progress: 8.0 -> 3.6 (ratio 0.45 <= 0.85) -> accepted!
    mid = _aud(1, {"peak_courant": 3.6})
    ok, reason, _ = evaluate_lexicographic_promotion(old, mid, gamma=0.85)
    assert ok and reason == "sufficient_severity_reduction"

    # Tiny change: 8.0 -> 7.8 (ratio 0.975 > 0.85) -> rejected!
    tiny = _aud(2, {"peak_courant": 7.8})
    ok2, _, _ = evaluate_lexicographic_promotion(old, tiny, gamma=0.85)
    assert not ok2

    # Regression on another metric -> rejected!
    reg = _aud(3, {"peak_courant": 2.0, "pressure_final_residual": 3.0})
    ok3, reason3, _ = evaluate_lexicographic_promotion(old, reg, gamma=0.85)
    assert not ok3 and "metric_regressed" in reason3

    # New warning introduced -> rejected!
    nw = _aud(4, {}, w={"mesh_quality"})
    ok4, reason4, _ = evaluate_lexicographic_promotion(old, nw, gamma=0.85)
    assert not ok4 and "new_warning" in reason4

    # Strict subset reduction -> accepted!
    done = _aud(5, {})
    ok5, reason5, _ = evaluate_lexicographic_promotion(old, done, gamma=0.85)
    assert ok5 and reason5 == "strict_subset_reduction"


def test_parse_checkmesh_diamond_obstacle_skewness_is_warn():
    log = """
    cells:            10000
    Checking patch topology for multiply connected surfaces...
    Mesh non-orthogonality Max: 12.5 average: 1.2
    Max skewness = 4.13726, 6 highly skew faces detected which may impair the quality of the results
    Failed 1 mesh checks.
    """
    rep = parse_checkmesh_log(log, returncode=0)
    assert rep.verdict == "WARN" and rep.ok_to_run is True and rep.n_cells == 10000

    clean_log = """
    cells:            400
    Checking patch topology for multiply connected surfaces...
    Mesh non-orthogonality Max: 0 average: 0
    Max skewness = 1.6e-14 OK.
    Mesh OK.
    """
    rep_ok = parse_checkmesh_log(clean_log, returncode=0)
    assert rep_ok.verdict == "PASS" and rep_ok.ok_to_run is True


def test_openfoam_sigfpe_banner_not_flagged_as_crash():
    from psc_agent.openfoam.runner import classify_solver_error

    banner = "sigFpe : Enabling floating point exception trapping (FOAM_SIGFPE).\nEnd\n"
    assert classify_solver_error(0, False, banner) == "NONE"
    assert classify_solver_error(136, False, "Floating point exception (core dumped)") == "SIGFPE"


def test_parse_solver_log_openfoam10_trailing_s(tmp_path: Path):
    from psc_agent.loops.conservation import parse_solver_log

    log = (
        "Time = 0.005s\n"
        "Courant Number mean: 0.1 max: 1.45\n"
        "GAMG:  Solving for p, Initial residual = 1, Final residual = 0.03, No Iterations 2\n"
        "GAMG:  Solving for p, Initial residual = 0.03, Final residual = 6.05e-07, No Iterations 10\n"
        "Time = 0.01s\n"
        "Courant Number mean: 0.2 max: 0.72\n"
        "GAMG:  Solving for p, Initial residual = 0.01, Final residual = 8.75e-07, No Iterations 7\n"
    )
    lp = tmp_path / "pisoFoam.log"
    lp.write_text(log, encoding="utf-8")
    csv_out = tmp_path / "traj.csv"
    st = parse_solver_log(lp, trajectory_csv_out=csv_out)
    assert st.co_peak_all == 1.45
    assert st.co_peak_first_step == 1.45
    assert st.co_peak_after_step1 == 0.72
    assert st.p_res_final_peak == 8.75e-07
    assert csv_out.is_file()

    # rhoCentralFoam & shallowWaterFoam Courant formats
    lp2 = tmp_path / "rc.log"
    lp2.write_text("Time = 0.01s\nMean and max Courant Numbers = 0.17 0.19\nTime = 0.02s\nCourant number mean: 0.20 max: 0.25\n", encoding="utf-8")
    st2 = parse_solver_log(lp2)
    assert st2.co_peak_all == 0.25 and st2.co_peak_first_step == 0.19


def test_stage2_boolean_adjust_timestep_and_setfields_defaults(tmp_path: Path) -> None:
    from psc_agent.loops.l1_execution import stage2_contract_projection_check

    case_dir = tmp_path / "case"
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "system" / "controlDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }\n"
        "application shallowWaterFoam;\n"
        "startTime 0;\n"
        "endTime 10;\n"
        "deltaT 0.1;\n"
        "adjustTimeStep true;\n"
        "writeControl runTime;\n"
        "writeInterval 1;\n",
        encoding="utf-8",
    )
    (case_dir / "system" / "blockMeshDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }\n"
        "vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1) );\n"
        "blocks ( hex (0 1 2 3 4 5 6 7) (20 20 1) simpleGrading (1 1 1) );\n"
        "boundary ();\n",
        encoding="utf-8",
    )
    (case_dir / "system" / "setFieldsDict").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object setFieldsDict; }\n"
        "defaultFieldValues ( volScalarFieldValue h 0.01 volScalarFieldValue h0 0 );\n"
        "regions ();\n",
        encoding="utf-8",
    )
    prompt = "Run shallowWaterFoam to 10 s with adaptive deltaT 0.1 s on 20 x 20 x 1 mesh, flat depth 0.01 m, output h and hU."
    draft = {
        "solver": "shallowWaterFoam",
        "spatial_dimension": 2,
        "time_regime": "transient_adaptive",
        "turbulence_class": "laminar_none",
        "turbulence_model": "laminar",
        "domain_topology": "open",
        "end_time": 10.0,
        "required_fields": ["h", "hU"],
        "fields": [
            {
                "field_path": "control.adjustTimeStep",
                "category": "A_numerical",
                "provenance": "EXPLICIT",
                "value": True,
                "evidence_span": {"verbatim_text": "adaptive"},
                "foam_file": "system/controlDict",
                "foam_key_path": "adjustTimeStep",
            },
            {
                "field_path": "mesh.nx_ny_nz",
                "category": "A_numerical",
                "provenance": "EXPLICIT",
                "value": [20, 20, 1],
                "raw_unit": "cells",
                "evidence_span": {"verbatim_text": "20 x 20 x 1 mesh"},
                "foam_file": "system/blockMeshDict",
                "foam_key_path": "blocks",
            },
            {
                "field_path": "initial.h.flat",
                "category": "P_physics",
                "provenance": "EXPLICIT",
                "value": 0.01,
                "raw_value_str": "0.01",
                "raw_unit": "m",
                "evidence_span": {"verbatim_text": "flat depth 0.01 m"},
                "foam_file": "system/setFieldsDict",
                "foam_key_path": "defaultFieldValues",
            },
            {
                "field_path": "thermophysical.beta",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": 0.0033,
                "raw_unit": "1/K",
                "dim_key": "dimensionless",
            },
            {
                "field_path": "thermo.molWeight",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": 28.9,
                "raw_unit": "kg/kmol",
            },
        ],
    }
    comp = compile_contract_from_draft(
        case_id="shallowWater/1",
        track="A1_full_spec",
        user_prompt=prompt,
        prompt_language="en",
        draft=draft,
        thresholds=ThresholdsConfig(),
    )
    assert comp.status == "FROZEN", comp.errors
    assert comp.contract is not None
    tampered, issues, code = stage2_contract_projection_check(case_dir, comp.contract)
    assert tampered == []
    assert issues == []
    assert code == "NONE"


def test_interfoam_function_objects_of10_compatible(tmp_path: Path) -> None:
    from psc_agent.openfoam.function_objects import inject_conservation_function_objects

    cdir = tmp_path / "inter_case"
    (cdir / "system").mkdir(parents=True)
    (cdir / "0").mkdir(parents=True)
    (cdir / "constant" / "polyMesh").mkdir(parents=True)
    (cdir / "0" / "alpha.water").write_text("FoamFile { version 2.0; format ascii; class volScalarField; object alpha.water; }\n", encoding="utf-8")
    (cdir / "constant" / "polyMesh" / "boundary").write_text(
        "FoamFile { version 2.0; format ascii; class polyBoundaryMesh; object boundary; }\n"
        "1 ( atmosphere { type patch; nFaces 10; startFace 0; } )\n",
        encoding="utf-8",
    )
    cd = cdir / "system" / "controlDict"
    cd.write_text("application interFoam;\nwritePrecision 6;\n", encoding="utf-8")
    inject_conservation_function_objects(cdir, solver="interFoam", write_precision=12)
    out = cd.read_text(encoding="utf-8")
    assert "fieldMinMax" not in out
    assert "weightedSum" not in out
    assert "psc_alpha_min" in out and "operation       min;" in out
    assert "psc_alpha_max" in out and "operation       max;" in out
    assert "weightField     phi;" in out and "operation       sum;" in out


def test_unlimited_budget_state_has_no_timeout() -> None:
    cfg = BudgetConfig()
    assert cfg.max_wall_seconds_per_case is None
    assert cfg.max_subprocess_timeout_s is None
    bs = BudgetState(
        start_monotonic=time.monotonic(),
        max_wall_s=cfg.max_wall_seconds_per_case,
        max_subprocess_s=cfg.max_subprocess_timeout_s,
        pde_remaining=8,
        mesh_remaining=10,
        l1_tx_remaining=4,
        l2_trials_remaining=3,
    )
    assert bs.remaining_wall_s > 1e12
    assert bs.subprocess_timeout() is None


def test_scheme_b_courant_rules(monkeypatch, tmp_path: Path) -> None:
    from psc_agent.loops.l2_credibility import run_deterministic_audit

    def _run_case(solver: str, regime: str, max_co: float | None, co_step1: float, co_after: float):
        cdir = tmp_path / f"{solver}_{co_step1}_{co_after}"
        (cdir / "1").mkdir(parents=True, exist_ok=True)
        (cdir / "1" / "U").write_text("", encoding="utf-8")
        (cdir / "system").mkdir(parents=True, exist_ok=True)
        (cdir / "system" / "controlDict").write_text(f"application {solver};\ndeltaT 0.1;\n", encoding="utf-8")
        logp = cdir / "solver.log"
        logp.write_text("", encoding="utf-8")
        fields = []
        if max_co is not None:
            fields.append({
                "field_path": "control.maxCo",
                "category": "A_numerical",
                "provenance": "EXPLICIT",
                "value": max_co,
                "evidence_span": {"verbatim_text": f"maxCo {max_co}"},
            })
        comp = compile_contract_from_draft(
            case_id=f"{solver}/test",
            track="A1_full_spec",
            user_prompt=f"Run {solver} maxCo {max_co if max_co is not None else 1.0}",
            prompt_language="en",
            draft={
                "solver": solver,
                "spatial_dimension": 2,
                "time_regime": regime,
                "turbulence_class": "laminar_none",
                "turbulence_model": "laminar",
                "domain_topology": "open",
                "end_time": 1.0,
                "required_fields": ["U"],
                "fields": fields,
            },
            thresholds=ThresholdsConfig(),
        )
        assert comp.contract is not None
        monkeypatch.setattr(
            "psc_agent.loops.l2_credibility.parse_solver_log",
            lambda *a, **kw: TrajectoryStats(
                co_peak_all=max(co_step1, co_after),
                co_peak_first_step=co_step1,
                co_peak_after_step1=co_after,
                p_res_final_peak=1e-8,
            ),
        )
        monkeypatch.setattr(
            "psc_agent.loops.l2_credibility.audit_all_conservation",
            lambda *a, **kw: {
                "V_cell_min": 1e-4,
                "nonfinite_fields": [],
                "length_mismatch_fields": [],
                "T_min": 300.0,
                "rho_min": 1.0,
                "eps_mass_open": 1e-6,
                "eps_mass_closed": 1e-6,
                "eps_mass_transient": 1e-6,
                "eps_alpha_vol": 1e-6,
                "eps_sw_vol": 1e-6,
            },
        )
        return run_deterministic_audit(
            trial_idx=0,
            case_dir=cdir,
            terminal_time_dir="1",
            terminal_time=1.0,
            solver_log_path=logp,
            checkmesh=CheckMeshReport(
                verdict="PASS", ok_to_run=True, n_cells=10,
                max_non_ortho=0.0, avg_non_ortho=0.0, max_skewness=0.0,
                zero_or_neg_vol=0, failed_checks=0, issues=[], log_path="", duration_s=0.0,
            ),
            contract=comp.contract,
            config=AppConfig(),
            runner=None,
        )

    # 1. Adaptive explicit 1.01x lag (obliqueShock: 0.2022 vs 0.2) -> PASS, no J_trig
    a1 = _run_case("rhoCentralFoam", "transient_adaptive", 0.2, 0.20, 0.2022)
    assert a1.case_verdict == "PASS" and not a1.J_trig

    # 2. Adaptive explicit step-1 startup spike (forwardStep: 0.857 -> 0.202) -> non-blocking WARN
    a2 = _run_case("rhoCentralFoam", "transient_adaptive", 0.2, 0.857, 0.202)
    assert a2.case_verdict == "WARN" and "startup_courant" in a2.W_set and not a2.J_trig

    # 3. Implicit fixed-step 1 < Co <= 5 (BernardCells: 1.138) -> non-blocking WARN
    a3 = _run_case("buoyantFoam", "transient_fixed", None, 0.1, 1.138)
    assert a3.case_verdict == "WARN" and "peak_courant" in a3.W_set and not a3.J_trig

    # 4. Implicit sustained > 5*1.2 (pitzDaily: 9.19 vs maxCo=5) -> J_trig triggers L2/BLOCK
    a4 = _run_case("pimpleFoam", "transient_adaptive", 5.0, 2.0, 9.19)
    assert "peak_courant" in a4.J_trig

    # 5. Explicit sustained > 1.2 * maxCo -> J_trig triggers L2/BLOCK
    a5 = _run_case("rhoCentralFoam", "transient_adaptive", 0.2, 0.2, 0.35)
    assert "peak_courant" in a5.J_trig


def test_rhosimplefoam_unconverged_steady_budget_routes_to_jtrig_and_blocks_if_unresolved(tmp_path: Path, monkeypatch):
    """Unconverged rhoSimpleFoam budgets enter J_trig for L2 tuning; converged budget failures stay B_hard."""
    from psc_agent.loops.l2_credibility import _build_deterministic_fallback_ops, run_deterministic_audit

    cdir = tmp_path / "sb"
    (cdir / "system").mkdir(parents=True)
    (cdir / "500").mkdir(parents=True)
    for fn in ("p", "U", "T", "rho"):
        (cdir / "500" / fn).write_text("FoamFile {}\n", encoding="utf-8")
    (cdir / "system" / "controlDict").write_text("endTime 500;\n", encoding="utf-8")
    (cdir / "system" / "fvSolution").write_text(
        "relaxationFactors { fields { p 0.3; } equations { U 0.7; h 0.7; } }\n",
        encoding="utf-8",
    )
    logp = tmp_path / "rhoSimpleFoam.log"
    logp.write_text("End\n", encoding="utf-8")

    def _audit(track: str, converged: bool):
        fields = (
            [{"field_path": "control.endTime", "category": "A_numerical", "provenance": "EXPLICIT", "value": 500.0}]
            if track == "A1_full_spec"
            else []
        )
        comp = compile_contract_from_draft(
            case_id="squareBend/1",
            track=track,
            user_prompt="rhoSimpleFoam 180 deg bend 500 iterations",
            prompt_language="en",
            draft={
                "solver": "rhoSimpleFoam",
                "time_regime": "steady",
                "domain_topology": "open",
                "end_time": 500.0,
                "required_fields": ["p", "U", "T", "rho"],
                "fields": fields,
            },
            thresholds=ThresholdsConfig(),
        )
        assert comp.contract is not None
        monkeypatch.setattr(
            "psc_agent.loops.l2_credibility.parse_solver_log",
            lambda *a, **kw: TrajectoryStats(simple_converged=converged, limiter_active=False),
        )
        monkeypatch.setattr(
            "psc_agent.loops.l2_credibility.audit_all_conservation",
            lambda *a, **kw: {
                "V_cell_min": 1e-8,
                "nonfinite_fields": [],
                "length_mismatch_fields": [],
                "T_min": 400.0,
                "rho_min": 0.12,
                "eps_mass_open": 0.178,
                "steady_budget": {
                    "momentum_face_res": 0.55,
                    "momentum_op_res": 0.10,
                    "energy_face_res": 1.31,
                    "energy_op_res": 0.20,
                },
            },
        )
        aud = run_deterministic_audit(
            trial_idx=0,
            case_dir=cdir,
            terminal_time_dir="500",
            terminal_time=500.0,
            solver_log_path=logp,
            checkmesh=CheckMeshReport(
                verdict="PASS", ok_to_run=True, n_cells=100,
                max_non_ortho=0.8, avg_non_ortho=0.2, max_skewness=0.1,
                zero_or_neg_vol=False, failed_checks=0, issues=[], log_path="", duration_s=0.0,
            ),
            contract=comp.contract,
            config=AppConfig(),
            runner=None,
        )
        return comp.contract, aud

    # 1. Converged SIMPLE with bad budgets -> strict B_hard BLOCK
    _, a_conv = _audit("A2_physics_only", converged=True)
    assert {"mass_open", "steady_momentum_budget", "steady_energy_budget"} <= a_conv.B_hard
    assert a_conv.case_verdict == "BLOCK"

    # 2. Unconverged SIMPLE on A2 -> routed to J_trig, fallback extends steadyEndTime
    c_a2, a_a2 = _audit("A2_physics_only", converged=False)
    assert not a_a2.B_hard
    assert {"mass_open", "steady_momentum_budget", "steady_energy_budget"} <= set(a_a2.J_trig.keys())
    prop_a2, amends_a2 = _build_deterministic_fallback_ops(a_a2, c_a2, AppConfig(), set())
    assert prop_a2 is not None and not amends_a2
    assert any(op.key_path == "endTime" and op.value == "1000" for op in prop_a2.ops)

    # 3. Unconverged SIMPLE on A1 (endTime locked) -> routed to J_trig, fallback tunes relaxationFactors
    c_a1, a_a1 = _audit("A1_full_spec", converged=False)
    assert not a_a1.B_hard
    assert {"mass_open", "steady_momentum_budget", "steady_energy_budget"} <= set(a_a1.J_trig.keys())
    prop_a1, amends_a1 = _build_deterministic_fallback_ops(a_a1, c_a1, AppConfig(), set())
    assert prop_a1 is not None and not amends_a1
    assert any(op.key_path == "relaxationFactors.fields.p" for op in prop_a1.ops)

