"""Regression tests for steady compressible rhoSimpleFoam auditing and L2 tuning."""

from pathlib import Path

from psc_agent.config import AppConfig, ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.loops.conservation import TrajectoryStats
from psc_agent.loops.l2_credibility import (
    CandidateAudit,
    _build_deterministic_fallback_ops,
    extract_param_snapshot,
)
from psc_agent.openfoam.patch_dsl import validate_and_stage_patch


def test_steady_rhosimplefoam_skips_unused_pfinal_tolerance():
    res_steady = compile_contract_from_draft(
        case_id="duct/1",
        track="A1_full_spec",
        user_prompt="Steady compressible flow with rhoSimpleFoam, deltaT = 1, endTime = 500.",
        prompt_language="en",
        draft={
            "solver": "rhoSimpleFoam",
            "time_regime": "steady",
            "end_time": 500.0,
            "required_fields": ["p", "U", "T", "rho"],
            "fields": [
                {"field_path": "control.deltaT", "category": "A_numerical", "provenance": "EXPLICIT", "value": 1.0, "raw_value_str": "1"},
                {"field_path": "control.endTime", "category": "A_numerical", "provenance": "EXPLICIT", "value": 500.0, "raw_value_str": "500"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert res_steady.status == "FROZEN"
    assert res_steady.contract.get_field("fvSolution.pFinal.tolerance") is None

    res_trans = compile_contract_from_draft(
        case_id="duct/2",
        track="A1_full_spec",
        user_prompt="Transient flow with pimpleFoam, endTime = 1 s.",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_fixed",
            "end_time": 1.0,
            "required_fields": ["p", "U"],
            "fields": [],
        },
        thresholds=ThresholdsConfig(),
    )
    assert res_trans.status == "FROZEN"
    assert res_trans.contract.is_adjustable("fvSolution.pFinal.tolerance")


def test_rhosimplefoam_l2_fallback_enables_transonic_and_stages_cleanly(tmp_path: Path):
    cdir = tmp_path / "case"
    (cdir / "system").mkdir(parents=True)
    (cdir / "system" / "controlDict").write_text(
        "FoamFile { format ascii; class dictionary; object controlDict; }\n"
        "application rhoSimpleFoam;\nendTime 500;\ndeltaT 1;\n",
        encoding="utf-8",
    )
    (cdir / "system" / "fvSolution").write_text(
        "FoamFile { format ascii; class dictionary; object fvSolution; }\n"
        "solvers {\n  p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }\n}\n"
        "SIMPLE {\n  nNonOrthogonalCorrectors 0;\n  consistent yes;\n}\n"
        "relaxationFactors {\n  fields { p 0.3; rho 0.05; }\n  equations { U 0.7; h 0.7; }\n}\n",
        encoding="utf-8",
    )
    snap = extract_param_snapshot(cdir)
    assert snap["fvSolution.solvers.p.solver"] == "GAMG"
    assert snap["fvSolution.solvers.p.smoother"] == "GaussSeidel"
    assert snap["fvSolution.SIMPLE.consistent"] == "yes"

    contract = compile_contract_from_draft(
        case_id="duct/1",
        track="A1_full_spec",
        user_prompt="Steady compressible flow with rhoSimpleFoam, deltaT = 1, endTime = 500.",
        prompt_language="en",
        draft={
            "solver": "rhoSimpleFoam",
            "time_regime": "steady",
            "end_time": 500.0,
            "required_fields": ["p", "U", "T", "rho"],
            "fields": [
                {"field_path": "control.deltaT", "category": "A_numerical", "provenance": "EXPLICIT", "value": 1.0, "raw_value_str": "1"},
                {"field_path": "control.endTime", "category": "A_numerical", "provenance": "EXPLICIT", "value": 500.0, "raw_value_str": "500"},
            ],
        },
        thresholds=ThresholdsConfig(),
    ).contract
    audit = CandidateAudit(
        trial_idx=0,
        case_dir=cdir,
        terminal_time_dir="500",
        terminal_time=500.0,
        param_config=snap,
        checks=[],
        B_hard=set(),
        W_set=set(),
        J_trig={"steady_momentum_budget": 110.0, "steady_energy_budget": 9.4},
        max_exceedance_ratio=110.0,
        case_verdict="WARN",
        cons_data={},
        traj_stats=TrajectoryStats(simple_converged=False, limiter_active=True),
    )
    prop, amends = _build_deterministic_fallback_ops(audit, contract, AppConfig(), set())
    assert prop is not None and not amends
    op_map = {o.key_path: (o.op, o.value) for o in prop.ops}
    assert op_map["SIMPLE.transonic"] == ("add_entry", "yes")
    assert op_map["solvers.p.smoother"] == ("set_entry", "DILU")
    assert op_map["relaxationFactors.fields.p"] == ("set_entry", "1")
    assert op_map["relaxationFactors.equations.p"] == ("add_entry", "1")
    assert op_map["relaxationFactors.fields.rho"] == ("set_entry", "0.9")

    chk, staged, _ = validate_and_stage_patch(
        case_dir=cdir, proposal=prop, contract=contract, allowed_tools=(), phase="l2"
    )
    assert chk.allowed, chk.detail
    assert "transonic" in staged["system/fvSolution"]
    assert "DILU" in staged["system/fvSolution"]
