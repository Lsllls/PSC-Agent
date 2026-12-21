"""Regression tests for admission gates, external-asset digests, and telemetry accounting."""

import hashlib
import json
from pathlib import Path

from psc_agent.config import AppConfig, LLMConfig, ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.contracts.models import ExternalAssetRef
from psc_agent.experiments.analyzer import summarize_exp1_batch
from psc_agent.llm.client import GeminiClient
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.l1_execution import (
    _check_terminal_reached,
    stage1_ast_and_dimension_check,
    stage2_contract_projection_check,
)
from psc_agent.loops.orchestrator import compile_from_natural_language
from psc_agent.openfoam.function_objects import inject_conservation_function_objects


def test_steady_pseudotime_seconds_and_discrete_count_units():
    draft = {
        "solver": "rhoSimpleFoam",
        "time_regime": "steady",
        "end_time": 500.0,
        "required_fields": ["p", "U", "T", "rho"],
        "fields": [
            {"field_path": "control.deltaT", "category": "A_numerical", "provenance": "EXPLICIT", "value": 1.0, "raw_value_str": "1", "raw_unit": "s"},
            {"field_path": "control.endTime", "category": "A_numerical", "provenance": "EXPLICIT", "value": 500.0, "raw_value_str": "500", "raw_unit": "s"},
            {"field_path": "geometry.posts.count", "category": "P_physics", "provenance": "EXPLICIT", "value": 2, "raw_value_str": "2", "raw_unit": "posts"},
            {"field_path": "mesh.refinement_passes", "category": "A_numerical", "provenance": "EXPLICIT", "value": 3, "raw_value_str": "3", "raw_unit": "passes"},
        ],
    }
    res = compile_contract_from_draft(
        case_id="squareBend/2",
        track="A1_full_spec",
        user_prompt="rhoSimpleFoam 1 s pseudo-step to 500 s, 2 posts, 3 passes",
        prompt_language="en",
        draft=draft,
        thresholds=ThresholdsConfig(),
    )
    assert res.status == "FROZEN", res.dim_errors + res.errors


def test_stage1_allows_verified_readonly_include_and_rejects_tampered(tmp_path: Path):
    cdir = tmp_path / "case"
    (cdir / "system").mkdir(parents=True)
    (cdir / "constant").mkdir(parents=True)
    (cdir / "0").mkdir(parents=True)
    (cdir / "system" / "controlDict").write_text("FoamFile { format ascii; } application reactingFoam; endTime 0.5;\n", encoding="utf-8")
    (cdir / "system" / "blockMeshDict").write_text("FoamFile { format ascii; } vertices (); blocks (); boundary ();\n", encoding="utf-8")
    (cdir / "system" / "fvSchemes").write_text(
        "FoamFile { format ascii; } ddtSchemes { default Euler; } gradSchemes { default Gauss linear; } "
        "divSchemes { default none; } laplacianSchemes { default Gauss linear corrected; } "
        "interpolationSchemes { default linear; } snGradSchemes { default corrected; }\n",
        encoding="utf-8",
    )
    (cdir / "system" / "fvSolution").write_text("FoamFile { format ascii; } solvers {}\n", encoding="utf-8")
    (cdir / "0" / "U").write_text("FoamFile { format ascii; } dimensions [0 1 -1 0 0 0 0];\n", encoding="utf-8")
    (cdir / "0" / "p").write_text("FoamFile { format ascii; } dimensions [1 -1 -2 0 0 0 0];\n", encoding="utf-8")
    (cdir / "0" / "T").write_text("FoamFile { format ascii; } dimensions [0 0 0 1 0 0 0];\n", encoding="utf-8")
    chem_bytes = b'FoamFile { format ascii; }\n#include "reactions"\n'
    chem_p = cdir / "constant" / "chemistryProperties"
    chem_p.write_bytes(chem_bytes)
    sha = hashlib.sha256(chem_bytes).hexdigest()

    asset = ExternalAssetRef(rel_path="constant/chemistryProperties", asset_kind="chemistry_thermo", sha256=sha)
    comp = compile_contract_from_draft(
        case_id="cf/4",
        track="A1_full_spec",
        user_prompt="reactingFoam endTime 0.5 s",
        prompt_language="en",
        draft={"solver": "reactingFoam", "time_regime": "transient_adaptive", "end_time": 0.5, "required_fields": ["U", "p", "T"], "fields": []},
        thresholds=ThresholdsConfig(),
        external_assets=[asset],
    )
    assert comp.contract is not None
    issues, _code = stage1_ast_and_dimension_check(cdir, comp.contract)
    assert not issues

    # Tampering the file re-triggers forbidden directive detection
    chem_p.write_bytes(chem_bytes + b"// tampered\n")
    issues2, code2 = stage1_ast_and_dimension_check(cdir, comp.contract)
    assert issues2 and code2 == "FORBIDDEN_DIRECTIVE"


def test_stage2_keypath_fallbacks_and_adaptive_terminal_tolerance(tmp_path: Path):
    cdir = tmp_path / "case"
    (cdir / "system").mkdir(parents=True)
    (cdir / "constant").mkdir(parents=True)
    (cdir / "0").mkdir(parents=True)
    (cdir / "0.2999165").mkdir()
    (cdir / "system" / "controlDict").write_text("application pimpleFoam; endTime 0.3; deltaT 0.001;\n", encoding="utf-8")
    (cdir / "system" / "setFieldsDict").write_text("regions ( boxToCell { box (0 0 0) (1 1 1); } );\n", encoding="utf-8")
    (cdir / "constant" / "g").write_text("dimensions [0 1 -2 0 0 0 0]; value (0 0 -9.81);\n", encoding="utf-8")
    (cdir / "0" / "U").write_text(
        "boundaryField { inlet { type fixedValue; value uniform (15 0 0); } walls { type noSlip; } }\n",
        encoding="utf-8",
    )
    comp = compile_contract_from_draft(
        case_id="pitzDaily/1",
        track="A1_full_spec",
        user_prompt="pimpleFoam inlet 15 m/s to 0.3 s",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_adaptive",
            "end_time": 0.3,
            "required_fields": ["U"],
            "fields": [
                {"field_path": "bc.inlet.U", "category": "P_physics", "provenance": "EXPLICIT", "value": [15.0, 0.0, 0.0], "foam_file": "0/U", "foam_key_path": "boundaryField.inlet"},
                {"field_path": "bc.inlet.speed", "category": "P_physics", "provenance": "EXPLICIT", "value": 15.0, "foam_file": "0/U", "foam_key_path": "inlet"},
                {"field_path": "bc.walls.U", "category": "P_physics", "provenance": "EXPLICIT", "value": "noSlip", "foam_file": "0/U", "foam_key_path": "boundaryField.walls"},
                {"field_path": "bc.all.U", "category": "P_physics", "provenance": "EXPLICIT", "value": "noSlip", "foam_file": "0/U", "foam_key_path": "boundaryField"},
                {"field_path": "gravity.g", "category": "P_physics", "provenance": "DEFAULT", "value": [0.0, 0.0, -9.81], "foam_file": "constant/g", "foam_key_path": "g"},
                {"field_path": "ic.box", "category": "P_physics", "provenance": "EXPLICIT", "value": [0, 0, 0], "foam_file": "system/setFieldsDict", "foam_key_path": "regions.boxToCell.box"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert comp.contract is not None
    tampered, issues, _ = stage2_contract_projection_check(cdir, comp.contract)
    assert not tampered and not issues

    # Adaptive terminal tolerance accepts 0.2999165 and 0.30005 for target 0.3
    logp = tmp_path / "solver.log"
    logp.write_text("End\n", encoding="utf-8")
    ok1, _, _ = _check_terminal_reached(cdir, comp.contract, logp)
    assert ok1
    (cdir / "0.30005").mkdir()
    ok2, _, _ = _check_terminal_reached(cdir, comp.contract, logp)
    assert ok2

    # Inject writeObjects(rho) when export_rho=True
    cd_b = tmp_path / "buoy"
    (cd_b / "system").mkdir(parents=True)
    (cd_b / "system" / "controlDict").write_text("application buoyantFoam; endTime 10;\n", encoding="utf-8")
    inject_conservation_function_objects(cd_b, solver="buoyantFoam", export_rho=True)
    txt = (cd_b / "system" / "controlDict").read_text(encoding="utf-8")
    assert "type            writeObjects;" in txt and "objects         (rho);" in txt


def test_dual_pass_triggers_single_replan_on_draft_conflict(tmp_path: Path):
    calls: list[str] = []

    def _mock(phase, _sys, usr):
        calls.append(phase)
        if phase == "planning":
            return {"solver": "pisoFoam", "time_regime": "transient_fixed", "end_time": 1.0, "required_fields": ["U", "p"], "fields": []}
        # First dual_pass flags a draft typo; second dual_pass confirms fixed draft
        if calls.count("dual_pass") == 1:
            return {"consistent": False, "conflicts": ["dim_key typo on gravity.g"]}
        return {"consistent": True, "conflicts": []}

    cfg = AppConfig(project_root=str(tmp_path), llm=LLMConfig(provider="mock", enable_dual_pass_contract_check=True))
    llm = GeminiClient(cfg.llm, mock_handler=_mock)
    comp, stats = compile_from_natural_language(
        run_id="r1",
        case_id="BernardCells/2",
        track="A1_full_spec",
        user_prompt="pisoFoam endTime 1 s",
        prompt_language="en",
        llm=llm,
        config=cfg,
        store=ExperimentLogStore(tmp_path),
        external_assets=[],
        registered_prep_ops=[],
    )
    assert comp.status == "FROZEN" and stats["dual_pass_verified"] is True
    assert calls == ["planning", "dual_pass", "planning", "dual_pass"]


def test_analyzer_reports_primary_and_strict_l4_and_cohorts(tmp_path: Path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "run_summary.jsonl").write_text(
        "\n".join([
            json.dumps({"run_id": "a1", "cohort": "Advanced", "solver": "pimpleFoam", "final_verdict": "PASS", "level1_exit0": True, "level2_contract_faithful": True, "level3_verified_credible": True, "level4_field_fidelity": False}),
            json.dumps({"run_id": "b1", "cohort": "Basic", "solver": "pisoFoam", "final_verdict": "PASS", "level1_exit0": True, "level2_contract_faithful": True, "level3_verified_credible": True, "level4_field_fidelity": True}),
        ]) + "\n",
        encoding="utf-8",
    )
    (logs / "field_fidelity.jsonl").write_text(
        "\n".join([
            json.dumps({"run_id": "a1", "field_name": "U", "field_category": "Velocity", "mesh_match_mode": "idw_interp", "rel_l2_vol": 0.05, "nmse": 0.0025, "nmse_met": True, "cellwise_zero": False}),
            json.dumps({"run_id": "a1", "field_name": "nut", "field_category": "Turbulence", "mesh_match_mode": "idw_interp", "rel_l2_vol": 0.9, "nmse": 0.81, "nmse_met": False, "cellwise_zero": False}),
            json.dumps({"run_id": "b1", "field_name": "U", "field_category": "Velocity", "mesh_match_mode": "exact_bijection", "rel_l2_vol": 0.01, "nmse": 0.0001, "nmse_met": True, "cellwise_zero": False}),
        ]) + "\n",
        encoding="utf-8",
    )
    rep = summarize_exp1_batch(tmp_path)
    assert rep["credibility_funnel"]["L4_primary_field_fidelity_count"] == 2
    assert rep["credibility_funnel"]["L4_field_fidelity_count"] == 1
    assert rep["by_cohort"]["Advanced"]["L4_primary_field_fidelity_count"] == 1
    assert rep["by_cohort"]["Advanced"]["L4_field_fidelity_count"] == 0


def test_supersonic_outlet_p_downgraded_and_foreign_turb_pruned():
    draft = {
        "solver": "rhoCentralFoam",
        "time_regime": "transient_adaptive",
        "turbulence_model": "kEpsilon",
        "end_time": 4.0,
        "required_fields": ["U", "p", "T", "rho", "k", "epsilon", "nut", "nuTilda"],
        "unresolved_items": ["bc.outlet.p"],
        "fields": [
            {"field_path": "bc.outlet.p", "category": "P_physics", "provenance": "UNRESOLVED"},
            {"field_path": "bc.inlet.U", "category": "P_physics", "provenance": "EXPLICIT", "value": [3.0, 0.0, 0.0], "raw_unit": "m/s"},
        ],
    }
    res = compile_contract_from_draft(
        case_id="forwardStep/1",
        track="A1_full_spec",
        user_prompt="rhoCentralFoam inlet 3 m/s to 4 s",
        prompt_language="en",
        draft=draft,
        thresholds=ThresholdsConfig(),
    )
    assert res.status == "FROZEN" and res.contract is not None
    assert "nuTilda" not in res.contract.output_spec.required_fields
    assert "k" in res.contract.output_spec.required_fields


def test_inviscid_euler_mu_zero_bool_alias_and_generalised_newtonian_stage2(tmp_path: Path):
    from psc_agent.openfoam.ast_parser import check_values_equal

    assert check_values_equal("yes", "true") and check_values_equal("no", "false")
    assert not check_values_equal("yes", "false")

    # Inviscid Euler mu=0.0 is valid in rhoCentralFoam; mu=-1e-5 must still BLOCK; viscous pisoFoam mu=0 must still BLOCK
    def _mu_status(solver: str, mu_val: float) -> str:
        return compile_contract_from_draft(
            case_id="mu_test",
            track="A1_full_spec",
            user_prompt=f"{solver} mu={mu_val} to 1 s",
            prompt_language="en",
            draft={
                "solver": solver,
                "end_time": 1.0,
                "required_fields": ["U", "p"],
                "fields": [{"field_path": "transport.mu", "category": "P_physics", "provenance": "DEFAULT", "value": mu_val, "raw_unit": "Pa*s"}],
            },
            thresholds=ThresholdsConfig(),
        ).status

    assert _mu_status("rhoCentralFoam", 0.0) == "FROZEN"
    assert _mu_status("rhoCentralFoam", -1e-5) == "BLOCK_DOMAIN_ERROR"
    assert _mu_status("pisoFoam", 0.0) == "BLOCK_DOMAIN_ERROR"

    # OF10 generalisedNewtonian CrossPowerLaw redirect from constant/physicalProperties -> constant/momentumTransport
    cdir = tmp_path / "cyl"
    (cdir / "system").mkdir(parents=True)
    (cdir / "constant").mkdir(parents=True)
    (cdir / "0").mkdir(parents=True)
    (cdir / "system" / "controlDict").write_text("application pimpleFoam; endTime 0.5; deltaT 0.001; adjustTimeStep yes;\n", encoding="utf-8")
    (cdir / "constant" / "physicalProperties").write_text("viscosityModel constant; nu [0 2 -1 0 0 0 0] 0.1;\n", encoding="utf-8")
    (cdir / "constant" / "momentumTransport").write_text(
        "simulationType laminar; laminar { model generalisedNewtonian; viscosityModel CrossPowerLaw; nuInf 10; m 0.4; n 3; }\n",
        encoding="utf-8",
    )
    (cdir / "0" / "U").write_text("boundaryField { wall { type noSlip; } }\n", encoding="utf-8")
    comp = compile_contract_from_draft(
        case_id="Cylinder/3",
        track="A1_full_spec",
        user_prompt="pimpleFoam CrossPowerLaw to 0.5 s",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_adaptive",
            "end_time": 0.5,
            "required_fields": ["U"],
            "fields": [
                {"field_path": "transport.model", "category": "P_physics", "provenance": "EXPLICIT", "value": "CrossPowerLaw", "foam_file": "constant/physicalProperties", "foam_key_path": "viscosityModel"},
                {"field_path": "transport.nu0", "category": "P_physics", "provenance": "EXPLICIT", "value": 0.1, "foam_file": "constant/physicalProperties", "foam_key_path": "nu0"},
                {"field_path": "transport.nuInf", "category": "P_physics", "provenance": "EXPLICIT", "value": 10.0, "foam_file": "constant/physicalProperties", "foam_key_path": "nuInf"},
                {"field_path": "control.adjustTimeStep", "category": "A_numerical", "provenance": "EXPLICIT", "value": "true", "foam_file": "system/controlDict", "foam_key_path": "adjustTimeStep"},
                {"field_path": "bc.walls.U", "category": "P_physics", "provenance": "EXPLICIT", "value": "noSlip", "foam_file": "0/U", "foam_key_path": "boundaryField.<solidWallPatch>.type"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert comp.contract is not None
    tampered, issues, _ = stage2_contract_projection_check(cdir, comp.contract)
    assert not tampered and not issues


