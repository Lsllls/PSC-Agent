"""Regression tests for contract parameter derivation and L1 static checks."""

from pathlib import Path

from psc_agent.config import ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.loops.l1_execution import stage1_ast_and_dimension_check, stage2_contract_projection_check


def test_nu0_derived_only_when_explicit_nu_present():
    ok = compile_contract_from_draft(
        case_id="Cylinder/6",
        track="A1_full_spec",
        user_prompt="CrossPowerLaw with nu = 0.01 m2/s.",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_fixed",
            "end_time": 0.5,
            "required_fields": ["p", "U"],
            "fields": [
                {"field_path": "transport.nu", "category": "P_physics", "provenance": "EXPLICIT", "value": 0.01, "raw_value_str": "0.01", "raw_unit": "m2/s"},
                {"field_path": "transport.nu0", "category": "P_physics", "provenance": "UNRESOLVED"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert ok.status == "FROZEN", ok.errors
    assert ok.contract.get_field("transport.nu0").value == 0.01

    ok_alias = compile_contract_from_draft(
        case_id="Cylinder/6",
        track="A1_full_spec",
        user_prompt="CrossPowerLaw with nu = 0.01 m2/s.",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_fixed",
            "end_time": 0.5,
            "required_fields": ["p", "U"],
            "fields": [
                {"field_path": "transport.supplied_nu", "category": "P_physics", "provenance": "EXPLICIT", "value": 0.01, "raw_value_str": "0.01", "raw_unit": "m2/s"},
                {"field_path": "transport.nu0", "category": "P_physics", "provenance": "UNRESOLVED"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert ok_alias.status == "FROZEN", ok_alias.errors
    assert ok_alias.contract.get_field("transport.nu0").value == 0.01

    blocked = compile_contract_from_draft(
        case_id="C3_09",
        track="A1_full_spec",
        user_prompt="CrossPowerLaw flow.",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_fixed",
            "end_time": 0.5,
            "required_fields": ["p", "U"],
            "fields": [{"field_path": "transport.nu0", "category": "P_physics", "provenance": "UNRESOLVED"}],
        },
        thresholds=ThresholdsConfig(),
    )
    assert blocked.status == "BLOCK_UNRESOLVED"


def test_inlet_vector_derived_only_when_explicit_speed_present():
    ok = compile_contract_from_draft(
        case_id="Rectangular_Obstacle_KOMEGASST",
        track="A1_full_spec",
        user_prompt="Set the inlet speed to 1 m/s.",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_adaptive",
            "end_time": 5.0,
            "required_fields": ["p", "U"],
            "fields": [
                {"field_path": "bc.inlet.speed", "category": "P_physics", "provenance": "EXPLICIT", "value": 1.0, "raw_value_str": "1", "raw_unit": "m/s"},
                {"field_path": "bc.inlet.U", "category": "P_physics", "provenance": "UNRESOLVED"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert ok.status == "FROZEN", ok.errors
    assert ok.contract.get_field("bc.inlet.U").value == [1.0, 0.0, 0.0]

    blocked = compile_contract_from_draft(
        case_id="C3_13",
        track="A1_full_spec",
        user_prompt="Flow past an obstacle.",
        prompt_language="en",
        draft={
            "solver": "pimpleFoam",
            "time_regime": "transient_adaptive",
            "end_time": 5.0,
            "required_fields": ["p", "U"],
            "fields": [{"field_path": "bc.inlet.U", "category": "P_physics", "provenance": "UNRESOLVED"}],
        },
        thresholds=ThresholdsConfig(),
    )
    assert blocked.status == "BLOCK_UNRESOLVED"


def test_supersonic_top_p_downgrade_requires_explicit_top_u_and_t_and_molweight_fix():
    ok = compile_contract_from_draft(
        case_id="obliqueShock/9",
        track="A1_full_spec",
        user_prompt="Top velocity (3.5, -0.5, 0) m/s and temperature 2 K.",
        prompt_language="en",
        draft={
            "solver": "rhoCentralFoam",
            "time_regime": "transient_adaptive",
            "end_time": 10.0,
            "required_fields": ["p", "U", "T", "rho"],
            "fields": [
                {"field_path": "bc.top.U", "category": "P_physics", "provenance": "EXPLICIT", "value": [3.5, -0.5, 0.0]},
                {"field_path": "bc.top.T", "category": "P_physics", "provenance": "EXPLICIT", "value": 2.0, "raw_value_str": "2", "raw_unit": "K"},
                {"field_path": "bc.top.p", "category": "P_physics", "provenance": "UNRESOLVED"},
                {"field_path": "thermo.Cp", "category": "P_physics", "provenance": "DEFAULT", "value": 3.5},
                {"field_path": "thermo.molWeight", "category": "P_physics", "provenance": "DEFAULT", "value": 8.3144626},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert ok.status == "FROZEN", ok.errors
    assert ok.contract.get_field("thermo.molWeight").value == 8314.4626

    # C3_17 omits top U and T -> must stay BLOCK_UNRESOLVED
    blocked = compile_contract_from_draft(
        case_id="C3_17",
        track="A1_full_spec",
        user_prompt="Oblique shock without top U/T.",
        prompt_language="en",
        draft={
            "solver": "rhoCentralFoam",
            "time_regime": "transient_adaptive",
            "end_time": 10.0,
            "required_fields": ["p", "U", "T", "rho"],
            "fields": [{"field_path": "bc.top.p", "category": "P_physics", "provenance": "UNRESOLVED"}],
        },
        thresholds=ThresholdsConfig(),
    )
    assert blocked.status == "BLOCK_UNRESOLVED"


def test_sa_default_mu_lifted_and_stage1_walldist_alphat_and_legacy_of8_redirect(tmp_path: Path):
    res = compile_contract_from_draft(
        case_id="wedge_SA",
        track="A1_full_spec",
        user_prompt="Supersonic wedge with SpalartAllmaras.",
        prompt_language="en",
        draft={
            "solver": "rhoCentralFoam",
            "turbulence_class": "RAS",
            "turbulence_model": "SpalartAllmaras",
            "time_regime": "transient_fixed",
            "end_time": 0.2,
            "required_fields": ["p", "U", "T", "rho"],
            "fields": [
                {"field_path": "transport.mu", "category": "P_physics", "provenance": "DEFAULT", "value": 0.0, "foam_file": "constant/thermophysicalProperties", "foam_key_path": "mixture.transport.mu"},
                {"field_path": "turbulence.model", "category": "P_physics", "provenance": "EXPLICIT", "value": "SpalartAllmaras", "foam_file": "constant/turbulenceProperties", "foam_key_path": "RAS.model"},
            ],
        },
        thresholds=ThresholdsConfig(),
    )
    assert res.status == "FROZEN", res.errors
    assert res.contract.get_field("transport.mu").value == 1.0e-12

    cdir = tmp_path / "case"
    (cdir / "system").mkdir(parents=True)
    (cdir / "constant").mkdir(parents=True)
    (cdir / "0").mkdir(parents=True)
    (cdir / "system" / "controlDict").write_text("FoamFile { format ascii; } application rhoCentralFoam; endTime 0.2; deltaT 1e-4;\n", encoding="utf-8")
    (cdir / "system" / "blockMeshDict").write_text("FoamFile { format ascii; } vertices (); blocks (); boundary ();\n", encoding="utf-8")
    (cdir / "system" / "fvSchemes").write_text(
        "FoamFile { format ascii; } ddtSchemes { default Euler; } gradSchemes { default Gauss linear; } "
        "divSchemes { default none; } laplacianSchemes { default Gauss linear corrected; } "
        "interpolationSchemes { default linear; } snGradSchemes { default corrected; }\n",
        encoding="utf-8",
    )
    (cdir / "system" / "fvSolution").write_text("FoamFile { format ascii; } solvers {}\n", encoding="utf-8")
    (cdir / "constant" / "physicalProperties").write_text("FoamFile { format ascii; } mixture { transport { mu 1e-12; } }\n", encoding="utf-8")
    (cdir / "constant" / "momentumTransport").write_text("FoamFile { format ascii; } simulationType RAS; RAS { model SpalartAllmaras; }\n", encoding="utf-8")
    (cdir / "0" / "p").write_text("FoamFile { format ascii; } dimensions [1 -1 -2 0 0 0 0];\n", encoding="utf-8")
    (cdir / "0" / "U").write_text("FoamFile { format ascii; } dimensions [0 1 -1 0 0 0 0];\n", encoding="utf-8")
    (cdir / "0" / "T").write_text("FoamFile { format ascii; } dimensions [0 0 0 1 0 0 0];\n", encoding="utf-8")

    s1_issues, s1_code = stage1_ast_and_dimension_check(cdir, res.contract)
    assert s1_code == "STAGE1_CONSISTENCY_FAIL"
    assert any("wallDist" in m for m in s1_issues)
    assert any("0/alphat" in m for m in s1_issues)

    # Legacy OF8 planner foam_file pointers transparently audit against OF10 files
    tamp, s2_issues, s2_code = stage2_contract_projection_check(cdir, res.contract)
    assert not tamp and not s2_issues and s2_code == "NONE", (tamp, s2_issues)
