"""Unit tests for orthogonal-projection contract compiler (EXPLICIT lock, DEFAULT A2 shrinkage, DERIVED, C3/C4 blocks)."""

import math
from psc_agent.config import ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.contracts.models import ProjectionKind, Provenance


def test_orthogonal_projection_explicit_locks_into_x_fix():
    prompt = "Use pisoFoam, cavity 0.1 m, nu = 1e-5 m2/s, 20 x 20 x 1 mesh, fixed time step 0.005 s, run to 10 s."
    draft = {
        "solver": "pisoFoam",
        "time_regime": "transient_fixed",
        "end_time": 10.0,
        "required_fields": ["p", "U"],
        "fields": [
            {"field_path": "control.deltaT", "category": "A_numerical", "provenance": "EXPLICIT", "registered_in_A": True, "value": 0.005, "raw_value_str": "0.005", "raw_unit": "s", "evidence_span": {"verbatim_text": "0.005 s"}},
            {"field_path": "mesh.nx_ny_nz", "category": "A_numerical", "provenance": "EXPLICIT", "registered_in_A": True, "value": [20, 20, 1], "evidence_span": {"verbatim_text": "20 x 20 x 1"}},
        ],
    }
    res = compile_contract_from_draft(case_id="Cavity/1", track="A1_full_spec", user_prompt=prompt, prompt_language="en", draft=draft, thresholds=ThresholdsConfig())
    assert res.status == "FROZEN" and res.contract is not None
    assert res.contract.is_locked("control.deltaT")
    assert res.contract.is_locked("mesh.nx_ny_nz")
    assert res.contract.is_adjustable("fvSolution.pFinal.tolerance")


def test_track_a2_default_dt_allows_shrinkage_below_1x():
    prompt = "Use buoyantFoam in 9 m x 1 m cavity. Run to 1000 s."
    draft = {
        "solver": "buoyantFoam",
        "time_regime": "transient_fixed",
        "end_time": 1000.0,
        "required_fields": ["p", "U", "T"],
        "fields": [
            {"field_path": "geometry.length", "category": "P_physics", "provenance": "EXPLICIT", "value": 9.0, "raw_value_str": "9", "raw_unit": "m", "evidence_span": {"verbatim_text": "9 m"}},
            {"field_path": "mesh.nx_ny_nz", "category": "A_numerical", "provenance": "EXPLICIT", "registered_in_A": True, "value": [90, 10, 1]},
        ],
    }
    res = compile_contract_from_draft(case_id="BernardCells/2", track="A2_physics_only", user_prompt=prompt, prompt_language="en", draft=draft, thresholds=ThresholdsConfig())
    assert res.status == "FROZEN" and res.contract is not None
    c = res.contract
    assert c.is_adjustable("control.deltaT")
    assert c.numerical_domain.dt_min < c.numerical_domain.dt_initial * 0.1  # Must allow shrinking well below 1x!


def test_derived_viscosity_and_c4_blocks():
    prompt = "mu = 1 cP, rho = 1000 kg/m3, run to 5 s."
    draft_ok = {
        "solver": "pisoFoam",
        "end_time": 5.0,
        "required_fields": ["p", "U"],
        "fields": [
            {"field_path": "transport.mu", "category": "P_physics", "provenance": "EXPLICIT", "value": 999.0, "raw_value_str": "1", "raw_unit": "cP", "evidence_span": {"verbatim_text": "1 cP"}},
            {"field_path": "transport.rho", "category": "P_physics", "provenance": "EXPLICIT", "value": 1000.0, "raw_value_str": "1000", "raw_unit": "kg/m3", "evidence_span": {"verbatim_text": "1000 kg/m3"}},
        ],
    }
    # Deliberately pass wrong LLM value 999.0 -> deterministic SI compiler must correct it to 0.001 Pa*s & derive nu=1e-6!
    r = compile_contract_from_draft(case_id="C2", track="exp2", user_prompt=prompt, prompt_language="en", draft=draft_ok, thresholds=ThresholdsConfig())
    assert r.status == "FROZEN" and r.contract is not None
    nu_f = r.contract.get_field("transport.nu")
    assert nu_f is not None and nu_f.provenance == Provenance.DERIVED and nu_f.projection == ProjectionKind.X_FIX
    assert math.isclose(nu_f.value, 1e-6, rel_tol=1e-12)

    # C4: nu in Pa*s -> BLOCK_DIM_ERROR
    draft_dim = {
        "solver": "pisoFoam",
        "end_time": 5.0,
        "required_fields": ["p", "U"],
        "fields": [
            {"field_path": "transport.nu", "category": "P_physics", "provenance": "EXPLICIT", "value": 1e-5, "raw_value_str": "1e-5", "raw_unit": "Pa·s"},
        ],
    }
    r_dim = compile_contract_from_draft(case_id="C4", track="exp2", user_prompt="nu = 1e-5 Pa·s", prompt_language="en", draft=draft_dim, thresholds=ThresholdsConfig())
    assert r_dim.status == "BLOCK_DIM_ERROR"

    # C4: dynamic Pa requested without rho -> BLOCK_DIM_ERROR
    draft_no_rho = {
        "solver": "pisoFoam",
        "end_time": 5.0,
        "required_fields": ["p", "U"],
        "requires_dynamic_pressure_pa": True,
        "fields": [],
    }
    assert compile_contract_from_draft(case_id="C4b", track="exp2", user_prompt="Pa", prompt_language="en", draft=draft_no_rho, thresholds=ThresholdsConfig()).status == "BLOCK_DIM_ERROR"

    # C4: negative temperature -300 degC -> BLOCK_DOMAIN_ERROR
    draft_neg_t = {
        "solver": "buoyantFoam",
        "end_time": 5.0,
        "required_fields": ["T", "U"],
        "fields": [
            {"field_path": "ic.T", "category": "P_physics", "provenance": "EXPLICIT", "value": -26.85, "raw_value_str": "-300", "raw_unit": "°C"},
        ],
    }
    assert compile_contract_from_draft(case_id="C4c", track="exp2", user_prompt="-300 °C", prompt_language="en", draft=draft_neg_t, thresholds=ThresholdsConfig()).status == "BLOCK_DOMAIN_ERROR"

    # C3: unresolved field -> BLOCK_UNRESOLVED
    draft_unres = {
        "solver": "pisoFoam",
        "end_time": 5.0,
        "required_fields": ["p", "U"],
        "fields": [
            {"field_path": "bc.lid.U", "category": "P_physics", "provenance": "UNRESOLVED"},
        ],
    }
    assert compile_contract_from_draft(case_id="C3", track="exp2", user_prompt="no speed", prompt_language="en", draft=draft_unres, thresholds=ThresholdsConfig()).status == "BLOCK_UNRESOLVED"


def test_reciprocal_and_spaced_si_units_in_compiler_and_span_parser():
    from psc_agent.contracts.dimensions import DIM_OMEGA, DIM_THERMAL_EXP, parse_quantity_text

    # Regression for BernardCells/2: reciprocal unit '1/K' (and '1/s') in both span parser and compiler
    q_beta = parse_quantity_text("0.0033333333333333335 1/K")
    assert q_beta.dim == DIM_THERMAL_EXP
    assert math.isclose(q_beta.value, 1.0 / 300.0, rel_tol=1e-12)
    q_omega = parse_quantity_text("50 1/s")
    assert q_omega.dim == DIM_OMEGA
    assert math.isclose(q_omega.value, 50.0, rel_tol=1e-12)

    draft = {
        "solver": "buoyantFoam",
        "time_regime": "transient_fixed",
        "end_time": 1000.0,
        "required_fields": ["p_rgh", "U", "T"],
        "fields": [
            {
                "field_path": "thermo.beta",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": 0.0033333333333333335,
                "raw_value_str": "0.0033333333333333335",
                "raw_unit": "1/K",
            },
            {
                "field_path": "thermo.Cp",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": 1005.0,
                "raw_value_str": "1005 J/(kg K)",
                "raw_unit": "J/(kg K)",
            },
            {
                "field_path": "transport.rho",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": 1.2,
                "raw_value_str": "1.2",
                "raw_unit": "kg m-3",
            },
            {
                "field_path": "thermo.beta_frac",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": 1.0 / 300.0,
                "raw_value_str": "1/300",
                "raw_unit": "1/K",
            },
        ],
    }
    res = compile_contract_from_draft(
        case_id="BernardCells/2",
        track="A1_full_spec",
        user_prompt="Rayleigh-Benard cavity, run to 1000 s.",
        prompt_language="en",
        draft=draft,
        thresholds=ThresholdsConfig(),
    )
    assert res.status == "FROZEN" and res.contract is not None
    beta = res.contract.get_field("thermo.beta")
    assert beta is not None and tuple(beta.si_dim_vector) == (0, 0, 0, -1, 0, 0, 0)
    cp = res.contract.get_field("thermo.Cp")
    assert cp is not None and tuple(cp.si_dim_vector) == (0, 2, -2, -1, 0, 0, 0)
    rho = res.contract.get_field("transport.rho")
    assert rho is not None and tuple(rho.si_dim_vector) == (1, -3, 0, 0, 0, 0, 0)
    beta_frac = res.contract.get_field("thermo.beta_frac")
    assert beta_frac is not None and math.isclose(beta_frac.value, 1.0 / 300.0, rel_tol=1e-12)


def test_gravity_direction_unit_vector_vs_gravity_acceleration():
    # Regression for damBreakWithObstacle/1: gravity.direction is dimensionless unit vector, not acceleration
    draft_ok = {
        "solver": "interFoam",
        "time_regime": "transient_adaptive",
        "end_time": 0.1,
        "required_fields": ["alpha.water", "p_rgh", "U"],
        "fields": [
            {
                "field_path": "gravity.direction",
                "category": "P_physics",
                "provenance": "EXPLICIT",
                "value": [0.0, 0.0, -1.0],
                "raw_value_str": "−z",
                "raw_unit": "direction",
                "evidence_span": {"verbatim_text": "-z"},
            },
            {
                "field_path": "gravity.g",
                "category": "P_physics",
                "provenance": "DEFAULT",
                "value": [0.0, 0.0, -9.81],
                "raw_value_str": "(0 0 -9.81)",
                "raw_unit": "m/s2",
            },
        ],
    }
    res_ok = compile_contract_from_draft(
        case_id="damBreakWithObstacle/1",
        track="A1_full_spec",
        user_prompt="Dam break with gravity acting in -z direction, run to 0.1 s.",
        prompt_language="en",
        draft=draft_ok,
        thresholds=ThresholdsConfig(),
    )
    assert res_ok.status == "FROZEN" and res_ok.contract is not None
    gdir = res_ok.contract.get_field("gravity.direction")
    assert gdir is not None and tuple(gdir.si_dim_vector) == (0, 0, 0, 0, 0, 0, 0)

    # Acceleration vector labeled with "direction" must still be rejected as BLOCK_DIM_ERROR
    draft_bad = {
        "solver": "interFoam",
        "end_time": 0.1,
        "required_fields": ["alpha.water", "p_rgh", "U"],
        "fields": [
            {
                "field_path": "gravity.g",
                "category": "P_physics",
                "provenance": "EXPLICIT",
                "value": [0.0, 0.0, -9.81],
                "raw_unit": "direction",
            },
        ],
    }
    assert compile_contract_from_draft(
        case_id="C4_g",
        track="exp2",
        user_prompt="g = -9.81",
        prompt_language="en",
        draft=draft_bad,
        thresholds=ThresholdsConfig(),
    ).status == "BLOCK_DIM_ERROR"


