"""Unit tests for Exp 5 Classic CFD V&V math kernels, benchmark tables, and OpenFOAM patchers."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from psc_agent.experiments.runner_exp5_vv import (
    GHIA_1982_U,
    GHIA_1982_V,
    GHIA_1982_VORTEX,
    GHIA_1982_X,
    GHIA_1982_Y,
    build_phase1_case_items,
    compute_gci,
    scale_blockmesh_dict,
    set_foam_scalar_entry,
    set_relaxation_equations_alpha,
    solve_oblique_shock_reflection,
)


def test_gci_exact_second_order_uniform_refinement() -> None:
    # phi(h) = 2.0 + 0.5 * h^2 -> exact order p = 2, phi_ext = 2.0, asymptotic ratio = 1.0
    h1, h2, h3 = 0.01, 0.02, 0.04
    phi = lambda h: 2.0 + 0.5 * h * h
    g = compute_gci(
        "test_p2",
        phi_coarse=phi(h3),
        phi_medium=phi(h2),
        phi_fine=phi(h1),
        h_coarse=h3,
        h_medium=h2,
        h_fine=h1,
    )
    assert g.regime == "monotonic"
    assert g.safety_factor == 1.25
    assert g.p_observed == pytest.approx(2.0, abs=1e-9)
    assert g.phi_ext21 == pytest.approx(2.0, abs=1e-9)
    assert g.asymptotic_ratio == pytest.approx(1.0, rel=1e-3)


def test_gci_exact_second_order_nonuniform_refinement() -> None:
    # Unequal refinement ratios r21 = 1.5, r32 = 1.3333 (like 16^3, 24^3, 32^3)
    h1, h2, h3 = 1.0 / 32.0, 1.0 / 24.0, 1.0 / 16.0
    phi = lambda h: 1.5 - 3.0 * h * h
    g = compute_gci(
        "test_nonuniform",
        phi_coarse=phi(h3),
        phi_medium=phi(h2),
        phi_fine=phi(h1),
        h_coarse=h3,
        h_medium=h2,
        h_fine=h1,
    )
    assert g.regime == "monotonic"
    assert g.p_observed == pytest.approx(2.0, abs=1e-6)
    assert g.phi_ext21 == pytest.approx(1.5, abs=1e-8)


def test_gci_oscillatory_uses_conservative_safety_factor() -> None:
    g = compute_gci(
        "osc",
        phi_coarse=1.10,
        phi_medium=0.95,
        phi_fine=1.02,
        h_coarse=0.04,
        h_medium=0.02,
        h_fine=0.01,
    )
    assert g.regime == "oscillatory"
    assert g.safety_factor == 3.0
    assert g.gci_fine21 > 0.0


def test_rankine_hugoniot_oblique_shock_reflection_exact() -> None:
    rh = solve_oblique_shock_reflection()
    assert rh["a1"] == pytest.approx(1.0, abs=1e-4)
    assert rh["beta1_deg"] == pytest.approx(29.000, abs=0.01)
    assert rh["p2_p1"] == pytest.approx(2.13947, abs=5e-4)
    assert rh["T2_T1"] == pytest.approx(1.25854, abs=1e-4)
    assert rh["rho2_rho1"] == pytest.approx(1.69997, abs=5e-4)
    assert rh["Ma2"] == pytest.approx(2.3781, abs=1e-3)
    # Reflected shock strengthens pressure and temperature further while remaining supersonic
    assert rh["p3_p1"] > 4.0
    assert rh["T3_T1"] > 1.5
    assert 1.5 < rh["Ma3"] < rh["Ma2"]


def test_ghia_1982_tables_integrity() -> None:
    assert len(GHIA_1982_Y) == 17
    assert len(GHIA_1982_X) == 17
    for re_val in (100, 400, 1000):
        u = GHIA_1982_U[re_val]
        v = GHIA_1982_V[re_val]
        assert len(u) == 17 and len(v) == 17
        assert u[0] == 1.0 and u[-1] == 0.0
        assert v[0] == 0.0 and v[-1] == 0.0
        xc, yc = GHIA_1982_VORTEX[re_val]
        assert 0.5 < xc < 0.7 and 0.5 < yc < 0.8


def test_blockmesh_scaling_multiline_and_named_zones() -> None:
    # Multiline pitzDaily style
    bm_pitz = """
    blocks
    (
        hex (0 1 2 3 11 12 13 14)
        (18 30 1)
        simpleGrading (1 1 1)
        hex (4 5 6 1 15 16 17 12)
        (180 27 1)
        edgeGrading (1 1 1)
    );
    """
    scaled = scale_blockmesh_dict(bm_pitz, factor=math.sqrt(2.0), keep_2d_z1=True)
    assert "(25 42 1)" in scaled
    assert "(255 38 1)" in scaled

    # Named-zone 3D squareBend style
    bm_sb = """
    blocks
    (
        hex (0 1 2 3 4 5 6 7) inlet (20 20 20) simpleGrading (1 1 1)
        hex (16 12 13 17 18 14 15 19) outlet (200 20 20) simpleGrading (1 1 1)
    );
    """
    scaled3 = scale_blockmesh_dict(bm_sb, factor=0.5, keep_2d_z1=False)
    assert "inlet (10 10 10)" in scaled3
    assert "outlet (100 10 10)" in scaled3


def test_relaxation_and_scalar_entry_patchers() -> None:
    fvs = """
    relaxationFactors
    {
        fields
        {
            p               1;
        }
        equations
        {
            p               1;
            U               0.9;
            h               0.9;
            k               0.9;
            epsilon         0.9;
        }
    }
    """
    out = set_relaxation_equations_alpha(fvs, 0.7)
    assert "p               1;" in out
    assert "U               0.7;" in out
    assert "h               0.7;" in out
    assert "epsilon         0.7;" in out

    cd = "endTime 500;\ndeltaT 1;\n"
    cd2 = set_foam_scalar_entry(cd, "endTime", "1000")
    cd2 = set_foam_scalar_entry(cd2, "maxCo", "0.5")
    assert "endTime 1000;" in cd2
    assert "maxCo 0.5;" in cd2


def test_phase1_case_items_well_formed() -> None:
    items = build_phase1_case_items()
    assert len(items) == 4
    slugs = {it["slug"] for it in items}
    assert slugs == {
        "VV_obliqueShock_Ma29",
        "VV_Cavity_laminar_Re100",
        "VV_Cavity_laminar_Re400",
        "VV_Cavity_laminar_Re1000",
    }
    for it in items:
        assert it["track"] == "A2_physics_only"
        assert it["prompt_en_sha256"]
        assert it["user_input_en"]
