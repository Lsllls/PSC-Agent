"""Unit tests for 7-D SI dimensional algebra and unit conversions."""

import math
import pytest

from psc_agent.contracts.dimensions import (
    DIM_MAP,
    DimError,
    convert_to_si,
    derive_dynamic_pressure,
    derive_kinematic_viscosity,
    derive_velocity_from_reynolds,
    derive_viscosity_from_reynolds,
    expected_field_dimension,
    parse_quantity_text,
)


def test_unit_conversions():
    assert math.isclose(convert_to_si(100, "mm", DIM_MAP["length"]).value, 0.1, rel_tol=1e-12)
    assert math.isclose(convert_to_si(150, "cm/s", DIM_MAP["velocity"]).value, 1.5, rel_tol=1e-12)
    assert math.isclose(convert_to_si(36, "km/h", DIM_MAP["velocity"]).value, 10.0, rel_tol=1e-12)
    assert math.isclose(convert_to_si(26.85, "°C", DIM_MAP["temperature"]).value, 300.0, rel_tol=1e-9)
    assert math.isclose(convert_to_si(1.1, "bar", DIM_MAP["pressure"]).value, 110000.0, rel_tol=1e-12)
    assert math.isclose(convert_to_si(1.0, "cP", DIM_MAP["dynamic_viscosity"]).value, 1e-3, rel_tol=1e-12)
    assert math.isclose(convert_to_si(10.0, "cSt", DIM_MAP["kinematic_viscosity"]).value, 1e-5, rel_tol=1e-12)
    assert math.isclose(convert_to_si(26.1, "mN/m", DIM_MAP["surface_tension"]).value, 0.0261, rel_tol=1e-12)
    assert math.isclose(convert_to_si(10.0, "ns", DIM_MAP["time"]).value, 1e-8, rel_tol=1e-12)
    assert math.isclose(convert_to_si(10.0, "μs", DIM_MAP["time"]).value, 1e-5, rel_tol=1e-12)
    assert math.isclose(convert_to_si(500.0, "g/s", DIM_MAP["mass_flow_rate"]).value, 0.5, rel_tol=1e-12)
    assert math.isclose(convert_to_si(10.0, "cm²/s", DIM_MAP["discharge_2d"]).value, 1e-3, rel_tol=1e-12)


def test_dimension_mismatch_rejected():
    with pytest.raises(DimError):
        convert_to_si(1e-5, "Pa·s", DIM_MAP["kinematic_viscosity"])
    with pytest.raises(DimError):
        convert_to_si(1.82e-5, "m²/s", DIM_MAP["dynamic_viscosity"])
    with pytest.raises(DimError):
        convert_to_si(1.0, "Pa", DIM_MAP["velocity"])


def test_algebraic_derivations():
    mu = convert_to_si(1.0, "cP")
    rho = convert_to_si(1000.0, "kg/m³")
    nu = derive_kinematic_viscosity(mu, rho)
    assert nu.dim == DIM_MAP["kinematic_viscosity"]
    assert math.isclose(nu.value, 1e-6, rel_tol=1e-12)

    u = derive_velocity_from_reynolds(20000.0, convert_to_si(10.0, "cSt"), convert_to_si(200.0, "mm"))
    assert math.isclose(u.value, 1.0, rel_tol=1e-12)

    nu2 = derive_viscosity_from_reynolds(1000.0, convert_to_si(1.0, "m/s"), convert_to_si(0.1, "m"))
    assert math.isclose(nu2.value, 1e-4, rel_tol=1e-12)

    with pytest.raises(DimError):
        derive_dynamic_pressure(convert_to_si(1.0, "m2/s2"), None)
    dp = derive_dynamic_pressure(convert_to_si(2.0, "m2/s2"), rho)
    assert math.isclose(dp.value, 2000.0, rel_tol=1e-12)


def test_parse_quantity_and_solver_dims():
    q = parse_quantity_text("1.82 × 10⁻⁵ Pa·s")
    assert math.isclose(q.value, 1.82e-5, rel_tol=1e-9)
    assert q.dim == DIM_MAP["dynamic_viscosity"]
    assert expected_field_dimension("p", "pisoFoam") == (0, 2, -2, 0, 0, 0, 0)
    assert expected_field_dimension("p", "rhoSimpleFoam") == (1, -1, -2, 0, 0, 0, 0)
    assert expected_field_dimension("h", "shallowWaterFoam") == (0, 1, 0, 0, 0, 0, 0)
    assert expected_field_dimension("h", "rhoSimpleFoam") == (0, 2, -2, 0, 0, 0, 0)


def test_dimensionless_discrete_count_units_and_si_variants() -> None:
    for u in ("cells", "cell", "steps", "time steps", "iterations", "unitless", "mass fraction"):
        q = convert_to_si(20.0, u, DIM_MAP["dimensionless"])
        assert q.value == 20.0
    assert math.isclose(convert_to_si(1005.0, "J/kg/K").value, 1005.0)
    assert math.isclose(convert_to_si(1e-5, "m2 s-1", DIM_MAP["kinematic_viscosity"]).value, 1e-5)
    # Must still reject real dimensional mismatch!
    with pytest.raises(DimError):
        convert_to_si(20.0, "cells", DIM_MAP["length"])


def test_molar_mass_and_thermal_expansion_units() -> None:
    q = convert_to_si(28.9, "kg/kmol", DIM_MAP["molar_mass"])
    assert math.isclose(q.value, 0.0289, rel_tol=1e-9)
    q2 = convert_to_si(18.0, "g/mol", DIM_MAP["molar_mass"])
    assert math.isclose(q2.value, 0.018, rel_tol=1e-9)
    qb = convert_to_si(0.0033, "1/K", DIM_MAP["thermal_expansion"])
    assert math.isclose(qb.value, 0.0033, rel_tol=1e-9)
