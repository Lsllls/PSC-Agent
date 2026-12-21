"""7-D SI dimensional algebra, unit conversion, and OpenFOAM dimension header checker.

Exponent order follows the SI brochure and OpenFOAM native convention:
    [kg, m, s, K, mol, A, cd]  ==  [M, L, T, Theta, N, I, J]
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

SIDimTuple = tuple[int, int, int, int, int, int, int]


class DimError(ValueError):
    """Raised on incompatible SI dimensions or unknown/malformed physical units."""


@dataclass(frozen=True)
class SIDimension:
    """Seven-dimensional SI base exponent vector matching OpenFOAM `dimensions [...]`."""

    exponents: SIDimTuple

    def __post_init__(self) -> None:
        if len(self.exponents) != 7 or not all(isinstance(v, int) for v in self.exponents):
            raise DimError(f"Expected 7 integer SI exponents, got {self.exponents!r}")

    def __mul__(self, other: SIDimension) -> SIDimension:
        return SIDimension(tuple(a + b for a, b in zip(self.exponents, other.exponents, strict=True)))

    def __truediv__(self, other: SIDimension) -> SIDimension:
        return SIDimension(tuple(a - b for a, b in zip(self.exponents, other.exponents, strict=True)))

    def __pow__(self, power: int) -> SIDimension:
        if not isinstance(power, int):
            raise DimError(f"Integer power required for SI dimension, got {power!r}")
        return SIDimension(tuple(a * power for a in self.exponents))

    def to_openfoam(self) -> str:
        return "[" + " ".join(str(x) for x in self.exponents) + "]"

    @property
    def is_dimensionless(self) -> bool:
        return self.exponents == (0, 0, 0, 0, 0, 0, 0)


@dataclass(frozen=True)
class SIQuantity:
    """Numeric value normalized to base SI units with exact 7-D dimension."""

    value: float
    dim: SIDimension
    raw_unit: str = ""

    def __mul__(self, other: SIQuantity) -> SIQuantity:
        return SIQuantity(self.value * other.value, self.dim * other.dim)

    def __truediv__(self, other: SIQuantity) -> SIQuantity:
        if other.value == 0.0:
            raise DimError("Division by zero in SI dimensional algebra")
        return SIQuantity(self.value / other.value, self.dim / other.dim)

    def __add__(self, other: SIQuantity) -> SIQuantity:
        if self.dim != other.dim:
            raise DimError(f"Cannot add incompatible SI dimensions: {self.dim.to_openfoam()} vs {other.dim.to_openfoam()}")
        return SIQuantity(self.value + other.value, self.dim)


# Canonical physical quantity dimensions in OpenFOAM order [M, L, T, Theta, N, I, J]
DIM_DIMENSIONLESS = SIDimension((0, 0, 0, 0, 0, 0, 0))
DIM_MASS = SIDimension((1, 0, 0, 0, 0, 0, 0))
DIM_LENGTH = SIDimension((0, 1, 0, 0, 0, 0, 0))
DIM_AREA = SIDimension((0, 2, 0, 0, 0, 0, 0))
DIM_VOLUME = SIDimension((0, 3, 0, 0, 0, 0, 0))
DIM_TIME = SIDimension((0, 0, 1, 0, 0, 0, 0))
DIM_TEMPERATURE = SIDimension((0, 0, 0, 1, 0, 0, 0))
DIM_VELOCITY = SIDimension((0, 1, -1, 0, 0, 0, 0))
DIM_ACCELERATION = SIDimension((0, 1, -2, 0, 0, 0, 0))
DIM_DENSITY = SIDimension((1, -3, 0, 0, 0, 0, 0))
DIM_PRESSURE = SIDimension((1, -1, -2, 0, 0, 0, 0))
DIM_KINEMATIC_PRESSURE = SIDimension((0, 2, -2, 0, 0, 0, 0))
DIM_DYNAMIC_VISCOSITY = SIDimension((1, -1, -1, 0, 0, 0, 0))
DIM_KINEMATIC_VISCOSITY = SIDimension((0, 2, -1, 0, 0, 0, 0))
DIM_MASS_FLOW = SIDimension((1, 0, -1, 0, 0, 0, 0))
DIM_VOL_FLOW = SIDimension((0, 3, -1, 0, 0, 0, 0))
DIM_DISCHARGE_2D = SIDimension((0, 2, -1, 0, 0, 0, 0))  # hU in shallowWaterFoam
DIM_SURFACE_TENSION = SIDimension((1, 0, -2, 0, 0, 0, 0))  # N/m = kg/s^2
DIM_TKE = SIDimension((0, 2, -2, 0, 0, 0, 0))            # k
DIM_EPSILON = SIDimension((0, 2, -3, 0, 0, 0, 0))        # epsilon
DIM_OMEGA = SIDimension((0, 0, -1, 0, 0, 0, 0))          # omega
DIM_ENTHALPY = SIDimension((0, 2, -2, 0, 0, 0, 0))       # h, e
DIM_CP = SIDimension((0, 2, -2, -1, 0, 0, 0))            # J/(kg·K)
DIM_THERMAL_EXP = SIDimension((0, 0, 0, -1, 0, 0, 0))    # beta [1/K]
DIM_CONDUCTIVITY = SIDimension((1, 1, -3, -1, 0, 0, 0))  # W/(m·K)
DIM_HEAT_RELEASE = SIDimension((1, -1, -3, 0, 0, 0, 0))  # Qdot [W/m^3]
DIM_MOL_WEIGHT = SIDimension((1, 0, 0, 0, -1, 0, 0))     # kg/mol
DIM_FORCE = SIDimension((1, 1, -2, 0, 0, 0, 0))          # N
DIM_POWER = SIDimension((1, 2, -3, 0, 0, 0, 0))          # W
DIM_ANGLE = DIM_DIMENSIONLESS

DIM_MAP: dict[str, SIDimension] = {
    "dimensionless": DIM_DIMENSIONLESS,
    "mass": DIM_MASS,
    "length": DIM_LENGTH,
    "area": DIM_AREA,
    "volume": DIM_VOLUME,
    "time": DIM_TIME,
    "temperature": DIM_TEMPERATURE,
    "velocity": DIM_VELOCITY,
    "acceleration": DIM_ACCELERATION,
    "density": DIM_DENSITY,
    "pressure": DIM_PRESSURE,
    "kinematic_pressure": DIM_KINEMATIC_PRESSURE,
    "dynamic_viscosity": DIM_DYNAMIC_VISCOSITY,
    "kinematic_viscosity": DIM_KINEMATIC_VISCOSITY,
    "mass_flow_rate": DIM_MASS_FLOW,
    "volume_flow_rate": DIM_VOL_FLOW,
    "discharge_2d": DIM_DISCHARGE_2D,
    "surface_tension": DIM_SURFACE_TENSION,
    "k": DIM_TKE,
    "epsilon": DIM_EPSILON,
    "omega": DIM_OMEGA,
    "nut": DIM_KINEMATIC_VISCOSITY,
    "nuTilda": DIM_KINEMATIC_VISCOSITY,
    "enthalpy": DIM_ENTHALPY,
    "cp": DIM_CP,
    "thermal_expansion": DIM_THERMAL_EXP,
    "thermal_conductivity": DIM_CONDUCTIVITY,
    "heat_release": DIM_HEAT_RELEASE,
    "alphat_comp": DIM_DYNAMIC_VISCOSITY,
    "alphat_incomp": DIM_KINEMATIC_VISCOSITY,
    "molar_mass": DIM_MOL_WEIGHT,
    "mol_weight": DIM_MOL_WEIGHT,
    "angle": DIM_ANGLE,
}

# Canonical OpenFOAM field dimensions by solver class
FIELD_BASE_DIMS: dict[str, SIDimTuple] = {
    "U": DIM_VELOCITY.exponents,
    "T": DIM_TEMPERATURE.exponents,
    "rho": DIM_DENSITY.exponents,
    "k": DIM_TKE.exponents,
    "epsilon": DIM_EPSILON.exponents,
    "omega": DIM_OMEGA.exponents,
    "nut": DIM_KINEMATIC_VISCOSITY.exponents,
    "nuTilda": DIM_KINEMATIC_VISCOSITY.exponents,
    "alpha.water": DIM_DIMENSIONLESS.exponents,
    "alpha.fuel": DIM_DIMENSIONLESS.exponents,
    "CH4": DIM_DIMENSIONLESS.exponents,
    "O2": DIM_DIMENSIONLESS.exponents,
    "N2": DIM_DIMENSIONLESS.exponents,
    "CO2": DIM_DIMENSIONLESS.exponents,
    "H2O": DIM_DIMENSIONLESS.exponents,
    "Ydefault": DIM_DIMENSIONLESS.exponents,
    "Qdot": DIM_HEAT_RELEASE.exponents,
    "h": DIM_LENGTH.exponents,        # Note: in shallowWaterFoam h is depth [m]; in compressible solvers h is enthalpy
    "h0": DIM_LENGTH.exponents,
    "hTotal": DIM_LENGTH.exponents,
    "hU": DIM_DISCHARGE_2D.exponents,
}

INCOMPRESSIBLE_KINEMATIC_P_SOLVERS = frozenset({"pisoFoam", "pimpleFoam"})
DYNAMIC_P_SOLVERS = frozenset({"buoyantFoam", "interFoam", "reactingFoam", "rhoCentralFoam", "rhoSimpleFoam"})


def expected_field_dimension(field_name: str, solver: str) -> SIDimTuple | None:
    """Return expected 7-D SI exponent tuple for an OpenFOAM field given the solver."""
    if field_name in ("p", "p_rgh"):
        if solver in INCOMPRESSIBLE_KINEMATIC_P_SOLVERS:
            return DIM_KINEMATIC_PRESSURE.exponents
        if solver in DYNAMIC_P_SOLVERS:
            return DIM_PRESSURE.exponents
    if field_name == "h":
        return DIM_LENGTH.exponents if solver == "shallowWaterFoam" else DIM_ENTHALPY.exponents
    if field_name == "alphat":
        if solver in {"reactingFoam", "rhoCentralFoam", "rhoSimpleFoam", "buoyantFoam"}:
            return DIM_DYNAMIC_VISCOSITY.exponents
        return DIM_KINEMATIC_VISCOSITY.exponents
    if field_name.startswith("alpha."):
        return DIM_DIMENSIONLESS.exponents
    return FIELD_BASE_DIMS.get(field_name)


# Unit registry: normalized string -> (scale_to_si, offset_before_scale, SIDimension)
# value_si = (raw_value + offset) * scale
_UNIT_TABLE: dict[str, tuple[float, float, SIDimension]] = {
    # Dimensionless & discrete counts
    "": (1.0, 0.0, DIM_DIMENSIONLESS),
    "1": (1.0, 0.0, DIM_DIMENSIONLESS),
    "-": (1.0, 0.0, DIM_DIMENSIONLESS),
    "cell": (1.0, 0.0, DIM_DIMENSIONLESS),
    "cells": (1.0, 0.0, DIM_DIMENSIONLESS),
    "step": (1.0, 0.0, DIM_DIMENSIONLESS),
    "steps": (1.0, 0.0, DIM_DIMENSIONLESS),
    "timestep": (1.0, 0.0, DIM_DIMENSIONLESS),
    "timesteps": (1.0, 0.0, DIM_DIMENSIONLESS),
    "time step": (1.0, 0.0, DIM_DIMENSIONLESS),
    "time steps": (1.0, 0.0, DIM_DIMENSIONLESS),
    "iter": (1.0, 0.0, DIM_DIMENSIONLESS),
    "iters": (1.0, 0.0, DIM_DIMENSIONLESS),
    "iteration": (1.0, 0.0, DIM_DIMENSIONLESS),
    "iterations": (1.0, 0.0, DIM_DIMENSIONLESS),
    "cycle": (1.0, 0.0, DIM_DIMENSIONLESS),
    "cycles": (1.0, 0.0, DIM_DIMENSIONLESS),
    "layer": (1.0, 0.0, DIM_DIMENSIONLESS),
    "layers": (1.0, 0.0, DIM_DIMENSIONLESS),
    "node": (1.0, 0.0, DIM_DIMENSIONLESS),
    "nodes": (1.0, 0.0, DIM_DIMENSIONLESS),
    "face": (1.0, 0.0, DIM_DIMENSIONLESS),
    "faces": (1.0, 0.0, DIM_DIMENSIONLESS),
    "count": (1.0, 0.0, DIM_DIMENSIONLESS),
    "ratio": (1.0, 0.0, DIM_DIMENSIONLESS),
    "post": (1.0, 0.0, DIM_DIMENSIONLESS),
    "posts": (1.0, 0.0, DIM_DIMENSIONLESS),
    "pass": (1.0, 0.0, DIM_DIMENSIONLESS),
    "passes": (1.0, 0.0, DIM_DIMENSIONLESS),
    "level": (1.0, 0.0, DIM_DIMENSIONLESS),
    "levels": (1.0, 0.0, DIM_DIMENSIONLESS),
    "region": (1.0, 0.0, DIM_DIMENSIONLESS),
    "regions": (1.0, 0.0, DIM_DIMENSIONLESS),
    "patch": (1.0, 0.0, DIM_DIMENSIONLESS),
    "patches": (1.0, 0.0, DIM_DIMENSIONLESS),
    "block": (1.0, 0.0, DIM_DIMENSIONLESS),
    "blocks": (1.0, 0.0, DIM_DIMENSIONLESS),
    "zone": (1.0, 0.0, DIM_DIMENSIONLESS),
    "zones": (1.0, 0.0, DIM_DIMENSIONLESS),
    "component": (1.0, 0.0, DIM_DIMENSIONLESS),
    "components": (1.0, 0.0, DIM_DIMENSIONLESS),
    "species": (1.0, 0.0, DIM_DIMENSIONLESS),
    "point": (1.0, 0.0, DIM_DIMENSIONLESS),
    "points": (1.0, 0.0, DIM_DIMENSIONLESS),
    "vertex": (1.0, 0.0, DIM_DIMENSIONLESS),
    "vertices": (1.0, 0.0, DIM_DIMENSIONLESS),
    "obstacle": (1.0, 0.0, DIM_DIMENSIONLESS),
    "obstacles": (1.0, 0.0, DIM_DIMENSIONLESS),
    "row": (1.0, 0.0, DIM_DIMENSIONLESS),
    "rows": (1.0, 0.0, DIM_DIMENSIONLESS),
    "column": (1.0, 0.0, DIM_DIMENSIONLESS),
    "columns": (1.0, 0.0, DIM_DIMENSIONLESS),
    "rad": (1.0, 0.0, DIM_DIMENSIONLESS),
    "radian": (1.0, 0.0, DIM_DIMENSIONLESS),
    "radians": (1.0, 0.0, DIM_DIMENSIONLESS),
    "deg": (math.pi / 180.0, 0.0, DIM_DIMENSIONLESS),
    "degree": (math.pi / 180.0, 0.0, DIM_DIMENSIONLESS),
    "degrees": (math.pi / 180.0, 0.0, DIM_DIMENSIONLESS),
    "°": (math.pi / 180.0, 0.0, DIM_DIMENSIONLESS),
    "%": (0.01, 0.0, DIM_DIMENSIONLESS),
    # Length
    "m": (1.0, 0.0, DIM_LENGTH),
    "meter": (1.0, 0.0, DIM_LENGTH),
    "meters": (1.0, 0.0, DIM_LENGTH),
    "metre": (1.0, 0.0, DIM_LENGTH),
    "metres": (1.0, 0.0, DIM_LENGTH),
    "km": (1000.0, 0.0, DIM_LENGTH),
    "dm": (0.1, 0.0, DIM_LENGTH),
    "cm": (0.01, 0.0, DIM_LENGTH),
    "mm": (1e-3, 0.0, DIM_LENGTH),
    "um": (1e-6, 0.0, DIM_LENGTH),
    "μm": (1e-6, 0.0, DIM_LENGTH),
    "nm": (1e-9, 0.0, DIM_LENGTH),
    "in": (0.0254, 0.0, DIM_LENGTH),
    "ft": (0.3048, 0.0, DIM_LENGTH),
    # Area / Volume
    "m2": (1.0, 0.0, DIM_AREA),
    "cm2": (1e-4, 0.0, DIM_AREA),
    "mm2": (1e-6, 0.0, DIM_AREA),
    "m3": (1.0, 0.0, DIM_VOLUME),
    "l": (1e-3, 0.0, DIM_VOLUME),
    "L": (1e-3, 0.0, DIM_VOLUME),
    "cm3": (1e-6, 0.0, DIM_VOLUME),
    # Mass
    "kg": (1.0, 0.0, DIM_MASS),
    "g": (1e-3, 0.0, DIM_MASS),
    "mg": (1e-6, 0.0, DIM_MASS),
    # Time
    "s": (1.0, 0.0, DIM_TIME),
    "sec": (1.0, 0.0, DIM_TIME),
    "second": (1.0, 0.0, DIM_TIME),
    "seconds": (1.0, 0.0, DIM_TIME),
    "ms": (1e-3, 0.0, DIM_TIME),
    "us": (1e-6, 0.0, DIM_TIME),
    "μs": (1e-6, 0.0, DIM_TIME),
    "ns": (1e-9, 0.0, DIM_TIME),
    "min": (60.0, 0.0, DIM_TIME),
    "minute": (60.0, 0.0, DIM_TIME),
    "minutes": (60.0, 0.0, DIM_TIME),
    "h": (3600.0, 0.0, DIM_TIME),
    "hr": (3600.0, 0.0, DIM_TIME),
    "hour": (3600.0, 0.0, DIM_TIME),
    "hours": (3600.0, 0.0, DIM_TIME),
    # Temperature (absolute & affine)
    "K": (1.0, 0.0, DIM_TEMPERATURE),
    "degC": (1.0, 273.15, DIM_TEMPERATURE),
    "°C": (1.0, 273.15, DIM_TEMPERATURE),
    "C": (1.0, 273.15, DIM_TEMPERATURE),
    "degF": (5.0 / 9.0, 459.67, DIM_TEMPERATURE),
    "°F": (5.0 / 9.0, 459.67, DIM_TEMPERATURE),
    "1/K": (1.0, 0.0, DIM_THERMAL_EXP),
    "K-1": (1.0, 0.0, DIM_THERMAL_EXP),
    # Velocity
    "m/s": (1.0, 0.0, DIM_VELOCITY),
    "m s-1": (1.0, 0.0, DIM_VELOCITY),
    "cm/s": (0.01, 0.0, DIM_VELOCITY),
    "mm/s": (1e-3, 0.0, DIM_VELOCITY),
    "km/h": (1.0 / 3.6, 0.0, DIM_VELOCITY),
    # Acceleration
    "m/s2": (1.0, 0.0, DIM_ACCELERATION),
    "m s-2": (1.0, 0.0, DIM_ACCELERATION),
    # Density
    "kg/m3": (1.0, 0.0, DIM_DENSITY),
    "kg m-3": (1.0, 0.0, DIM_DENSITY),
    "g/cm3": (1000.0, 0.0, DIM_DENSITY),
    "g/L": (1.0, 0.0, DIM_DENSITY),
    # Dynamic pressure
    "Pa": (1.0, 0.0, DIM_PRESSURE),
    "kPa": (1e3, 0.0, DIM_PRESSURE),
    "MPa": (1e6, 0.0, DIM_PRESSURE),
    "bar": (1e5, 0.0, DIM_PRESSURE),
    "mbar": (100.0, 0.0, DIM_PRESSURE),
    "atm": (101325.0, 0.0, DIM_PRESSURE),
    "N/m2": (1.0, 0.0, DIM_PRESSURE),
    "kg/(m*s2)": (1.0, 0.0, DIM_PRESSURE),
    # Kinematic pressure / specific energy / TKE
    "m2/s2": (1.0, 0.0, DIM_KINEMATIC_PRESSURE),
    "m2 s-2": (1.0, 0.0, DIM_KINEMATIC_PRESSURE),
    "J/kg": (1.0, 0.0, DIM_KINEMATIC_PRESSURE),
    "kJ/kg": (1e3, 0.0, DIM_KINEMATIC_PRESSURE),
    # Dynamic viscosity
    "Pa*s": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "Pa.s": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "Pa s": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "mPa*s": (1e-3, 0.0, DIM_DYNAMIC_VISCOSITY),
    "cP": (1e-3, 0.0, DIM_DYNAMIC_VISCOSITY),
    "P": (0.1, 0.0, DIM_DYNAMIC_VISCOSITY),
    "kg/(m*s)": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "kg/(m s)": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "kg/m/s": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "kg m-1 s-1": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    "N*s/m2": (1.0, 0.0, DIM_DYNAMIC_VISCOSITY),
    # Kinematic viscosity / 2D discharge hU
    "m2/s": (1.0, 0.0, DIM_KINEMATIC_VISCOSITY),
    "m2 s-1": (1.0, 0.0, DIM_KINEMATIC_VISCOSITY),
    "cm2/s": (1e-4, 0.0, DIM_KINEMATIC_VISCOSITY),
    "mm2/s": (1e-6, 0.0, DIM_KINEMATIC_VISCOSITY),
    "St": (1e-4, 0.0, DIM_KINEMATIC_VISCOSITY),
    "cSt": (1e-6, 0.0, DIM_KINEMATIC_VISCOSITY),
    # Flow rates
    "kg/s": (1.0, 0.0, DIM_MASS_FLOW),
    "g/s": (1e-3, 0.0, DIM_MASS_FLOW),
    "kg/min": (1.0 / 60.0, 0.0, DIM_MASS_FLOW),
    "kg/h": (1.0 / 3600.0, 0.0, DIM_MASS_FLOW),
    "m3/s": (1.0, 0.0, DIM_VOL_FLOW),
    "L/s": (1e-3, 0.0, DIM_VOL_FLOW),
    "L/min": (1e-3 / 60.0, 0.0, DIM_VOL_FLOW),
    # Surface tension
    "N/m": (1.0, 0.0, DIM_SURFACE_TENSION),
    "mN/m": (1e-3, 0.0, DIM_SURFACE_TENSION),
    "dyn/cm": (1e-3, 0.0, DIM_SURFACE_TENSION),
    # Turbulence rates
    "m2/s3": (1.0, 0.0, DIM_EPSILON),
    "1/s": (1.0, 0.0, DIM_OMEGA),
    "s-1": (1.0, 0.0, DIM_OMEGA),
    # Specific heat & conductivity
    "J/(kg*K)": (1.0, 0.0, DIM_CP),
    "J/(kg K)": (1.0, 0.0, DIM_CP),
    "J/kg/K": (1.0, 0.0, DIM_CP),
    "kJ/(kg*K)": (1e3, 0.0, DIM_CP),
    "kJ/(kg K)": (1e3, 0.0, DIM_CP),
    "W/(m*K)": (1.0, 0.0, DIM_CONDUCTIVITY),
    "W/(m K)": (1.0, 0.0, DIM_CONDUCTIVITY),
    "W/m/K": (1.0, 0.0, DIM_CONDUCTIVITY),
    # Molar mass
    "kg/mol": (1.0, 0.0, DIM_MOL_WEIGHT),
    "kg mol-1": (1.0, 0.0, DIM_MOL_WEIGHT),
    "kg/kmol": (1e-3, 0.0, DIM_MOL_WEIGHT),
    "kg kmol-1": (1e-3, 0.0, DIM_MOL_WEIGHT),
    "g/mol": (1e-3, 0.0, DIM_MOL_WEIGHT),
    "g mol-1": (1e-3, 0.0, DIM_MOL_WEIGHT),
    # Force / power
    "N": (1.0, 0.0, DIM_FORCE),
    "W": (1.0, 0.0, DIM_POWER),
    "W/m3": (1.0, 0.0, DIM_HEAT_RELEASE),
}


def normalize_unit_string(unit: str) -> str:
    """Normalize unicode superscripts, middle dots, and minus signs in a unit label."""
    u = unit.strip()
    if u.lower() in (
        "", "1", "-", "dimensionless", "unitless", "none", "n/a", "无量纲",
        "mass fraction", "volume fraction", "mole fraction",
        "direction", "unit vector", "unit_vector", "normal", "axis",
    ):
        return ""
    replacements = {
        "²": "2",
        "³": "3",
        "¹": "1",
        "⁻": "-",
        "−": "-",
        "–": "-",
        "·": "*",
        "⋅": "*",
        "•": "*",
        "×": "*",
        "^": "",
        "µ": "μ",
        "℃": "°C",
        "℉": "°F",
        " ": " ",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        u = u.replace(old, new)
    u = re.sub(r"\s*/\s*", "/", u)
    u = re.sub(r"\s*\*\s*", "*", u)
    u = re.sub(r"\s+", " ", u).strip()
    return u


def convert_to_si(value: float, unit: str, expected_dim: SIDimension | None = None) -> SIQuantity:
    """Convert `(value, unit)` to base SI units and optionally check dimensional compatibility."""
    if not math.isfinite(value):
        raise DimError(f"Non-finite numeric value: {value}")
    norm = normalize_unit_string(unit)
    if norm not in _UNIT_TABLE:
        # Handle slight variations like "Pa s" vs "Pa*s" or "m s-1" vs "m/s"
        alt = norm.replace(" ", "*")
        if alt in _UNIT_TABLE:
            norm = alt
        else:
            raise DimError(f"Unsupported or unknown physical unit: {unit!r} (normalized: {norm!r})")
    scale, offset, dim = _UNIT_TABLE[norm]
    si_val = (value + offset) * scale
    if expected_dim is not None and dim != expected_dim:
        raise DimError(
            f"SI dimension mismatch for unit {unit!r}: got {dim.to_openfoam()}, "
            f"expected {expected_dim.to_openfoam()}"
        )
    return SIQuantity(value=si_val, dim=dim, raw_unit=unit)


_NUMBER_RE = re.compile(
    r"(?P<num>[-+−]?(?:\d+(?:\.\d*)?|\.\d+)(?:(?:[eE][-+]?\d+)|(?:\s*[×xX]\s*10\s*\^?\s*\{?\s*[-+−]?\d+\s*\}?))?)"
)


def parse_number_token(text: str) -> float:
    """Parse ASCII or unicode scientific-notation number from verbatim prompt text."""
    s = text.strip()
    s = s.replace("−", "-").replace("–", "-").replace(" ", "").replace("\u00a0", "")
    # Convert unicode superscripts after 10 into caret form
    sup_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    s = re.sub(
        r"\s*([×xX])\s*10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        lambda m: "e" + m.group(2).translate(sup_map),
        s,
    )
    s = re.sub(r"\s*[×xX]\s*10\s*\^?\s*\{?\s*([-+]?\d+)\s*\}?", r"e\1", s)
    s = s.replace(",", "")
    return float(s)


def parse_quantity_text(text: str, expected_dim: SIDimension | None = None) -> SIQuantity:
    """Extract numeric literal and trailing unit from a short span like '1.82e-5 Pa·s' or '25 °C'."""
    cleaned = text.strip()
    # Replace unicode superscript exponent on 10 before matching
    sup_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    pre = re.sub(
        r"\s*([×xX])\s*10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)",
        lambda m: "e" + m.group(2).translate(sup_map),
        cleaned,
    )
    m = _NUMBER_RE.search(pre)
    if not m:
        raise DimError(f"No numeric literal found in span: {text!r}")
    val = parse_number_token(m.group("num"))
    tail = pre[m.end() :].strip().rstrip(".,;:()[]{}")
    # Only keep the first unit token(s) before prose words (including reciprocal units like 1/K, 1/s)
    unit_match = re.match(
        r"^(°[CF]|℃|℉|[°%]|1\s*/\s*(?:\([A-Za-zμµ][^)]*\)|[A-Za-zμµ]+(?:[\^²³¹⁻0-9/\*·⋅\.\-]*[A-Za-z0-9²³¹]*)?)|[A-Za-zμµ]+(?:[\^²³¹⁻0-9/\*·⋅\.\-\(\)]*[A-Za-z0-9²³¹\)]*)?)",
        tail,
    )
    unit = unit_match.group(1) if unit_match else ""
    if unit.lower() in {"in", "at", "of", "to", "and", "or", "with", "for", "by", "from", "steps", "step", "cells", "cell"}:
        # Careful: avoid confusing English preposition "in" with inches unless standalone
        if unit.lower() != "in" or tail.lower().startswith(("in the", "in +", "in -", "in a", "in both")):
            unit = ""
    return convert_to_si(val, unit, expected_dim=expected_dim)


def dimensions_match(actual: SIDimTuple | list[int], expected: SIDimTuple | list[int]) -> bool:
    return len(actual) == 7 and len(expected) == 7 and all(int(a) == int(b) for a, b in zip(actual, expected, strict=True))


# --- Deterministic algebraic derivation rules (provenance == DERIVED) ---

def derive_kinematic_viscosity(mu: SIQuantity, rho: SIQuantity) -> SIQuantity:
    """Derive nu = mu / rho and verify [0 2 -1 0 0 0 0]."""
    if mu.dim != DIM_DYNAMIC_VISCOSITY:
        raise DimError(f"mu must have dynamic viscosity dim, got {mu.dim.to_openfoam()}")
    if rho.dim != DIM_DENSITY or rho.value <= 0.0:
        raise DimError(f"rho must be positive density, got {rho}")
    if mu.value <= 0.0:
        raise DimError(f"mu must be positive, got {mu.value}")
    nu = mu / rho
    assert nu.dim == DIM_KINEMATIC_VISCOSITY
    return SIQuantity(nu.value, nu.dim, raw_unit="m2/s")


def derive_velocity_from_reynolds(re_val: float, nu: SIQuantity, length: SIQuantity) -> SIQuantity:
    """Derive U = Re * nu / L and verify [0 1 -1 0 0 0 0]."""
    if re_val <= 0.0 or nu.value <= 0.0 or length.value <= 0.0:
        raise DimError("Re, nu, and L must all be strictly positive")
    if nu.dim != DIM_KINEMATIC_VISCOSITY or length.dim != DIM_LENGTH:
        raise DimError("Invalid dimensions for Re = U * L / nu")
    res = SIQuantity(re_val, DIM_DIMENSIONLESS) * nu / length
    assert res.dim == DIM_VELOCITY
    return SIQuantity(res.value, res.dim, raw_unit="m/s")


def derive_viscosity_from_reynolds(re_val: float, velocity: SIQuantity, length: SIQuantity) -> SIQuantity:
    """Derive nu = U * L / Re and verify [0 2 -1 0 0 0 0]."""
    if re_val <= 0.0 or velocity.value <= 0.0 or length.value <= 0.0:
        raise DimError("Re, U, and L must all be strictly positive")
    if velocity.dim != DIM_VELOCITY or length.dim != DIM_LENGTH:
        raise DimError("Invalid dimensions for nu = U * L / Re")
    res = velocity * length / SIQuantity(re_val, DIM_DIMENSIONLESS)
    assert res.dim == DIM_KINEMATIC_VISCOSITY
    return SIQuantity(res.value, res.dim, raw_unit="m2/s")


def derive_dynamic_pressure(kinematic_p: SIQuantity, rho: SIQuantity | None) -> SIQuantity:
    """Convert kinematic pressure p/rho [m2/s2] to Pa [kg/(m·s2)] strictly requiring rho credential."""
    if rho is None:
        raise DimError("Missing verified density credential (rho) required to convert kinematic pressure to Pa")
    if kinematic_p.dim != DIM_KINEMATIC_PRESSURE:
        raise DimError(f"Expected kinematic pressure dim, got {kinematic_p.dim.to_openfoam()}")
    if rho.dim != DIM_DENSITY or rho.value <= 0.0:
        raise DimError(f"Expected positive density dim, got {rho}")
    res = kinematic_p * rho
    assert res.dim == DIM_PRESSURE
    return SIQuantity(res.value, res.dim, raw_unit="Pa")
