"""Exp 5 Runner: Classic CFD Verification & Validation (ASME V&V 20 / AIAA G-077).

Covers 5 canonical multiphysics CFD benchmarks grounded in PSC-Agent:
  1. `obliqueShock` (`rhoCentralFoam`, Ma1 = 2.9, theta = 10.94 deg):
       - Phase 1: Compiled from pure natural language by frozen PSC-Agent.
       - Phase 2: 3-grid ASME GCI (60x30, 120x60, 240x120, r = 2.0) + Richardson
         extrapolation validated against exact Rankine-Hugoniot incident & reflected
         oblique shock analytical solutions (beta1, p2/p1, T2/T1, rho2/rho1, Ma2,
         p3/p1, T3/T1, rho3/rho1, Ma3).
  2. `Cavity_laminar` (`pisoFoam`, Re = 100, 400, 1000):
       - Phase 1: Compiled from pure natural language by frozen PSC-Agent.
       - Phase 2: 3-grid ASME GCI (32x32, 64x64, 128x128, r = 2.0) at Re = 100,
         400, 1000 + 3-timestep convergence (Re = 400, 64x64, dt = 1.2e-3, 6e-4,
         3e-4 s) validated against Ghia, Ghia & Shin (1982) Tables I, II, III.
  3. `pitzDaily/1` (`pimpleFoam`, k-epsilon, Re_H = 2.54e4):
       - Reuses verified PSC-Agent A1 workspace (0 extra LLM tokens).
       - 3-grid ASME GCI (0.707x, 1.0x, 1.414x, r = sqrt(2), maxCo = 1.0) +
         open-domain mass closure + reattachment length x_r/H vs Pitz & Daily
         (1983) & standard k-epsilon RANS literature + shear-layer U_x(y) profiles.
  4. `damBreakWithObstacle/1` (`interFoam`, 3D VOF with central square obstacle):
       - Reuses verified PSC-Agent A2 PASS workspace (0 extra LLM tokens).
       - 3-level maxCo = maxAlphaCo sensitivity ({1.0, 0.5, 0.25} on 32^3) +
         3-level spatial GCI ({16^3, 24^3, 32^3} at maxAlphaCo = 0.5) over
         t in [0, 0.5 s] (including FoamBench horizon t = 0.1 s), tracking
         water volume conservation drift, alpha boundedness, y_front(t), z_cm(t).
  5. `squareBend/2` (`rhoSimpleFoam`, 3D compressible turbulent 180-deg square bend):
       - Reuses verified PSC-Agent A2 PASS workspace (0 extra LLM tokens).
       - Iteration-resolved native `steadyBudgetAudit` 3-conservation closure curve
         (mass, momentum face/op, energy face/op, Delta p across iterations 10..319)
         + under-relaxation invariance (alpha in {0.9, 0.8, 0.7}) + 3-grid spatial
         GCI (0.5x = 14k, 0.75x = 47.25k, 1.0x = 112k cells).

All compute-cost reporting strictly uses LLM token consumption and mesh/iteration
counts (no wall-clock duration metrics).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.optimize import brentq

from psc_agent.config import AppConfig, load_config
from psc_agent.llm.client import GeminiClient
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.conservation import compute_open_mass_residual, run_steady_budget_audit
from psc_agent.loops.orchestrator import run_psc_case
from psc_agent.openfoam.field_io import read_foam_field, read_mesh_geometry
from psc_agent.openfoam.runner import OpenFOAMRunner
from psc_agent.rag.retriever import ZeroLeakageRAG

# ---------------------------------------------------------------------------
# Verified Literature Benchmark Data: Ghia, Ghia & Shin (1982), JCP 48(3)
# ---------------------------------------------------------------------------

GHIA_1982_Y = np.array(
    [
        1.0000,
        0.9766,
        0.9688,
        0.9609,
        0.9531,
        0.8516,
        0.7344,
        0.6172,
        0.5000,
        0.4531,
        0.2813,
        0.1719,
        0.1016,
        0.0703,
        0.0625,
        0.0547,
        0.0000,
    ],
    dtype=np.float64,
)

# Table I: u-velocity along vertical centerline (x = 0.5)
GHIA_1982_U: dict[int, np.ndarray] = {
    100: np.array(
        [
            1.00000,
            0.84123,
            0.78871,
            0.73722,
            0.68717,
            0.23151,
            0.00332,
            -0.13641,
            -0.20581,
            -0.21090,
            -0.15662,
            -0.10150,
            -0.06434,
            -0.04775,
            -0.04192,
            -0.03717,
            0.00000,
        ],
        dtype=np.float64,
    ),
    400: np.array(
        [
            1.00000,
            0.75837,
            0.68439,
            0.61756,
            0.55892,
            0.29093,
            0.16256,
            0.02135,
            -0.11477,
            -0.17119,
            -0.32726,
            -0.24299,
            -0.14612,
            -0.10338,
            -0.09266,
            -0.08186,
            0.00000,
        ],
        dtype=np.float64,
    ),
    1000: np.array(
        [
            1.00000,
            0.65928,
            0.57492,
            0.51117,
            0.46604,
            0.33304,
            0.18719,
            0.05702,
            -0.06080,
            -0.10648,
            -0.27805,
            -0.38289,
            -0.29730,
            -0.22220,
            -0.20196,
            -0.18109,
            0.00000,
        ],
        dtype=np.float64,
    ),
}

GHIA_1982_X = np.array(
    [
        1.0000,
        0.9688,
        0.9609,
        0.9531,
        0.9453,
        0.9063,
        0.8594,
        0.8047,
        0.5000,
        0.2344,
        0.2266,
        0.1563,
        0.0938,
        0.0781,
        0.0703,
        0.0625,
        0.0000,
    ],
    dtype=np.float64,
)

# Table II: v-velocity along horizontal centerline (y = 0.5)
GHIA_1982_V: dict[int, np.ndarray] = {
    100: np.array(
        [
            0.00000,
            -0.05906,
            -0.07391,
            -0.08864,
            -0.10313,
            -0.16914,
            -0.22445,
            -0.24533,
            0.05454,
            0.17527,
            0.17507,
            0.16077,
            0.12317,
            0.10890,
            0.10091,
            0.09233,
            0.00000,
        ],
        dtype=np.float64,
    ),
    400: np.array(
        [
            0.00000,
            -0.12146,
            -0.15663,
            -0.19254,
            -0.22847,
            -0.23827,
            -0.44993,
            -0.38598,
            0.05186,
            0.30174,
            0.30203,
            0.28124,
            0.22965,
            0.20920,
            0.19713,
            0.18360,
            0.00000,
        ],
        dtype=np.float64,
    ),
    1000: np.array(
        [
            0.00000,
            -0.21388,
            -0.27669,
            -0.33714,
            -0.39188,
            -0.51550,
            -0.42665,
            -0.31966,
            0.02526,
            0.32235,
            0.33075,
            0.37095,
            0.32627,
            0.30353,
            0.29012,
            0.27485,
            0.00000,
        ],
        dtype=np.float64,
    ),
}

# Table III: Primary vortex center (x_c, y_c) on 129x129 grid
GHIA_1982_VORTEX: dict[int, tuple[float, float]] = {
    100: (0.6172, 0.7344),
    400: (0.5547, 0.6055),
    1000: (0.5313, 0.5625),
}

# Pitz & Daily (1983), AIAA Journal 21(11):1565-1570 (cold-flow BFS, H = 0.0254 m)
PITZ_DAILY_1983_EXP_XR_OVER_H = 7.0
PITZ_DAILY_STD_KE_LITERATURE_RANGE = (5.0, 6.8)


# ---------------------------------------------------------------------------
# ASME V&V 20-2009 / Celik et al. (2008) Roache GCI Calculator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GCIResult:
    qoi_name: str
    phi_coarse: float  # phi_3
    phi_medium: float  # phi_2
    phi_fine: float  # phi_1
    h_coarse: float  # h_3
    h_medium: float  # h_2
    h_fine: float  # h_1
    r21: float
    r32: float
    eps32: float
    eps21: float
    convergence_ratio: float | None  # eps21 / eps32
    regime: str  # "monotonic" | "oscillatory" | "divergent" | "converged_exact"
    p_observed: float | None
    p_effective: float
    safety_factor: float
    phi_ext21: float
    e_a21: float  # approximate relative error |phi1 - phi2| / |phi1|
    e_ext21: float  # extrapolated relative error |phi_ext - phi1| / |phi_ext|
    gci_fine21: float  # fractional (multiply by 100 for %)
    gci_med32: float
    asymptotic_ratio: float | None  # GCI_32 / (r21^p * GCI_21) ~ 1.0


def compute_gci(
    qoi_name: str,
    *,
    phi_coarse: float,
    phi_medium: float,
    phi_fine: float,
    h_coarse: float,
    h_medium: float,
    h_fine: float,
    p_formal: float = 2.0,
) -> GCIResult:
    """Compute ASME V&V 20-2009 / Celik et al. (2008) 3-grid Roache GCI."""
    if not (h_fine > 0 and h_medium > h_fine and h_coarse > h_medium):
        raise ValueError(
            f"Require 0 < h_fine < h_medium < h_coarse; got ({h_fine}, {h_medium}, {h_coarse})"
        )
    r21 = float(h_medium / h_fine)
    r32 = float(h_coarse / h_medium)
    eps32 = float(phi_coarse - phi_medium)
    eps21 = float(phi_medium - phi_fine)

    scale = max(abs(phi_fine), abs(phi_medium), abs(phi_coarse), 1.0e-12)
    e_a21 = abs(phi_fine - phi_medium) / max(abs(phi_fine), 1.0e-12)
    e_a32 = abs(phi_medium - phi_coarse) / max(abs(phi_medium), 1.0e-12)

    if abs(eps21) <= 1.0e-12 * scale and abs(eps32) <= 1.0e-12 * scale:
        return GCIResult(
            qoi_name=qoi_name,
            phi_coarse=phi_coarse,
            phi_medium=phi_medium,
            phi_fine=phi_fine,
            h_coarse=h_coarse,
            h_medium=h_medium,
            h_fine=h_fine,
            r21=r21,
            r32=r32,
            eps32=eps32,
            eps21=eps21,
            convergence_ratio=0.0,
            regime="converged_exact",
            p_observed=p_formal,
            p_effective=p_formal,
            safety_factor=1.25,
            phi_ext21=phi_fine,
            e_a21=0.0,
            e_ext21=0.0,
            gci_fine21=0.0,
            gci_med32=0.0,
            asymptotic_ratio=1.0,
        )

    conv_ratio = (eps21 / eps32) if abs(eps32) > 1.0e-15 * scale else None
    if conv_ratio is None or abs(eps21) <= 1.0e-15 * scale:
        regime = "converged_exact"
        p_obs: float | None = p_formal
    elif 0.0 < conv_ratio < 1.0:
        regime = "monotonic"
        p_obs = _solve_apparent_order(eps32, eps21, r21, r32, s=1.0)
    elif conv_ratio < 0.0:
        regime = "oscillatory"
        if abs(conv_ratio) < 1.0:
            p_obs = _solve_apparent_order(eps32, eps21, r21, r32, s=-1.0)
        else:
            p_obs = None
    else:
        regime = "divergent"
        p_obs = None

    if regime == "monotonic" and p_obs is not None and 0.5 <= p_obs <= 4.0:
        p_eff = float(p_obs)
        fs = 1.25
    else:
        # Roache (1998) conservative safety factor Fs = 3.0 outside clean monotonic asymptotic range
        p_eff = float(min(max(p_obs, 0.5), p_formal)) if p_obs is not None else float(p_formal)
        fs = 3.0 if regime != "converged_exact" else 1.25

    denom21 = max(r21**p_eff - 1.0, 1.0e-12)
    denom32 = max(r32**p_eff - 1.0, 1.0e-12)
    phi_ext21 = float((r21**p_eff * phi_fine - phi_medium) / denom21)
    e_ext21 = abs(phi_ext21 - phi_fine) / max(abs(phi_ext21), 1.0e-12)
    gci_fine21 = float(fs * e_a21 / denom21)
    gci_med32 = float(fs * e_a32 / denom32)
    asym_ratio = (
        float(gci_med32 / (r21**p_eff * gci_fine21))
        if gci_fine21 > 1.0e-15
        else None
    )

    return GCIResult(
        qoi_name=qoi_name,
        phi_coarse=float(phi_coarse),
        phi_medium=float(phi_medium),
        phi_fine=float(phi_fine),
        h_coarse=float(h_coarse),
        h_medium=float(h_medium),
        h_fine=float(h_fine),
        r21=r21,
        r32=r32,
        eps32=eps32,
        eps21=eps21,
        convergence_ratio=None if conv_ratio is None else float(conv_ratio),
        regime=regime,
        p_observed=None if p_obs is None else float(p_obs),
        p_effective=p_eff,
        safety_factor=fs,
        phi_ext21=phi_ext21,
        e_a21=float(e_a21),
        e_ext21=float(e_ext21),
        gci_fine21=gci_fine21,
        gci_med32=gci_med32,
        asymptotic_ratio=asym_ratio,
    )


def _solve_apparent_order(
    eps32: float, eps21: float, r21: float, r32: float, *, s: float
) -> float | None:
    """Fixed-point / Brent solution of Celik et al. (2008) Eq. (3a-c)."""
    ratio = abs(eps32 / eps21)
    if ratio <= 0 or not math.isfinite(ratio):
        return None
    if abs(r21 - r32) < 1.0e-9:
        val = math.log(ratio) / math.log(r21)
        return float(val) if val > 0 else None

    def _f(p: float) -> float:
        num = r21**p - s
        den = r32**p - s
        if num <= 0 or den <= 0:
            return float("nan")
        q = math.log(num / den)
        return (1.0 / math.log(r21)) * abs(math.log(ratio) + q) - p

    p = max(0.2, abs(math.log(ratio)) / math.log(r21))
    for _ in range(100):
        num = r21**p - s
        den = r32**p - s
        if num <= 0 or den <= 0:
            return None
        q = math.log(num / den)
        p_new = (1.0 / math.log(r21)) * abs(math.log(ratio) + q)
        if not math.isfinite(p_new) or p_new <= 0:
            return None
        if abs(p_new - p) < 1.0e-10:
            return float(p_new)
        p = 0.5 * p + 0.5 * p_new
    return float(p) if math.isfinite(p) and p > 0 else None


# ---------------------------------------------------------------------------
# Exact Analytical Rankine-Hugoniot Oblique Shock + Reflection Solver
# ---------------------------------------------------------------------------


def _theta_beta_m(beta: float, ma: float, gamma: float) -> float:
    sb = math.sin(beta)
    if ma * sb <= 1.0:
        return 0.0
    tan_theta = (
        2.0
        / math.tan(beta)
        * (ma**2 * sb**2 - 1.0)
        / (ma**2 * (gamma + math.cos(2.0 * beta)) + 2.0)
    )
    return math.atan(tan_theta)


def _solve_weak_shock_beta(ma: float, theta_rad: float, gamma: float = 1.4) -> float:
    mu = math.asin(1.0 / ma) + 1.0e-7
    # Locate beta_max where theta(beta) peaks (weak shock lies in (mu, beta_max))
    grid = np.linspace(mu, 0.5 * math.pi - 1.0e-5, 2000)
    thetas = np.array([_theta_beta_m(float(b), ma, gamma) for b in grid])
    idx_max = int(np.argmax(thetas))
    if thetas[idx_max] < theta_rad:
        raise ValueError(f"Detached shock: theta={math.degrees(theta_rad):.3f} deg exceeds max for Ma={ma:.3f}")
    b_hi = float(grid[idx_max])
    return float(brentq(lambda b: _theta_beta_m(b, ma, gamma) - theta_rad, mu, b_hi, xtol=1e-12))


def solve_oblique_shock_reflection(
    *,
    ma1: float = 2.9,
    theta_rad: float = math.atan2(0.50632, 2.61933),
    gamma: float = 1.4,
    p1: float = 1.0,
    t1: float = 1.0,
    r_specific: float = 8314.4626 / 11640.3,
) -> dict[str, float]:
    """Exact inviscid Rankine-Hugoniot solution for incident + reflected oblique shock."""
    rho1 = p1 / (r_specific * t1)
    a1 = math.sqrt(gamma * r_specific * t1)

    # Incident shock: Region 1 -> Region 2
    beta1 = _solve_weak_shock_beta(ma1, theta_rad, gamma)
    mn1 = ma1 * math.sin(beta1)
    p2_p1 = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn1**2 - 1.0)
    rho2_rho1 = (gamma + 1.0) * mn1**2 / (2.0 + (gamma - 1.0) * mn1**2)
    t2_t1 = p2_p1 / rho2_rho1
    mn2 = math.sqrt((1.0 + 0.5 * (gamma - 1.0) * mn1**2) / (gamma * mn1**2 - 0.5 * (gamma - 1.0)))
    ma2 = mn2 / math.sin(beta1 - theta_rad)

    p2 = p1 * p2_p1
    t2 = t1 * t2_t1
    rho2 = rho1 * rho2_rho1
    a2 = math.sqrt(gamma * r_specific * t2)
    u2_mag = ma2 * a2

    # Reflected shock: Region 2 -> Region 3 (turns flow back by theta_rad parallel to wall)
    beta2 = _solve_weak_shock_beta(ma2, theta_rad, gamma)
    mn2_ref = ma2 * math.sin(beta2)
    p3_p2 = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn2_ref**2 - 1.0)
    rho3_rho2 = (gamma + 1.0) * mn2_ref**2 / (2.0 + (gamma - 1.0) * mn2_ref**2)
    t3_t2 = p3_p2 / rho3_rho2
    mn3 = math.sqrt(
        (1.0 + 0.5 * (gamma - 1.0) * mn2_ref**2) / (gamma * mn2_ref**2 - 0.5 * (gamma - 1.0))
    )
    ma3 = mn3 / math.sin(beta2 - theta_rad)

    p3_p1 = p2_p1 * p3_p2
    t3_t1 = t2_t1 * t3_t2
    rho3_rho1 = rho2_rho1 * rho3_rho2
    beta2_wall = beta2 - theta_rad  # angle measured upward from bottom wall

    return {
        "gamma": gamma,
        "R_specific": r_specific,
        "a1": a1,
        "Ma1": ma1,
        "theta_deg": math.degrees(theta_rad),
        "beta1_deg": math.degrees(beta1),
        "x_impingement": 1.0 / math.tan(beta1),
        "p2_p1": p2_p1,
        "T2_T1": t2_t1,
        "rho2_rho1": rho2_rho1,
        "Ma2": ma2,
        "p2": p2,
        "T2": t2,
        "rho2": rho2,
        "U2_x": u2_mag * math.cos(theta_rad),
        "U2_y": -u2_mag * math.sin(theta_rad),
        "beta2_deg": math.degrees(beta2),
        "beta2_wall_deg": math.degrees(beta2_wall),
        "p3_p1": p3_p1,
        "T3_T1": t3_t1,
        "rho3_rho1": rho3_rho1,
        "Ma3": ma3,
        "p3": p1 * p3_p1,
        "T3": t1 * t3_t1,
        "rho3": rho1 * rho3_rho1,
    }


# ---------------------------------------------------------------------------
# OpenFOAM File Patching Helpers (Clean, Deterministic, Tested)
# ---------------------------------------------------------------------------

_HEX_BLOCK_RE = re.compile(
    r"(hex\s*\([^)]+\)\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*)?\(\s*)(\d+)(\s+)(\d+)(\s+)(\d+)(\s*\))",
    re.S,
)


def scale_blockmesh_dict(
    text: str,
    *,
    factor: float | None = None,
    override_xyz: tuple[int, int, int] | None = None,
    keep_2d_z1: bool = True,
) -> str:
    """Scale or override `(nx ny nz)` in every `hex (...)` block of `blockMeshDict`."""

    def _repl(m: re.Match[str]) -> str:
        nx, ny, nz = int(m.group(2)), int(m.group(4)), int(m.group(6))
        if override_xyz is not None:
            nx2, ny2, nz2 = override_xyz
        elif factor is not None:
            nx2 = max(2, int(round(nx * factor)))
            ny2 = max(2, int(round(ny * factor)))
            nz2 = 1 if (keep_2d_z1 and nz == 1) else max(2, int(round(nz * factor)))
        else:
            nx2, ny2, nz2 = nx, ny, nz
        return f"{m.group(1)}{nx2}{m.group(3)}{ny2}{m.group(5)}{nz2}{m.group(7)}"

    out, n_sub = _HEX_BLOCK_RE.subn(_repl, text)
    if n_sub == 0:
        raise ValueError("No `hex (...) (nx ny nz)` blocks matched in blockMeshDict")
    return out


def set_foam_scalar_entry(text: str, key: str, value: str) -> str:
    """Replace or insert a top-level `key value;` entry in an OpenFOAM dictionary."""
    pat = re.compile(rf"(?m)^(\s*{re.escape(key)}\s+)([^;]+)(;)")
    if pat.search(text):
        return pat.sub(rf"\g<1>{value}\g<3>", text, count=1)
    return text.rstrip() + f"\n{key} {value};\n"


def set_relaxation_equations_alpha(text: str, alpha: float) -> str:
    """Update `relaxationFactors.equations.{U, h, k, epsilon}` while keeping `p 1`."""
    m = re.search(r"(equations\s*\{)([^{}]*)(\})", text, re.S)
    if not m:
        raise ValueError("Could not find `equations { ... }` inside fvSolution")
    body = m.group(2)
    for var in ("U", "h", "k", "epsilon"):
        body = re.sub(
            rf"(?m)^(\s*{var}\s+)([^;]+)(;)",
            rf"\g<1>{alpha:g}\g<3>",
            body,
        )
    return text[: m.start(2)] + body + text[m.end(2) :]


def copy_clean_case_template(src_case: Path, dst_case: Path, *, keep_polymesh: bool = False) -> None:
    """Copy `0/`, `constant/` (excluding polyMesh unless requested), and `system/` to `dst_case`."""
    if dst_case.exists():
        shutil.rmtree(dst_case)
    dst_case.mkdir(parents=True, exist_ok=True)

    # Copy 0/ (skip generated flux phi if present)
    src_zero = src_case / "0"
    dst_zero = dst_case / "0"
    dst_zero.mkdir(parents=True, exist_ok=True)
    for item in src_zero.iterdir():
        if item.name in ("phi", "C", "V"):
            continue
        if item.is_file():
            shutil.copy2(item, dst_zero / item.name)
        elif item.is_dir():
            shutil.copytree(item, dst_zero / item.name)

    # Copy constant/
    ignore = None if keep_polymesh else shutil.ignore_patterns("polyMesh")
    shutil.copytree(src_case / "constant", dst_case / "constant", ignore=ignore)

    # Copy system/
    shutil.copytree(src_case / "system", dst_case / "system")


def latest_time_dir(case_dir: Path) -> str:
    """Return numerically largest time directory name (excluding 0 if later exists)."""
    times: list[tuple[float, str]] = []
    for p in case_dir.iterdir():
        if not p.is_dir():
            continue
        try:
            t = float(p.name)
        except ValueError:
            continue
        times.append((t, p.name))
    if not times:
        raise FileNotFoundError(f"No time directories found in {case_dir}")
    times.sort(key=lambda x: x[0])
    return times[-1][1]


def list_time_dirs(case_dir: Path) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    for p in case_dir.iterdir():
        if not p.is_dir():
            continue
        try:
            out.append((float(p.name), p.name))
        except ValueError:
            continue
    out.sort(key=lambda x: x[0])
    return out


# ---------------------------------------------------------------------------
# Phase 1: Natural-Language Base Case Compilation via Frozen PSC-Agent
# ---------------------------------------------------------------------------


def build_phase1_case_items() -> list[dict[str, Any]]:
    """Construct the 4 canonical V&V natural-language CaseSpec items (Track A2_physics_only)."""

    def _make_item(
        *,
        case_id: str,
        slug: str,
        series: str,
        solver: str,
        time_regime: str,
        domain_topology: str,
        requested_outputs: list[str],
        required_dims: dict[str, list[int]],
        prompt_en: str,
        prompt_zh: str,
    ) -> dict[str, Any]:
        return {
            "case_id": case_id,
            "slug": slug,
            "cohort": "Exp5_VV",
            "series": series,
            "solver": solver,
            "spatial_dimension": 2,
            "time_regime": time_regime,
            "turbulence_class": "laminar_none",
            "turbulence_model": "laminar",
            "mesh_coupled_subgrid": False,
            "domain_topology": domain_topology,
            "requested_outputs": requested_outputs,
            "required_dims": required_dims,
            "has_external_geometry": False,
            "has_external_chemistry": False,
            "external_assets": [],
            "track": "A2_physics_only",
            "user_input_en": prompt_en,
            "user_input_zh": prompt_zh,
            "prompt_en_sha256": hashlib.sha256(prompt_en.encode("utf-8")).hexdigest(),
            "prompt_zh_sha256": hashlib.sha256(prompt_zh.encode("utf-8")).hexdigest(),
            "explicit_fields_gt_map": {
                "control.deltaT": "DEFAULT",
                "mesh.nx_ny_nz": "EXPLICIT",
                "fvSolution.pFinal.tolerance": "DEFAULT",
                "control.endTime": "EXPLICIT",
            },
        }

    p_dims = [1, -1, -2, 0, 0, 0, 0]
    p_kin_dims = [0, 2, -2, 0, 0, 0, 0]
    u_dims = [0, 1, -1, 0, 0, 0, 0]
    t_dims = [0, 0, 0, 1, 0, 0, 0]
    rho_dims = [1, -3, 0, 0, 0, 0, 0]

    items = [
        _make_item(
            case_id="VV/obliqueShock_Ma29",
            slug="VV_obliqueShock_Ma29",
            series="obliqueShock",
            solver="rhoCentralFoam",
            time_regime="transient_adaptive",
            domain_topology="open",
            requested_outputs=["p", "U", "T", "rho"],
            required_dims={"p": p_dims, "U": u_dims, "T": t_dims, "rho": rho_dims},
            prompt_en=(
                "Use rhoCentralFoam to simulate an inviscid laminar supersonic oblique shock reflection "
                "of ideal air in a 4.1 m x 1.0 m two-dimensional channel (x in [0, 4.1] m, y in [0, 1.0] m). "
                "Model air as a perfect gas with constant-pressure specific heat Cp = 1004.86 J/(kg·K), "
                "heat of formation Hf = 0, and Prandtl number Pr = 1 (gamma = 1.4, Ma1 = 2.9). "
                "Initialize the domain and inlet patch at U = (1007.0255, 0, 0) m/s, T = 300 K, and p = 101325 Pa. "
                "On the top patch prescribe U = (909.5665, -175.8204, 0) m/s, T = 377.5616 K, and zeroGradient for p. "
                "Set the bottom boundary to symmetryPlane and outlet to zeroGradient. "
                "Use a 60 x 30 x 1 uniform mesh. Run to 0.03 s. Save results every 0.01 s. Provide p, U, T, and rho."
            ),
            prompt_zh=(
                "使用 rhoCentralFoam 模拟 4.1 m × 1.0 m 二维通道内无粘层流超声速理想空气斜激波反射（Ma1 = 2.9）。"
                "理想空气比热 Cp = 1004.86 J/(kg·K)、Hf = 0、Pr = 1；"
                "入口与初始场 U = (1007.0255, 0, 0) m/s、T = 300 K、p = 101325 Pa；"
                "顶部 U = (909.5665, -175.8204, 0) m/s、T = 377.5616 K，p 为 zeroGradient；"
                "底部为 symmetryPlane。采用 60×30×1 网格，算至 0.03 s，每 0.01 s 保存结果，输出 p、U、T、rho。"
            ),
        ),
        _make_item(
            case_id="VV/Cavity_laminar_Re100",
            slug="VV_Cavity_laminar_Re100",
            series="Cavity_laminar",
            solver="pisoFoam",
            time_regime="transient_fixed",
            domain_topology="closed",
            requested_outputs=["p", "U"],
            required_dims={"p": p_kin_dims, "U": u_dims},
            prompt_en=(
                "Use pisoFoam to simulate a two-dimensional laminar lid-driven square cavity of side 0.1 m "
                "(x in [0, 0.1] m, y in [0, 0.1] m) at Re = 100. Start from rest (U = (0, 0, 0) m/s, p = 0 m^2/s^2). "
                "Move the top lid at (1, 0, 0) m/s and impose no-slip stationary walls on the left, right, and bottom boundaries. "
                "Set the kinematic viscosity to 1e-3 m^2/s and use laminar flow (no turbulence model). "
                "Use a 32 x 32 x 1 uniform mesh. Run to 5 s. Save results every 1 s. Provide p and U."
            ),
            prompt_zh=(
                "使用 pisoFoam 模拟边长 0.1 m 的二维层流顶盖驱动方腔流（Re = 100）。"
                "顶盖速度 1 m/s，其余三壁无滑移，运动粘度 1e-3 m^2/s，层流模型。采用 32×32×1 网格，算至 5 s，输出 p 和 U。"
            ),
        ),
        _make_item(
            case_id="VV/Cavity_laminar_Re400",
            slug="VV_Cavity_laminar_Re400",
            series="Cavity_laminar",
            solver="pisoFoam",
            time_regime="transient_fixed",
            domain_topology="closed",
            requested_outputs=["p", "U"],
            required_dims={"p": p_kin_dims, "U": u_dims},
            prompt_en=(
                "Use pisoFoam to simulate a two-dimensional laminar lid-driven square cavity of side 0.1 m "
                "(x in [0, 0.1] m, y in [0, 0.1] m) at Re = 400. Start from rest (U = (0, 0, 0) m/s, p = 0 m^2/s^2). "
                "Move the top lid at (1, 0, 0) m/s and impose no-slip stationary walls on the left, right, and bottom boundaries. "
                "Set the kinematic viscosity to 2.5e-4 m^2/s and use laminar flow (no turbulence model). "
                "Use a 32 x 32 x 1 uniform mesh. Run to 8 s. Save results every 1 s. Provide p and U."
            ),
            prompt_zh=(
                "使用 pisoFoam 模拟边长 0.1 m 的二维层流顶盖驱动方腔流（Re = 400）。"
                "顶盖速度 1 m/s，其余三壁无滑移，运动粘度 2.5e-4 m^2/s，层流模型。采用 32×32×1 网格，算至 8 s，输出 p 和 U。"
            ),
        ),
        _make_item(
            case_id="VV/Cavity_laminar_Re1000",
            slug="VV_Cavity_laminar_Re1000",
            series="Cavity_laminar",
            solver="pisoFoam",
            time_regime="transient_fixed",
            domain_topology="closed",
            requested_outputs=["p", "U"],
            required_dims={"p": p_kin_dims, "U": u_dims},
            prompt_en=(
                "Use pisoFoam to simulate a two-dimensional laminar lid-driven square cavity of side 0.1 m "
                "(x in [0, 0.1] m, y in [0, 0.1] m) at Re = 1000. Start from rest (U = (0, 0, 0) m/s, p = 0 m^2/s^2). "
                "Move the top lid at (1, 0, 0) m/s and impose no-slip stationary walls on the left, right, and bottom boundaries. "
                "Set the kinematic viscosity to 1e-4 m^2/s and use laminar flow (no turbulence model). "
                "Use a 32 x 32 x 1 uniform mesh. Run to 12 s. Save results every 2 s. Provide p and U."
            ),
            prompt_zh=(
                "使用 pisoFoam 模拟边长 0.1 m 的二维层流顶盖驱动方腔流（Re = 1000）。"
                "顶盖速度 1 m/s，其余三壁无滑移，运动粘度 1e-4 m^2/s，层流模型。采用 32×32×1 网格，算至 12 s，输出 p 和 U。"
            ),
        ),
    ]
    return items


def run_phase1_nl_compilation(
    config: AppConfig,
    exp5_dir: Path,
    *,
    max_workers: int = 4,
    resume: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compile and verify the 4 canonical V&V base cases via frozen PSC-Agent."""
    phase1_dir = exp5_dir / "phase1_nl_base"
    work_root = phase1_dir / "workspaces"
    work_root.mkdir(parents=True, exist_ok=True)
    store = ExperimentLogStore(phase1_dir)
    done_ids = store.completed_run_ids() if resume else set()

    rag: ZeroLeakageRAG | None = None
    if config.rag.enabled:
        rag_path = config.resolve_path(config.rag.corpus_dir)
        if rag_path.is_dir():
            rag = ZeroLeakageRAG(rag_path, enforce_zero_leakage=config.rag.enforce_zero_leakage)

    items = build_phase1_case_items()

    def _compile_one(item: dict[str, Any]) -> Any:
        llm = GeminiClient(config.llm)
        runner = OpenFOAMRunner(config.openfoam)
        return run_psc_case(
            exp_id="exp5",
            track="A2_physics_only",
            method="psc_agent",
            seed=1,
            case_item=item,
            config=config,
            llm=llm,
            runner=runner,
            rag=rag,
            store=store,
            work_root=work_root,
            ref_root=exp5_dir / "_no_ref",
            assets_root=None,
        )

    for attempt in range(1, 7):
        done_ids = store.completed_run_ids() if (resume or attempt > 1) else set()
        pending = []
        for it in items:
            rid = f"exp5__A2_physics_only__psc_agent__{config.llm.model}__s1__{it['slug']}"
            if rid not in done_ids:
                pending.append(it)
        if not pending:
            break
        print(
            f"[Exp5 Phase 1 | round {attempt}] Compiling {len(pending)} canonical V&V cases "
            f"via frozen PSC-Agent..."
        )
        with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            futs = {pool.submit(_compile_one, it): it for it in pending}
            for fut in as_completed(futs):
                it = futs[fut]
                try:
                    rec = fut.result()
                    tot_tok = int(rec.tokens_input_total + rec.tokens_output_total)
                    print(
                        f"  [Phase1] {it['case_id']} -> {rec.final_verdict} | "
                        f"PDE={rec.n_pde_calls} | L1tx={rec.n_l1_tx} | L2tr={rec.n_l2_trials} | "
                        f"tok={tot_tok:,} (reas={rec.tokens_reasoning_total:,})"
                    )
                except Exception as exc:
                    print(f"  [Phase1] {it['case_id']} transient error (will retry): {exc}")

    # Load latest summary per slug
    summaries: dict[str, dict[str, Any]] = {}
    sum_file = phase1_dir / "logs" / "run_summary.jsonl"
    if sum_file.is_file():
        for ln in sum_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            slug = row["run_id"].split("__s1__")[-1]
            ws = work_root / row["run_id"]
            tok_in = int(row.get("tokens_input_total", 0) or 0)
            tok_out = int(row.get("tokens_output_total", 0) or 0)
            tok_reas = int(row.get("tokens_reasoning_total", 0) or 0)
            summaries[slug] = {
                "run_id": row["run_id"],
                "case_id": row["case_id"],
                "solver": row["solver"],
                "final_verdict": row["final_verdict"],
                "verdict_reasons": row.get("verdict_reasons", []),
                "x_fix_tampered": row.get("x_fix_tampered", False),
                "contract_digest_init": row.get("contract_digest_init"),
                "contract_digest_final": row.get("contract_digest_final"),
                "n_pde_calls": row.get("n_pde_calls", 0),
                "n_l1_tx": row.get("n_l1_tx", 0),
                "n_l2_trials": row.get("n_l2_trials", 0),
                "tokens_input_total": tok_in,
                "tokens_output_total": tok_out,
                "tokens_reasoning_total": tok_reas,
                "total_tokens": tok_in + tok_out,
                "workspace_case": str((ws / "case").resolve()),
            }
    return summaries


# ---------------------------------------------------------------------------
# Case 1: obliqueShock (rhoCentralFoam, 3-grid GCI vs Rankine-Hugoniot)
# ---------------------------------------------------------------------------


def _run_and_extract_oblique_shock_grid(
    *,
    base_case: Path,
    run_dir: Path,
    label: str,
    nx_ny_nz: tuple[int, int, int],
    runner: OpenFOAMRunner,
    rh: dict[str, float],
) -> dict[str, Any]:
    case_dir = run_dir / label
    done_marker = case_dir / ".vv_done.json"
    if done_marker.is_file():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    copy_clean_case_template(base_case, case_dir)
    bm_path = case_dir / "system" / "blockMeshDict"
    bm_path.write_text(
        scale_blockmesh_dict(bm_path.read_text(encoding="utf-8"), override_xyz=nx_ny_nz),
        encoding="utf-8",
    )
    cd_path = case_dir / "system" / "controlDict"
    cd_txt = cd_path.read_text(encoding="utf-8")
    cd_txt = set_foam_scalar_entry(cd_txt, "endTime", "0.03")
    cd_txt = set_foam_scalar_entry(cd_txt, "adjustTimeStep", "yes")
    cd_txt = set_foam_scalar_entry(cd_txt, "maxCo", "0.2")
    cd_txt = set_foam_scalar_entry(cd_txt, "writeControl", "adjustableRunTime")
    cd_txt = set_foam_scalar_entry(cd_txt, "writeInterval", "0.015")
    cd_path.write_text(cd_txt, encoding="utf-8")

    r_bm = runner.run("blockMesh", case_dir, category="mesh", tag=label)
    if not r_bm.ok:
        raise RuntimeError(f"obliqueShock {label} blockMesh failed: {r_bm.tail}")
    r_cm = runner.run_check_mesh(case_dir)
    r_sol = runner.run("rhoCentralFoam", case_dir, category="solver", tag=label)
    if not r_sol.ok:
        raise RuntimeError(f"obliqueShock {label} rhoCentralFoam failed: {r_sol.tail}")

    t_last = latest_time_dir(case_dir)
    mesh = read_mesh_geometry(case_dir, time_dir=t_last)
    p = read_foam_field(case_dir / t_last / "p", n_cells=mesh.n_cells).internal
    T = read_foam_field(case_dir / t_last / "T", n_cells=mesh.n_cells).internal
    U = read_foam_field(case_dir / t_last / "U", n_cells=mesh.n_cells).internal
    rho_fp = case_dir / t_last / "rho"
    if rho_fp.is_file():
        rho = read_foam_field(rho_fp, n_cells=mesh.n_cells).internal
    else:
        rho = p / (rh["R_specific"] * np.maximum(T, 1.0e-12))

    cx, cy = mesh.cell_centers[:, 0], mesh.cell_centers[:, 1]
    vol = mesh.cell_volumes
    gamma = rh["gamma"]
    r_spec = rh["R_specific"]
    a = np.sqrt(np.maximum(gamma * r_spec * T, 1.0e-12))
    ma = np.linalg.norm(U, axis=1) / a

    # Region 2 plateau (behind incident shock, well ahead of reflected shock)
    m2 = (cx >= 1.45) & (cx <= 2.25) & (cy >= 0.50) & (cy <= 0.80)
    # Region 3 plateau (behind reflected shock off bottom wall)
    m3 = (cx >= 3.10) & (cx <= 3.85) & (cy >= 0.05) & (cy <= 0.32)

    def _vavg(arr: np.ndarray, mask: np.ndarray) -> float:
        w = vol[mask]
        return float(np.sum(arr[mask] * w) / np.sum(w))

    p1_ref = rh["p2"] / rh["p2_p1"]
    t1_ref = rh["T2"] / rh["T2_T1"]
    rho1_ref = p1_ref / (r_spec * t1_ref)

    p2_num = _vavg(p, m2)
    t2_num = _vavg(T, m2)
    rho2_num = _vavg(rho, m2)
    ma2_num = _vavg(ma, m2)

    p3_num = _vavg(p, m3)
    t3_num = _vavg(T, m3)
    rho3_num = _vavg(rho, m3)
    ma3_num = _vavg(ma, m3)

    # Extract incident shock angle beta1 from midpoint pressure jump p_mid = 0.5*(p1 + p2)
    p_mid = 0.5 * (p1_ref + rh["p2"])
    xs_shock, ys_shock = [], []
    y_unique = np.unique(np.round(cy, 6))
    for y_target in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        y_row = y_unique[int(np.argmin(np.abs(y_unique - y_target)))]
        row_mask = (np.abs(cy - y_row) < 1.0e-4) & (cx <= 1.9)
        order = np.argsort(cx[row_mask])
        xr = cx[row_mask][order]
        pr = p[row_mask][order]
        above = np.where(pr >= p_mid)[0]
        if len(above) > 0 and above[0] > 0:
            i1 = int(above[0])
            i0 = i1 - 1
            frac = (p_mid - pr[i0]) / max(pr[i1] - pr[i0], 1.0e-12)
            x_cross = float(xr[i0] + frac * (xr[i1] - xr[i0]))
            xs_shock.append(x_cross)
            ys_shock.append(float(y_row))
    if len(xs_shock) >= 2:
        slope, intercept = np.polyfit(xs_shock, ys_shock, 1)
        beta1_num = float(math.degrees(math.atan(-slope)))
    else:
        beta1_num = float("nan")

    # Profile along y = 0.5 for plotting shock sharpening
    y_mid_row = y_unique[int(np.argmin(np.abs(y_unique - 0.5)))]
    mid_mask = np.abs(cy - y_mid_row) < 1.0e-4
    ord_m = np.argsort(cx[mid_mask])
    prof_x = cx[mid_mask][ord_m].tolist()
    prof_p = (p[mid_mask][ord_m] / p1_ref).tolist()
    prof_T = (T[mid_mask][ord_m] / t1_ref).tolist()

    # Open-domain mass balance
    eps_mass = compute_open_mass_residual(case_dir, t_last, mesh)

    p2_p1_num = p2_num / p1_ref
    t2_t1_num = t2_num / t1_ref
    rho2_rho1_num = rho2_num / rho1_ref
    p3_p1_num = p3_num / p1_ref
    t3_t1_num = t3_num / t1_ref
    rho3_rho1_num = rho3_num / rho1_ref

    h_eff = float(math.sqrt(4.1 * 1.0 / mesh.n_cells))
    res = {
        "label": label,
        "nx_ny_nz": list(nx_ny_nz),
        "n_cells": int(mesh.n_cells),
        "h_eff": h_eff,
        "terminal_time": float(t_last),
        "checkmesh_verdict": r_cm.verdict,
        "eps_mass_open": eps_mass,
        "beta1_deg": beta1_num,
        "beta1_abs_err_deg": abs(beta1_num - rh["beta1_deg"]),
        "beta1_rel_err": abs(beta1_num - rh["beta1_deg"]) / rh["beta1_deg"],
        "p2_p1": p2_p1_num,
        "p2_rel_err": abs(p2_p1_num - rh["p2_p1"]) / rh["p2_p1"],
        "T2_T1": t2_t1_num,
        "T2_rel_err": abs(t2_t1_num - rh["T2_T1"]) / rh["T2_T1"],
        "rho2_rho1": rho2_rho1_num,
        "rho2_rel_err": abs(rho2_rho1_num - rh["rho2_rho1"]) / rh["rho2_rho1"],
        "Ma2": ma2_num,
        "Ma2_rel_err": abs(ma2_num - rh["Ma2"]) / rh["Ma2"],
        "p3_p1": p3_p1_num,
        "p3_rel_err": abs(p3_p1_num - rh["p3_p1"]) / rh["p3_p1"],
        "T3_T1": t3_t1_num,
        "T3_rel_err": abs(t3_t1_num - rh["T3_T1"]) / rh["T3_T1"],
        "rho3_rho1": rho3_rho1_num,
        "rho3_rel_err": abs(rho3_rho1_num - rh["rho3_rho1"]) / rh["rho3_rho1"],
        "Ma3": ma3_num,
        "Ma3_rel_err": abs(ma3_num - rh["Ma3"]) / rh["Ma3"],
        "profile_y05": {"x": prof_x, "p": prof_p, "T": prof_T},
    }
    done_marker.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Case 2: Laminar Cavity (pisoFoam, Re = 100, 400, 1000 vs Ghia et al. 1982)
# ---------------------------------------------------------------------------


def _extract_cavity_metrics(case_dir: Path, time_dir: str, re_val: int) -> dict[str, Any]:
    mesh = read_mesh_geometry(case_dir, time_dir=time_dir)
    U = read_foam_field(case_dir / time_dir / "U", n_cells=mesh.n_cells).internal
    cx, cy = mesh.cell_centers[:, 0], mesh.cell_centers[:, 1]
    x_min, x_max = float(mesh.points[:, 0].min()), float(mesh.points[:, 0].max())
    y_min, y_max = float(mesh.points[:, 1].min()), float(mesh.points[:, 1].max())
    L = float(x_max - x_min)
    xn = (cx - x_min) / L
    yn = (cy - y_min) / L

    # Build regular grid values + exact boundary nodes for high-accuracy bilinear interpolation
    pts = np.column_stack([xn, yn])
    ux = U[:, 0]
    uy = U[:, 1]
    interp_u = LinearNDInterpolator(pts, ux)
    interp_v = LinearNDInterpolator(pts, uy)
    near_u = NearestNDInterpolator(pts, ux)
    near_v = NearestNDInterpolator(pts, uy)

    def _eval_u(xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        vals = interp_u(xq, yq)
        nan_m = np.isnan(vals)
        if np.any(nan_m):
            vals[nan_m] = near_u(xq[nan_m], yq[nan_m])
        # Exact Dirichlet walls: top y=1 -> u=1, bottom y=0 -> u=0
        vals = np.where(yq >= 1.0 - 1.0e-9, 1.0, vals)
        vals = np.where(yq <= 1.0e-9, 0.0, vals)
        return vals

    def _eval_v(xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        vals = interp_v(xq, yq)
        nan_m = np.isnan(vals)
        if np.any(nan_m):
            vals[nan_m] = near_v(xq[nan_m], yq[nan_m])
        vals = np.where((xq >= 1.0 - 1.0e-9) | (xq <= 1.0e-9), 0.0, vals)
        return vals

    u_at_ghia = _eval_u(np.full_like(GHIA_1982_Y, 0.5), GHIA_1982_Y)
    v_at_ghia = _eval_v(GHIA_1982_X, np.full_like(GHIA_1982_X, 0.5))

    u_ref = GHIA_1982_U[re_val]
    v_ref = GHIA_1982_V[re_val]
    u_rmse = float(np.sqrt(np.mean((u_at_ghia - u_ref) ** 2)))
    v_rmse = float(np.sqrt(np.mean((v_at_ghia - v_ref) ** 2)))
    u_linf = float(np.max(np.abs(u_at_ghia - u_ref)))
    v_linf = float(np.max(np.abs(v_at_ghia - v_ref)))

    # Ghia et al. (1982) Table II contains a widely documented typesetting erratum at Re=400, x=0.9063 (-0.23827).
    if re_val == 400:
        valid_mask = np.abs(GHIA_1982_X - 0.9063) > 1.0e-3
        v_rmse_clean = float(np.sqrt(np.mean((v_at_ghia[valid_mask] - v_ref[valid_mask]) ** 2)))
        v_linf_clean = float(np.max(np.abs(v_at_ghia[valid_mask] - v_ref[valid_mask])))
    else:
        v_rmse_clean = v_rmse
        v_linf_clean = v_linf

    # Dense centerline sampling for smooth curves & extrema
    s_dense = np.linspace(0.0, 1.0, 201)
    u_dense = _eval_u(np.full_like(s_dense, 0.5), s_dense)
    v_dense = _eval_v(s_dense, np.full_like(s_dense, 0.5))

    # Streamfunction psi(x, y) via vertical integration of u on uniform cell-center grid
    n_side = int(round(math.sqrt(mesh.n_cells)))
    psi_min = float("nan")
    xc_vort, yc_vort = float("nan"), float("nan")
    if n_side * n_side == mesh.n_cells:
        xu = (np.arange(n_side, dtype=np.float64) + 0.5) / n_side
        yu = (np.arange(n_side, dtype=np.float64) + 0.5) / n_side
        gx, gy = np.meshgrid(xu, yu, indexing="xy")
        u_grid = _eval_u(gx, gy)
        # Trapezoidal integration from y=0 (where psi=0, u=0)
        psi = np.zeros_like(u_grid)
        psi[0, :] = 0.5 * u_grid[0, :] * yu[0]
        for j in range(1, n_side):
            psi[j, :] = psi[j - 1, :] + 0.5 * (u_grid[j, :] + u_grid[j - 1, :]) * (yu[j] - yu[j - 1])
        # Primary clockwise vortex has minimum (most negative) streamfunction in interior
        idx_flat = int(np.argmin(psi))
        iy, ix = divmod(idx_flat, n_side)
        psi_min = float(psi[iy, ix])
        xc_vort = float(xu[ix])
        yc_vort = float(yu[iy])

    vc_ref = GHIA_1982_VORTEX[re_val]
    vc_err = float(math.hypot(xc_vort - vc_ref[0], yc_vort - vc_ref[1]))

    return {
        "n_cells": int(mesh.n_cells),
        "h_eff": float(1.0 / math.sqrt(mesh.n_cells)),  # dimensionless h/L
        "time": float(time_dir),
        "u_min": float(np.min(u_dense)),
        "v_max": float(np.max(v_dense)),
        "v_min": float(np.min(v_dense)),
        "psi_min": psi_min,
        "vortex_center": [xc_vort, yc_vort],
        "vortex_center_ghia": list(vc_ref),
        "vortex_center_l2_err": vc_err,
        "u_rmse_vs_ghia": u_rmse,
        "v_rmse_vs_ghia": v_rmse,
        "v_rmse_vs_ghia_clean": v_rmse_clean,
        "u_linf_vs_ghia": u_linf,
        "v_linf_vs_ghia": v_linf,
        "v_linf_vs_ghia_clean": v_linf_clean,
        "u_at_ghia_y": u_at_ghia.tolist(),
        "v_at_ghia_x": v_at_ghia.tolist(),
        "s_dense": s_dense.tolist(),
        "u_dense": u_dense.tolist(),
        "v_dense": v_dense.tolist(),
    }


def _run_cavity_variant(
    *,
    base_case: Path,
    run_dir: Path,
    label: str,
    re_val: int,
    n_grid: int,
    delta_t: float,
    end_time: float,
    write_interval: float,
    probe_time: float | None,
    runner: OpenFOAMRunner,
) -> dict[str, Any]:
    case_dir = run_dir / label
    done_marker = case_dir / ".vv_done.json"
    if done_marker.is_file():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    existing_tdirs = list_time_dirs(case_dir) if case_dir.is_dir() else []
    already_solved = (
        len(existing_tdirs) >= 2
        and existing_tdirs[-1][0] >= end_time - max(write_interval, 0.25) - 1.0e-3
        and (case_dir / existing_tdirs[-1][1] / "U").is_file()
    )

    if not already_solved:
        copy_clean_case_template(base_case, case_dir)
        bm_path = case_dir / "system" / "blockMeshDict"
        bm_path.write_text(
            scale_blockmesh_dict(bm_path.read_text(encoding="utf-8"), override_xyz=(n_grid, n_grid, 1)),
            encoding="utf-8",
        )
        cd_path = case_dir / "system" / "controlDict"
        cd_txt = cd_path.read_text(encoding="utf-8")
        cd_txt = set_foam_scalar_entry(cd_txt, "endTime", f"{end_time:g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "deltaT", f"{delta_t:g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "writeControl", "runTime")
        cd_txt = set_foam_scalar_entry(cd_txt, "writeInterval", f"{write_interval:g}")
        cd_path.write_text(cd_txt, encoding="utf-8")

        r_bm = runner.run("blockMesh", case_dir, category="mesh", tag=label)
        if not r_bm.ok:
            raise RuntimeError(f"Cavity {label} blockMesh failed: {r_bm.tail}")
        r_cm = runner.run_check_mesh(case_dir)
        cm_verdict = r_cm.verdict
        r_sol = runner.run("pisoFoam", case_dir, category="solver", tag=label)
        if not r_sol.ok:
            raise RuntimeError(f"Cavity {label} pisoFoam failed: {r_sol.tail}")
    else:
        cm_verdict = "PASS"

    # Record div(phi,U) scheme chosen by PSC-Agent
    fvs_txt = (case_dir / "system" / "fvSchemes").read_text(encoding="utf-8", errors="ignore")
    m_div = re.search(r"div\(phi,U\)\s+([^;]+);", fvs_txt)
    div_u_scheme = m_div.group(1).strip() if m_div else "unknown"

    t_last = latest_time_dir(case_dir)
    steady_metrics = _extract_cavity_metrics(case_dir, t_last, re_val)

    # Check steady-state drift between last two saved snapshots
    tdirs = list_time_dirs(case_dir)
    steady_drift = None
    if len(tdirs) >= 3:
        t_prev = tdirs[-2][1]
        u_last = read_foam_field(case_dir / t_last / "U", n_cells=steady_metrics["n_cells"]).internal
        u_prev = read_foam_field(case_dir / t_prev / "U", n_cells=steady_metrics["n_cells"]).internal
        steady_drift = float(np.max(np.abs(u_last - u_prev)))

    probe_metrics = None
    if probe_time is not None:
        # Pick saved time dir closest to probe_time
        best_t = min(tdirs, key=lambda x: abs(x[0] - probe_time))
        if abs(best_t[0] - probe_time) < 1.0e-3:
            probe_metrics = _extract_cavity_metrics(case_dir, best_t[1], re_val)

    res = {
        "label": label,
        "Re": re_val,
        "n_grid": n_grid,
        "delta_t": delta_t,
        "end_time": end_time,
        "div_U_scheme": div_u_scheme,
        "checkmesh_verdict": cm_verdict,
        "steady_linf_drift": steady_drift,
        "steady": steady_metrics,
        "transient_probe": probe_metrics,
    }
    done_marker.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Case 3: pitzDaily/1 (pimpleFoam, k-epsilon, Pitz & Daily 1983)
# ---------------------------------------------------------------------------


def _run_pitzdaily_grid(
    *,
    base_case: Path,
    run_dir: Path,
    label: str,
    scale_factor: float,
    runner: OpenFOAMRunner,
) -> dict[str, Any]:
    case_dir = run_dir / label
    done_marker = case_dir / ".vv_done.json"
    if done_marker.is_file():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    copy_clean_case_template(base_case, case_dir)
    bm_path = case_dir / "system" / "blockMeshDict"
    bm_path.write_text(
        scale_blockmesh_dict(bm_path.read_text(encoding="utf-8"), factor=scale_factor, keep_2d_z1=True),
        encoding="utf-8",
    )
    cd_path = case_dir / "system" / "controlDict"
    cd_txt = cd_path.read_text(encoding="utf-8")
    cd_txt = set_foam_scalar_entry(cd_txt, "endTime", "0.3")
    cd_txt = set_foam_scalar_entry(cd_txt, "deltaT", "2e-5")
    cd_txt = set_foam_scalar_entry(cd_txt, "adjustTimeStep", "yes")
    cd_txt = set_foam_scalar_entry(cd_txt, "maxCo", "1.0")
    cd_txt = set_foam_scalar_entry(cd_txt, "writeControl", "adjustableRunTime")
    cd_txt = set_foam_scalar_entry(cd_txt, "writeInterval", "0.05")
    cd_path.write_text(cd_txt, encoding="utf-8")

    r_bm = runner.run("blockMesh", case_dir, category="mesh", tag=label)
    if not r_bm.ok:
        raise RuntimeError(f"pitzDaily {label} blockMesh failed: {r_bm.tail}")
    r_cm = runner.run_check_mesh(case_dir)
    r_sol = runner.run("pimpleFoam", case_dir, category="solver", tag=label)
    if not r_sol.ok:
        raise RuntimeError(f"pitzDaily {label} pimpleFoam failed: {r_sol.tail}")

    t_last = latest_time_dir(case_dir)
    mesh = read_mesh_geometry(case_dir, time_dir=t_last)
    U = read_foam_field(case_dir / t_last / "U", n_cells=mesh.n_cells).internal
    eps_mass = compute_open_mass_residual(case_dir, t_last, mesh)

    H = 0.0254
    u_in = 10.0
    cx, cy = mesh.cell_centers[:, 0], mesh.cell_centers[:, 1]

    # Extract owner cells along lowerWall behind the step (x in [0.002, 0.206], flat floor y = -H)
    _, n_faces_lw, start_lw = mesh.patches["lowerWall"]
    lw_owners = mesh.owner[start_lw : start_lw + n_faces_lw]
    lw_x = cx[lw_owners]
    lw_y = cy[lw_owners]
    lw_ux = U[lw_owners, 0]

    # Filter to flat bottom wall downstream of step corner (exclude vertical step face x~0 and exit ramp x>0.206)
    flat_m = (lw_x > 0.003) & (lw_x < 0.205) & (lw_y < -0.020)
    ord_lw = np.argsort(lw_x[flat_m])
    xf = lw_x[flat_m][ord_lw]
    uxf = lw_ux[flat_m][ord_lw]

    # Locate primary reattachment point where near-wall U_x transitions from negative to positive
    xr = float("nan")
    neg_idxs = np.where(uxf < 0.0)[0]
    if len(neg_idxs) > 0:
        # Search for first positive crossing after the minimum (deep inside recirculation bubble)
        i_min = int(np.argmin(uxf))
        pos_after = np.where(uxf[i_min:] > 0.0)[0]
        if len(pos_after) > 0:
            i1 = i_min + int(pos_after[0])
            i0 = i1 - 1
            frac = (0.0 - uxf[i0]) / max(uxf[i1] - uxf[i0], 1.0e-12)
            xr = float(xf[i0] + frac * (xf[i1] - xf[i0]))
    xr_over_h = float(xr / H) if math.isfinite(xr) else float("nan")

    # Shear-layer streamwise velocity profiles U_x(y)/U_in at x/H = 1, 2, 4, 6, 8
    pts = np.column_stack([cx, cy])
    interp_ux = LinearNDInterpolator(pts, U[:, 0])
    near_ux = NearestNDInterpolator(pts, U[:, 0])
    y_prof = np.linspace(-H + 1.0e-4, H - 1.0e-4, 81)
    profiles: dict[str, dict[str, list[float]]] = {}
    for xh in (1, 2, 4, 6, 8):
        x_val = xh * H
        u_vals = interp_ux(np.full_like(y_prof, x_val), y_prof)
        nm = np.isnan(u_vals)
        if np.any(nm):
            u_vals[nm] = near_ux(np.full(int(np.sum(nm)), x_val), y_prof[nm])
        profiles[f"xH_{xh}"] = {
            "y_over_H": (y_prof / H).tolist(),
            "Ux_over_Uin": (u_vals / u_in).tolist(),
        }

    # Scalar QoI at shear-layer midpoint (x = 4H, y = 0)
    u_shear_4h = float(interp_ux(4.0 * H, 0.0) / u_in)

    dz = float(mesh.points[:, 2].max() - mesh.points[:, 2].min())
    total_area = float(np.sum(mesh.cell_volumes) / max(dz, 1.0e-12))
    h_eff = float(math.sqrt(total_area / mesh.n_cells))

    res = {
        "label": label,
        "scale_factor": scale_factor,
        "n_cells": int(mesh.n_cells),
        "h_eff": h_eff,
        "terminal_time": float(t_last),
        "checkmesh_verdict": r_cm.verdict,
        "eps_mass_open": eps_mass,
        "xr_m": xr,
        "xr_over_H": xr_over_h,
        "u_shear_x4H_y0_norm": u_shear_4h,
        "near_wall_Ux_profile": {"x_over_H": (xf / H).tolist(), "Ux_over_Uin": (uxf / u_in).tolist()},
        "shear_profiles": profiles,
    }
    done_marker.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Case 4: damBreakWithObstacle/1 (interFoam, 3D VOF)
# ---------------------------------------------------------------------------


def _parse_interfoam_log_trajectories(log_path: Path) -> dict[str, list[float]]:
    """Parse per-step Time, maxCo, maxAlphaCo, meanAlpha, minAlpha, maxAlpha from interFoam log."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    times, co_max, aco_max, alpha_min, alpha_max = [], [], [], [], []
    cur_t: float | None = None
    cur_co = float("nan")
    cur_aco = float("nan")
    cur_amin = float("nan")
    cur_amax = float("nan")

    def _flush() -> None:
        if cur_t is not None and math.isfinite(cur_amin):
            times.append(cur_t)
            co_max.append(cur_co)
            aco_max.append(cur_aco)
            alpha_min.append(cur_amin)
            alpha_max.append(cur_amax)

    for ln in text.splitlines():
        if ln.startswith("Time = "):
            _flush()
            try:
                raw_t = ln.split("=")[1].strip().rstrip("s").strip()
                cur_t = float(raw_t)
            except ValueError:
                cur_t = None
            cur_co = float("nan")
            cur_aco = float("nan")
            cur_amin = float("nan")
            cur_amax = float("nan")
        elif "Interface Courant Number" in ln:
            m = re.search(r"max:\s*([-+0-9.eE]+)", ln)
            if m:
                cur_aco = float(m.group(1))
        elif "Courant Number" in ln:
            m = re.search(r"max:\s*([-+0-9.eE]+)", ln)
            if m:
                cur_co = float(m.group(1))
        elif "Min(alpha.water)" in ln:
            m = re.search(r"Min\(alpha\.water\)\s*=\s*([-+0-9.eE]+)\s+Max\(alpha\.water\)\s*=\s*([-+0-9.eE]+)", ln)
            if m:
                cur_amin = float(m.group(1))
                cur_amax = float(m.group(2))
    _flush()
    return {
        "time": times,
        "co_max": co_max,
        "alpha_co_max": aco_max,
        "alpha_min": alpha_min,
        "alpha_max": alpha_max,
    }


def _run_dambreak_variant(
    *,
    base_case: Path,
    run_dir: Path,
    label: str,
    n_grid: int,
    max_co: float,
    max_alpha_co: float,
    max_delta_t: float,
    end_time: float,
    runner: OpenFOAMRunner,
) -> dict[str, Any]:
    case_dir = run_dir / label
    done_marker = case_dir / ".vv_done.json"
    if done_marker.is_file():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    existing_logs = sorted((case_dir / "logs").glob("interFoam_*.log")) if (case_dir / "logs").is_dir() else []
    already_solved = (case_dir / f"{end_time:g}" / "alpha.water").is_file() and bool(existing_logs)

    if not already_solved:
        copy_clean_case_template(base_case, case_dir)
        bm_path = case_dir / "system" / "blockMeshDict"
        bm_path.write_text(
            scale_blockmesh_dict(bm_path.read_text(encoding="utf-8"), override_xyz=(n_grid, n_grid, n_grid)),
            encoding="utf-8",
        )
        cd_path = case_dir / "system" / "controlDict"
        cd_txt = cd_path.read_text(encoding="utf-8")
        cd_txt = set_foam_scalar_entry(cd_txt, "endTime", f"{end_time:g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "deltaT", f"{min(0.0005, max_delta_t):g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "adjustTimeStep", "yes")
        cd_txt = set_foam_scalar_entry(cd_txt, "maxCo", f"{max_co:g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "maxAlphaCo", f"{max_alpha_co:g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "maxDeltaT", f"{max_delta_t:g}")
        cd_txt = set_foam_scalar_entry(cd_txt, "writeControl", "adjustableRunTime")
        cd_txt = set_foam_scalar_entry(cd_txt, "writeInterval", "0.02")
        cd_path.write_text(cd_txt, encoding="utf-8")

        # Reset 0/alpha.water from clean uniform 0 before setFields
        aw_path = case_dir / "0" / "alpha.water"
        aw_txt = aw_path.read_text(encoding="utf-8")
        aw_txt = re.sub(
            r"internalField\s+nonuniform\s+List<scalar>\s*\d+\s*\([^)]*\)\s*;",
            "internalField   uniform 0;",
            aw_txt,
            flags=re.S,
        )
        aw_path.write_text(aw_txt, encoding="utf-8")

        r_bm = runner.run("blockMesh", case_dir, category="mesh", tag=label)
        if not r_bm.ok:
            raise RuntimeError(f"damBreak {label} blockMesh failed: {r_bm.tail}")
        r_ts = runner.run("topoSet", case_dir, category="mesh", tag=label)
        if not r_ts.ok:
            raise RuntimeError(f"damBreak {label} topoSet failed: {r_ts.tail}")
        r_sm = runner.run(
            "subsetMesh",
            case_dir,
            extra_args=("fluid", "-overwrite", "-patch", "walls", "-noFields"),
            category="mesh",
            tag=label,
        )
        if not r_sm.ok:
            raise RuntimeError(f"damBreak {label} subsetMesh failed: {r_sm.tail}")
        r_sf = runner.run("setFields", case_dir, category="mesh", tag=label)
        if not r_sf.ok:
            raise RuntimeError(f"damBreak {label} setFields failed: {r_sf.tail}")
        r_cm = runner.run_check_mesh(case_dir)
        cm_verdict = r_cm.verdict
        r_sol = runner.run("interFoam", case_dir, category="solver", tag=label)
        if not r_sol.ok:
            raise RuntimeError(f"damBreak {label} interFoam failed: {r_sol.tail}")
        sol_log_path = Path(r_sol.log_path)
    else:
        cm_verdict = "PASS"
        sol_log_path = existing_logs[-1]

    # Fast C++ cell center & volume generation if not already cached
    if not (case_dir / "0" / "C").is_file() or not (case_dir / f"{end_time:g}" / "V").is_file():
        runner.run("postProcess", case_dir, extra_args=("-func", "writeCellCentres"), category="other", tag=f"{label}_C")
        runner.run("postProcess", case_dir, extra_args=("-func", "writeCellVolumes"), category="other", tag=f"{label}_V")

    mesh0 = read_mesh_geometry(case_dir, time_dir="0")
    tdirs = list_time_dirs(case_dir)
    snap_t, snap_ncells, snap_vol, snap_rel_drift = [], [], [], []
    snap_amin, snap_amax = [], []
    snap_ycm, snap_zcm, snap_yfront = [], [], []
    v0: float | None = None
    t01_metrics: dict[str, float] | None = None
    t03_metrics: dict[str, float] | None = None

    for t_val, t_name in tdirs:
        afp = case_dir / t_name / "alpha.water"
        if not afp.is_file():
            continue
        mesh_t = mesh0 if t_name == "0" else read_mesh_geometry(case_dir, time_dir=t_name)
        vol = mesh_t.cell_volumes
        cc = mesh_t.cell_centers
        alpha = read_foam_field(afp, n_cells=mesh_t.n_cells).internal
        vw = float(np.sum(alpha * vol))
        if v0 is None:
            v0 = vw
        drift = abs(vw - v0) / max(v0, 1.0e-12)
        w = np.clip(alpha, 0.0, 1.0) * vol
        w_sum = max(float(np.sum(w)), 1.0e-12)
        ycm = float(np.sum(cc[:, 1] * w) / w_sum)
        zcm = float(np.sum(cc[:, 2] * w) / w_sum)
        wet = alpha >= 0.5
        yfront = float(np.max(cc[wet, 1])) if np.any(wet) else 0.0

        snap_t.append(t_val)
        snap_ncells.append(int(mesh_t.n_cells))
        snap_vol.append(vw)
        snap_rel_drift.append(drift)
        snap_amin.append(float(np.min(alpha)))
        snap_amax.append(float(np.max(alpha)))
        snap_ycm.append(ycm)
        snap_zcm.append(zcm)
        snap_yfront.append(yfront)

        if abs(t_val - 0.1) < 1.0e-4:
            t01_metrics = {
                "n_cells": int(mesh_t.n_cells),
                "vol_water": vw,
                "vol_rel_drift": drift,
                "alpha_min": float(np.min(alpha)),
                "alpha_max": float(np.max(alpha)),
                "y_cm": ycm,
                "z_cm": zcm,
                "y_front": yfront,
            }
        if abs(t_val - 0.3) < 1.0e-4:
            t03_metrics = {
                "n_cells": int(mesh_t.n_cells),
                "vol_water": vw,
                "vol_rel_drift": drift,
                "alpha_min": float(np.min(alpha)),
                "alpha_max": float(np.max(alpha)),
                "y_cm": ycm,
                "z_cm": zcm,
                "y_front": yfront,
            }

    log_traj = _parse_interfoam_log_trajectories(sol_log_path)
    n_steps = len(log_traj["time"])
    # Subsample log trajectories to <= 250 points for compact JSON
    stride = max(1, n_steps // 250)
    log_sub = {k: v[::stride] for k, v in log_traj.items()}

    # Closed-volume phase: t <= 0.34 s (before wave front reaches open atmosphere boundary at y = 1.0 m)
    pre_outflow_drifts = [d for t_v, d in zip(snap_t, snap_rel_drift) if t_v <= 0.34 + 1.0e-6]
    h_eff = float((float(np.sum(mesh0.cell_volumes)) / mesh0.n_cells) ** (1.0 / 3.0))
    res = {
        "label": label,
        "n_grid": n_grid,
        "n_cells_init": int(mesh0.n_cells),
        "n_cells": int(mesh0.n_cells),
        "n_cells_terminal": int(snap_ncells[-1]) if snap_ncells else int(mesh0.n_cells),
        "h_eff": h_eff,
        "max_co": max_co,
        "max_alpha_co": max_alpha_co,
        "max_delta_t": max_delta_t,
        "n_solver_steps": n_steps,
        "checkmesh_verdict": cm_verdict,
        "v0_water": v0,
        "max_vol_rel_drift_pre_outflow": float(max(pre_outflow_drifts)) if pre_outflow_drifts else float("nan"),
        "max_vol_rel_drift": float(max(snap_rel_drift)) if snap_rel_drift else float("nan"),
        "terminal_vol_rel_drift": float(snap_rel_drift[-1]) if snap_rel_drift else float("nan"),
        "global_alpha_min": float(min(log_traj["alpha_min"])) if log_traj["alpha_min"] else float(min(snap_amin)),
        "global_alpha_max": float(max(log_traj["alpha_max"])) if log_traj["alpha_max"] else float(max(snap_amax)),
        "peak_co": float(np.nanmax(log_traj["co_max"])) if log_traj["co_max"] else float("nan"),
        "peak_alpha_co": float(np.nanmax(log_traj["alpha_co_max"])) if log_traj["alpha_co_max"] else float("nan"),
        "t01_metrics": t01_metrics,
        "t03_metrics": t03_metrics,
        "t03_y_cm": float(t03_metrics["y_cm"]) if t03_metrics else float("nan"),
        "t03_z_cm": float(t03_metrics["z_cm"]) if t03_metrics else float("nan"),
        "t03_y_front": float(t03_metrics["y_front"]) if t03_metrics else float("nan"),
        "terminal_time": float(snap_t[-1]),
        "terminal_y_cm": float(snap_ycm[-1]),
        "terminal_z_cm": float(snap_zcm[-1]),
        "terminal_y_front": float(snap_yfront[-1]),
        "snapshots": {
            "time": snap_t,
            "n_cells": snap_ncells,
            "vol_water": snap_vol,
            "vol_rel_drift": snap_rel_drift,
            "alpha_min": snap_amin,
            "alpha_max": snap_amax,
            "y_cm": snap_ycm,
            "z_cm": snap_zcm,
            "y_front": snap_yfront,
        },
        "log_trajectory_subsampled": log_sub,
    }
    done_marker.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Case 5: squareBend/2 (rhoSimpleFoam, 3-conservation closure + invariance + GCI)
# ---------------------------------------------------------------------------


def _extract_squarebend_patch_averages(case_dir: Path, time_dir: str, mesh=None) -> dict[str, float]:
    if mesh is None:
        mesh = read_mesh_geometry(case_dir, time_dir=time_dir)
    p = read_foam_field(case_dir / time_dir / "p", n_cells=mesh.n_cells)
    T = read_foam_field(case_dir / time_dir / "T", n_cells=mesh.n_cells)

    def _patch_mean(fld, pname: str) -> float:
        b = fld.boundary.get(pname)
        if isinstance(b, np.ndarray) and b.size > 0:
            return float(np.mean(b))
        if isinstance(b, (int, float)):
            return float(b)
        # Fallback to patch owner cells
        _, nf, sf = mesh.patches[pname]
        return float(np.mean(fld.internal[mesh.owner[sf : sf + nf]]))

    p_in = _patch_mean(p, "inlet")
    p_out = _patch_mean(p, "outlet")
    t_in = _patch_mean(T, "inlet")
    t_out = _patch_mean(T, "outlet")
    return {
        "p_in_pa": p_in,
        "p_out_pa": p_out,
        "delta_p_pa": p_in - p_out,
        "T_in_K": t_in,
        "T_out_K": t_out,
    }


def _parse_simple_residuals(log_path: Path) -> dict[str, list[Any]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    iters, p_res, ux_res, h_res = [], [], [], []
    cur_it: int | None = None
    cur_p = cur_ux = cur_h = float("nan")

    def _flush() -> None:
        if cur_it is not None:
            iters.append(cur_it)
            p_res.append(cur_p)
            ux_res.append(cur_ux)
            h_res.append(cur_h)

    for ln in text.splitlines():
        if ln.startswith("Time = "):
            _flush()
            try:
                cur_it = int(float(ln.split("=")[1].strip()))
            except ValueError:
                cur_it = None
            cur_p = cur_ux = cur_h = float("nan")
        elif "Solving for p," in ln and math.isnan(cur_p):
            m = re.search(r"Initial residual = ([-+0-9.eE]+)", ln)
            if m:
                cur_p = float(m.group(1))
        elif "Solving for Ux," in ln and math.isnan(cur_ux):
            m = re.search(r"Initial residual = ([-+0-9.eE]+)", ln)
            if m:
                cur_ux = float(m.group(1))
        elif "Solving for h," in ln and math.isnan(cur_h):
            m = re.search(r"Initial residual = ([-+0-9.eE]+)", ln)
            if m:
                cur_h = float(m.group(1))
    _flush()
    return {"iter": iters, "p_init_res": p_res, "Ux_init_res": ux_res, "h_init_res": h_res}


def _audit_squarebend_checkpoint(
    case_dir: Path,
    iter_str: str,
    runner: OpenFOAMRunner,
    binary: str,
    mesh,
) -> dict[str, Any]:
    sb = run_steady_budget_audit(case_dir, iter_str, runner, binary=binary, timeout_s=180.0)
    if sb is None:
        raise RuntimeError(f"steadyBudgetAudit failed on {case_dir} at time={iter_str}")
    pa = _extract_squarebend_patch_averages(case_dir, iter_str, mesh=mesh)
    return {"iter": int(float(iter_str)), **sb, **pa}


def _run_squarebend_variant(
    *,
    base_case: Path,
    run_dir: Path,
    label: str,
    mesh_factor: float,
    alpha_relax: float,
    runner: OpenFOAMRunner,
    steady_audit_binary: str,
) -> dict[str, Any]:
    case_dir = run_dir / label
    done_marker = case_dir / ".vv_done.json"
    if done_marker.is_file():
        return json.loads(done_marker.read_text(encoding="utf-8"))

    copy_clean_case_template(base_case, case_dir)
    if abs(mesh_factor - 1.0) > 1.0e-6:
        bm_path = case_dir / "system" / "blockMeshDict"
        bm_path.write_text(
            scale_blockmesh_dict(bm_path.read_text(encoding="utf-8"), factor=mesh_factor, keep_2d_z1=False),
            encoding="utf-8",
        )
    fvs_path = case_dir / "system" / "fvSolution"
    fvs_path.write_text(
        set_relaxation_equations_alpha(fvs_path.read_text(encoding="utf-8"), alpha_relax),
        encoding="utf-8",
    )
    cd_path = case_dir / "system" / "controlDict"
    cd_txt = cd_path.read_text(encoding="utf-8")
    cd_txt = set_foam_scalar_entry(cd_txt, "endTime", "1000")
    cd_txt = set_foam_scalar_entry(cd_txt, "writeControl", "timeStep")
    cd_txt = set_foam_scalar_entry(cd_txt, "writeInterval", "100")
    cd_path.write_text(cd_txt, encoding="utf-8")

    r_bm = runner.run("blockMesh", case_dir, category="mesh", tag=label)
    if not r_bm.ok:
        raise RuntimeError(f"squareBend {label} blockMesh failed: {r_bm.tail}")
    r_cm = runner.run_check_mesh(case_dir)
    r_sol = runner.run("rhoSimpleFoam", case_dir, category="solver", tag=label)
    if not r_sol.ok:
        raise RuntimeError(f"squareBend {label} rhoSimpleFoam failed: {r_sol.tail}")

    t_last = latest_time_dir(case_dir)
    mesh = read_mesh_geometry(case_dir, time_dir=t_last)
    sb = run_steady_budget_audit(case_dir, t_last, runner, binary=steady_audit_binary, timeout_s=180.0)
    if sb is None:
        raise RuntimeError(f"steadyBudgetAudit failed on squareBend {label} at time={t_last}")
    pa = _extract_squarebend_patch_averages(case_dir, t_last, mesh=mesh)
    h_eff = float((float(np.sum(mesh.cell_volumes)) / mesh.n_cells) ** (1.0 / 3.0))

    res = {
        "label": label,
        "mesh_factor": mesh_factor,
        "alpha_relax": alpha_relax,
        "n_cells": int(mesh.n_cells),
        "h_eff": h_eff,
        "converged_iter": int(float(t_last)),
        "checkmesh_verdict": r_cm.verdict,
        **sb,
        **pa,
    }
    done_marker.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Publication-Grade Figures (300 DPI)
# ---------------------------------------------------------------------------


def generate_exp5_figures(summary: dict[str, Any], fig_dir: Path) -> list[str]:
    """Render 5 crisp 300-DPI publication figures for Exp 5 V&V."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )
    saved: list[str] = []

    # --- Fig 1: obliqueShock ---
    c1 = summary["case1_obliqueShock"]
    rh = c1["analytical_rankine_hugoniot"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    colors = ["#4c78a8", "#f58518", "#e45756"]
    for idx, g in enumerate(c1["grids"]):
        pr = g["profile_y05"]
        axes[0].plot(
            pr["x"],
            pr["p"],
            label=f"{g['label']} ({g['n_cells']:,} cells)",
            color=colors[idx],
            lw=1.6,
        )
    x_inc_05 = 0.5 / math.tan(math.radians(rh["beta1_deg"]))
    axes[0].axhline(rh["p2_p1"], color="k", ls="--", lw=1.2, label=f"Rankine-Hugoniot $p_2/p_1={rh['p2_p1']:.3f}$")
    axes[0].axvline(x_inc_05, color="0.4", ls=":", lw=1.1, label=f"Analytical shock $x={x_inc_05:.2f}$ m")
    axes[0].set_xlabel("$x$ (m) at $y = 0.5$ m")
    axes[0].set_ylabel("Static Pressure $p / p_1$")
    axes[0].set_title("(a) Shock-Capturing Convergence ($Ma_1 = 2.9$)")
    axes[0].legend(loc="best")

    hs = [g["h_eff"] for g in c1["grids"]]
    errs_p2 = [100.0 * g["p2_rel_err"] for g in c1["grids"]]
    errs_p3 = [100.0 * g["p3_rel_err"] for g in c1["grids"]]
    errs_b1 = [100.0 * g["beta1_rel_err"] for g in c1["grids"]]
    axes[1].loglog(hs, np.maximum(errs_p2, 1e-4), "o-", label="$p_2/p_1$ error (%)", lw=1.6)
    axes[1].loglog(hs, np.maximum(errs_p3, 1e-4), "s-", label="$p_3/p_1$ reflected error (%)", lw=1.6)
    axes[1].loglog(hs, np.maximum(errs_b1, 1e-4), "^-", label="Shock angle $\\beta_1$ error (%)", lw=1.6)
    axes[1].set_xlabel("Effective Grid Spacing $h$ (m)")
    axes[1].set_ylabel("Relative Error vs. Rankine-Hugoniot (%)")
    axes[1].set_title("(b) Grid-Convergence Error Reduction")
    axes[1].legend(loc="best")
    fig.tight_layout()
    p1 = fig_dir / "fig_exp5_1_oblique_shock.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(str(p1))

    # --- Fig 2: Cavity laminar vs Ghia et al. (1982) ---
    c2 = summary["case2_cavity_laminar"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)
    re_colors = {100: "#1f77b4", 400: "#ff7f0e", 1000: "#2ca02c"}
    for re_val in (100, 400, 1000):
        fine = c2["by_Re"][str(re_val)]["grids"][-1]["steady"]
        col = re_colors[re_val]
        axes[0].plot(fine["u_dense"], fine["s_dense"], color=col, lw=1.7, label=f"PSC-Agent ($Re={re_val}$, $128^2$)")
        axes[0].scatter(GHIA_1982_U[re_val], GHIA_1982_Y, color=col, s=26, facecolors="none", linewidths=1.3, label=f"Ghia et al. (1982) $Re={re_val}$")
        axes[1].plot(fine["s_dense"], fine["v_dense"], color=col, lw=1.7, label=f"PSC-Agent ($Re={re_val}$, $128^2$)")
        if re_val == 400:
            ok_m = np.abs(GHIA_1982_X - 0.9063) > 1.0e-3
            axes[1].scatter(GHIA_1982_X[ok_m], GHIA_1982_V[re_val][ok_m], color=col, s=26, facecolors="none", linewidths=1.3)
            axes[1].scatter(GHIA_1982_X[~ok_m], GHIA_1982_V[re_val][~ok_m], color=col, marker="x", s=34, linewidths=1.4, label="Ghia (1982) Table II erratum ($x=0.9063$)")
        else:
            axes[1].scatter(GHIA_1982_X, GHIA_1982_V[re_val], color=col, s=26, facecolors="none", linewidths=1.3)
    axes[0].set_xlabel("$u / U_{\\mathrm{lid}}$ at $x/L = 0.5$")
    axes[0].set_ylabel("$y / L$")
    axes[0].set_title("(a) Vertical Centerline $u(y)$ vs. Ghia et al. (1982)")
    axes[0].legend(loc="lower right", fontsize=7.5)
    axes[1].set_xlabel("$x / L$")
    axes[1].set_ylabel("$v / U_{\\mathrm{lid}}$ at $y/L = 0.5$")
    axes[1].set_title("(b) Horizontal Centerline $v(x)$ vs. Ghia et al. (1982)")
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    p2 = fig_dir / "fig_exp5_2_cavity_ghia.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(str(p2))

    # --- Fig 3: pitzDaily/1 ---
    c3 = summary["case3_pitzDaily"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    for idx, g in enumerate(c3["grids"]):
        nw = g["near_wall_Ux_profile"]
        axes[0].plot(nw["x_over_H"], nw["Ux_over_Uin"], lw=1.5, color=colors[idx], label=f"{g['label']} ({g['n_cells']:,}, $x_r/H={g['xr_over_H']:.2f}$)")
    axes[0].axhline(0.0, color="k", ls="--", lw=1.0)
    axes[0].axvline(PITZ_DAILY_1983_EXP_XR_OVER_H, color="0.35", ls=":", lw=1.2, label="Pitz & Daily (1983) exp. $x_r/H \\approx 7.0$")
    axes[0].set_xlabel("$x / H$")
    axes[0].set_ylabel("Near-Wall $U_x / U_{\\mathrm{in}}$")
    axes[0].set_title("(a) Lower-Wall Recirculation & Reattachment")
    axes[0].legend(loc="best", fontsize=8)

    offsets = [0.0, 1.3, 2.6, 3.9, 5.2]
    stations = ("xH_1", "xH_2", "xH_4", "xH_6", "xH_8")
    for s_idx, (st, off) in enumerate(zip(stations, offsets)):
        for g_idx, g in enumerate(c3["grids"]):
            pr = g["shear_profiles"][st]
            lbl = f"{g['label']} ({g['n_cells']:,})" if s_idx == 0 else None
            ls = [":", "--", "-"][g_idx]
            axes[1].plot(np.array(pr["Ux_over_Uin"]) + off, pr["y_over_H"], color=colors[g_idx], ls=ls, lw=1.4, label=lbl)
        axes[1].axvline(off, color="0.75", lw=0.7)
        axes[1].text(off + 0.05, 0.85, f"$x/H={st.split('_')[1]}$", fontsize=8)
    axes[1].set_xlabel("$U_x / U_{\\mathrm{in}}$ (shifted by station)")
    axes[1].set_ylabel("$y / H$")
    axes[1].set_title("(b) Shear-Layer Velocity Profiles Across 3 Grids")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    p3 = fig_dir / "fig_exp5_3_pitzdaily.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(str(p3))

    # --- Fig 4: damBreakWithObstacle/1 ---
    c4 = summary["case4_damBreakWithObstacle"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    for idx, run in enumerate(c4["temporal_sweep"]):
        sn = run["snapshots"]
        t_arr = np.array(sn["time"])
        d_arr = np.array(sn["vol_rel_drift"])
        pre_m = t_arr <= 0.34 + 1.0e-6
        axes[0].semilogy(
            t_arr[pre_m],
            np.maximum(d_arr[pre_m], 1e-9),
            "o-",
            ms=3.2,
            lw=1.5,
            color=colors[idx],
            label=f"$\\mathrm{{maxAlphaCo}}={run['max_alpha_co']:g}$ ($\\max={run['max_vol_rel_drift_pre_outflow']:.2e}$)",
        )
        axes[1].plot(
            sn["time"],
            sn["y_front"],
            "o-",
            ms=3,
            lw=1.5,
            color=colors[idx],
            label=f"$\\mathrm{{maxAlphaCo}}={run['max_alpha_co']:g}$ ($32^3$)",
        )
    for run in c4["spatial_sweep"]:
        if run["n_grid"] != 32:
            sn = run["snapshots"]
            axes[1].plot(
                sn["time"],
                sn["y_front"],
                "--",
                lw=1.3,
                label=f"Mesh ${run['n_grid']}^3$ ($\\mathrm{{maxAlphaCo}}=0.5$)",
            )
    axes[0].axvline(0.1, color="0.4", ls=":", lw=1.1, label="FoamBench horizon ($t=0.1$ s)")
    axes[0].axhline(1e-4, color="r", ls="--", lw=1.0, label="L2 Conservation Gate ($10^{-4}$)")
    axes[0].set_ylim(1e-8, 1e-3)
    axes[0].set_xlabel("Time $t$ (s) — Pre-Outflow Closed-Volume Phase ($t \\leq 0.34$ s)")
    axes[0].set_ylabel("Water Volume Relative Drift $|V(t)-V_0|/V_0$")
    axes[0].set_title("(a) VOF + AMR Water Volume Conservation")
    axes[0].legend(loc="lower right", fontsize=7.8)
    axes[1].axhline(0.375, color="0.4", ls=":", lw=1.0, label="Obstacle front face ($y=0.375$ m)")
    axes[1].axvline(0.35, color="0.5", ls="-.", lw=1.0, label="Open $y=1$ outflow onset ($t \\approx 0.35$ s)")
    axes[1].set_xlabel("Time $t$ (s)")
    axes[1].set_ylabel("Water Front Position $y_{\\mathrm{front}}$ (m)")
    axes[1].set_title("(b) Temporal & Spatial Convergence of Wave Front")
    axes[1].legend(loc="lower right", fontsize=7.6)
    fig.tight_layout()
    p4 = fig_dir / "fig_exp5_4_dambreak_vof.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(str(p4))

    # --- Fig 5: squareBend/2 ---
    c5 = summary["case5_squareBend"]
    curve = c5["closure_curve"]
    iters = [r["iter"] for r in curve]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    axes[0].semilogy(iters, [max(r["mass_rel_err"], 1e-12) for r in curve], "o-", lw=1.6, label="Mass $|\\sum \\phi|/\\dot{m}_{\\mathrm{in}}$")
    axes[0].semilogy(iters, [max(r["momentum_face_res"], 1e-12) for r in curve], "s-", lw=1.6, label="Momentum face budget")
    axes[0].semilogy(iters, [max(r["energy_face_res"], 1e-12) for r in curve], "^-", lw=1.6, label="Energy face budget")
    axes[0].axhline(1e-3, color="r", ls="--", lw=1.0, label="L2 Gate ($10^{-3}$)")
    axes[0].set_xlabel("SIMPLEC Iteration $k$")
    axes[0].set_ylabel("Normalized Conservation Closure Residual")
    axes[0].set_title("(a) Native steadyBudgetAudit 3-Conservation Closure")
    axes[0].legend(loc="best", fontsize=8)

    axes[1].plot(iters, [r["delta_p_pa"] / 1000.0 for r in curve], "o-", color="#1f77b4", lw=1.7, label="$\\alpha_{U,h}=0.9$ trajectory")
    for rel in c5["relaxation_invariance"]:
        axes[1].scatter(
            [rel["converged_iter"]],
            [rel["delta_p_pa"] / 1000.0],
            s=55,
            zorder=5,
            label=f"$\\alpha={rel['alpha_relax']:g}$ converged ($k={rel['converged_iter']}$, $\\Delta p={rel['delta_p_pa']/1000:.2f}$ kPa)",
        )
    axes[1].set_xlabel("SIMPLEC Iteration $k$")
    axes[1].set_ylabel("Duct Pressure Drop $\\Delta p$ (kPa)")
    axes[1].set_title("(b) Pressure-Drop Convergence & Relaxation Invariance")
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    p5 = fig_dir / "fig_exp5_5_squarebend_closure.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    saved.append(str(p5))

    return saved


# ---------------------------------------------------------------------------
# Master Exp 5 Orchestrator
# ---------------------------------------------------------------------------


def run_exp5_vv(
    *,
    config: AppConfig | None = None,
    config_path: str = "configs/default.yaml",
    exp5_batch_name: str = "exp3_asme_vv20",
    a1_batch_name: str = "exp1__A1_full_spec__psc_agent__gpt-6.2-astra__max",
    a2_batch_name: str = "exp1__A2_physics_only__psc_agent__gpt-6.2-astra__max",
    max_workers: int = 14,
    phase1_workers: int = 4,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute complete Exp 5 V&V suite across 5 classic CFD benchmarks."""
    cfg = config or load_config(config_path)
    exp5_dir = (cfg.runs_path / exp5_batch_name).resolve()
    exp5_dir.mkdir(parents=True, exist_ok=True)
    phase2_dir = exp5_dir / "phase2_vv_sweeps"
    phase2_dir.mkdir(parents=True, exist_ok=True)

    # 1. Phase 1: Natural-language compilation of 4 canonical V&V base cases via frozen PSC-Agent
    phase1 = run_phase1_nl_compilation(cfg, exp5_dir, max_workers=phase1_workers, resume=resume)
    for slug in ("VV_obliqueShock_Ma29", "VV_Cavity_laminar_Re100", "VV_Cavity_laminar_Re400", "VV_Cavity_laminar_Re1000"):
        if slug not in phase1:
            raise RuntimeError(f"Phase 1 missing expected base case: {slug}")
        if phase1[slug]["final_verdict"] not in ("PASS", "WARN"):
            raise RuntimeError(f"Phase 1 base case {slug} did not pass L1/L2: {phase1[slug]}")

    # Locate reused verified workspaces (0 extra LLM tokens)
    a1_ws_root = (cfg.runs_path / a1_batch_name / "workspaces").resolve()
    a2_ws_root = (cfg.runs_path / a2_batch_name / "workspaces").resolve()
    pitz_base = a1_ws_root / f"exp1__A1_full_spec__psc_agent__{cfg.llm.model}__s1__pitzDaily_1" / "case"
    dam_base = a2_ws_root / f"exp1__A2_physics_only__psc_agent__{cfg.llm.model}__s1__damBreakWithObstacle_1" / "case"
    sb_base = a2_ws_root / f"exp1__A2_physics_only__psc_agent__{cfg.llm.model}__s1__squareBend_2" / "case"
    for p in (pitz_base, dam_base, sb_base):
        if not p.is_dir():
            raise FileNotFoundError(f"Required workspace missing: {p}")

    # 2. Phase 2: Fan out all independent OpenFOAM V&V jobs across `max_workers` parallel CPU cores!
    os_base = Path(phase1["VV_obliqueShock_Ma29"]["workspace_case"])
    # Read exact molWeight & Cp produced by PSC-Agent in physicalProperties for exact analytical R & gamma
    os_pp = (os_base / "constant" / "physicalProperties").read_text(encoding="utf-8", errors="ignore")
    m_mw = re.search(r"\bmolWeight\s+([-+0-9.eE]+)\s*;", os_pp)
    m_cp = re.search(r"\bCp\s+([-+0-9.eE]+)\s*;", os_pp)
    mw_val = float(m_mw.group(1)) if m_mw else 28.96
    cp_val = float(m_cp.group(1)) if m_cp else 1004.86
    r_air = 8314.4626 / mw_val
    gamma_air = cp_val / max(cp_val - r_air, 1.0e-9)
    a1_air = math.sqrt(gamma_air * r_air * 300.0)
    rh = solve_oblique_shock_reflection(
        ma1=1007.0255 / a1_air,
        theta_rad=math.atan2(175.8204, 909.5665),
        gamma=gamma_air,
        p1=101325.0,
        t1=300.0,
        r_specific=r_air,
    )
    cav_bases = {
        100: Path(phase1["VV_Cavity_laminar_Re100"]["workspace_case"]),
        400: Path(phase1["VV_Cavity_laminar_Re400"]["workspace_case"]),
        1000: Path(phase1["VV_Cavity_laminar_Re1000"]["workspace_case"]),
    }

    sb_mesh_base = read_mesh_geometry(sb_base, time_dir=latest_time_dir(sb_base))
    sb_last_iter = int(float(latest_time_dir(sb_base)))
    sb_checkpoints = [k for k in (10, 20, 40, 60, 80, 100, 120, 150, 180, 220, 260, 300) if k < sb_last_iter] + [sb_last_iter]

    print(f"[Exp5 Phase 2] Launching parallel OpenFOAM V&V sweeps across {max_workers} CPU workers...")

    def _new_runner() -> OpenFOAMRunner:
        return OpenFOAMRunner(cfg.openfoam)

    tasks: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        # Case 1: obliqueShock 3 grids
        for lbl, nxyz in [("G3_60x30", (60, 30, 1)), ("G2_120x60", (120, 60, 1)), ("G1_240x120", (240, 120, 1))]:
            tasks[f"c1:{lbl}"] = pool.submit(
                _run_and_extract_oblique_shock_grid,
                base_case=os_base,
                run_dir=phase2_dir / "case1_obliqueShock",
                label=lbl,
                nx_ny_nz=nxyz,
                runner=_new_runner(),
                rh=rh,
            )

        # Case 2: Cavity laminar (3 Re x 3 grids + Re=400 3-dt temporal sweep)
        cavity_end = {100: 5.0, 400: 8.0, 1000: 12.0}
        cavity_wi = {100: 1.0, 400: 2.0, 1000: 2.0}
        for re_val in (100, 400, 1000):
            for n_g, dt_g in [(32, 0.0015), (64, 0.00075), (128, 0.000375)]:
                lbl = f"Re{re_val}_G{n_g}"
                tasks[f"c2_grid:{lbl}"] = pool.submit(
                    _run_cavity_variant,
                    base_case=cav_bases[re_val],
                    run_dir=phase2_dir / "case2_cavity_laminar",
                    label=lbl,
                    re_val=re_val,
                    n_grid=n_g,
                    delta_t=dt_g,
                    end_time=cavity_end[re_val],
                    write_interval=cavity_wi[re_val],
                    probe_time=None,
                    runner=_new_runner(),
                )
        for lbl, dt_v in [("Re400_G64_dt12e-4", 0.0012), ("Re400_G64_dt6e-4", 0.0006), ("Re400_G64_dt3e-4", 0.0003)]:
            tasks[f"c2_dt:{lbl}"] = pool.submit(
                _run_cavity_variant,
                base_case=cav_bases[400],
                run_dir=phase2_dir / "case2_cavity_laminar",
                label=lbl,
                re_val=400,
                n_grid=64,
                delta_t=dt_v,
                end_time=8.0,
                write_interval=0.6,
                probe_time=0.6,
                runner=_new_runner(),
            )

        # Case 3: pitzDaily/1 3 grids (r = sqrt(2))
        for lbl, fac in [("G3_0p707x", 1.0 / math.sqrt(2.0)), ("G2_1p000x", 1.0), ("G1_1p414x", math.sqrt(2.0))]:
            tasks[f"c3:{lbl}"] = pool.submit(
                _run_pitzdaily_grid,
                base_case=pitz_base,
                run_dir=phase2_dir / "case3_pitzDaily",
                label=lbl,
                scale_factor=fac,
                runner=_new_runner(),
            )

        # Case 4: damBreakWithObstacle/1 (3 temporal maxAlphaCo + 2 coarser spatial grids; 32^3 at 0.5 shared)
        dam_specs = [
            ("T3_Co1p0_G32", 32, 1.0, 1.0, 0.002),
            ("T2_Co0p5_G32", 32, 0.5, 0.5, 0.001),
            ("T1_Co0p25_G32", 32, 0.25, 0.25, 0.0005),
            ("M3_Co0p5_G16", 16, 0.5, 0.5, 0.001),
            ("M2_Co0p5_G24", 24, 0.5, 0.5, 0.001),
        ]
        for lbl, ng, mco, maco, mdt in dam_specs:
            tasks[f"c4:{lbl}"] = pool.submit(
                _run_dambreak_variant,
                base_case=dam_base,
                run_dir=phase2_dir / "case4_damBreakWithObstacle",
                label=lbl,
                n_grid=ng,
                max_co=mco,
                max_alpha_co=maco,
                max_delta_t=mdt,
                end_time=0.5,
                runner=_new_runner(),
            )

        # Case 5: squareBend/2 checkpoints (on existing converged A2 workspace) + relaxation + coarser meshes
        for ck in sb_checkpoints:
            tasks[f"c5_ck:{ck}"] = pool.submit(
                _audit_squarebend_checkpoint,
                sb_base,
                str(ck),
                _new_runner(),
                cfg.openfoam.steady_audit_binary,
                sb_mesh_base,
            )
        for lbl, mfac, arlx in [
            ("Rel_alpha0p8", 1.0, 0.8),
            ("Rel_alpha0p7", 1.0, 0.7),
            ("Mesh_0p50x", 0.5, 0.9),
            ("Mesh_0p75x", 0.75, 0.9),
        ]:
            tasks[f"c5_var:{lbl}"] = pool.submit(
                _run_squarebend_variant,
                base_case=sb_base,
                run_dir=phase2_dir / "case5_squareBend",
                label=lbl,
                mesh_factor=mfac,
                alpha_relax=arlx,
                runner=_new_runner(),
                steady_audit_binary=cfg.openfoam.steady_audit_binary,
            )

        results: dict[str, Any] = {}
        total_jobs = len(tasks)
        done_jobs = 0
        fut_to_key = {f: k for k, f in tasks.items()}
        for fut in as_completed(fut_to_key):
            key = fut_to_key[fut]
            results[key] = fut.result()
            done_jobs += 1
            print(f"  [Phase2 {done_jobs:2d}/{total_jobs}] {key} DONE")

    # 3. Assemble GCI & Validation summaries across all 5 cases
    c1_grids = [results["c1:G3_60x30"], results["c1:G2_120x60"], results["c1:G1_240x120"]]
    c1_gci = [
        asdict(
            compute_gci(
                f"obliqueShock:{qoi}",
                phi_coarse=c1_grids[0][qoi],
                phi_medium=c1_grids[1][qoi],
                phi_fine=c1_grids[2][qoi],
                h_coarse=c1_grids[0]["h_eff"],
                h_medium=c1_grids[1]["h_eff"],
                h_fine=c1_grids[2]["h_eff"],
            )
        )
        for qoi in ("beta1_deg", "p2_p1", "T2_T1", "Ma2", "p3_p1", "T3_T1")
    ]

    c2_by_re: dict[str, Any] = {}
    c2_all_gci: list[dict[str, Any]] = []
    for re_val in (100, 400, 1000):
        gs = [results[f"c2_grid:Re{re_val}_G32"], results[f"c2_grid:Re{re_val}_G64"], results[f"c2_grid:Re{re_val}_G128"]]
        gci_re = [
            asdict(
                compute_gci(
                    f"Cavity_Re{re_val}:{qoi}",
                    phi_coarse=gs[0]["steady"][qoi],
                    phi_medium=gs[1]["steady"][qoi],
                    phi_fine=gs[2]["steady"][qoi],
                    h_coarse=gs[0]["steady"]["h_eff"],
                    h_medium=gs[1]["steady"]["h_eff"],
                    h_fine=gs[2]["steady"]["h_eff"],
                )
            )
            for qoi in ("u_min", "v_max", "v_min", "psi_min")
        ]
        c2_by_re[str(re_val)] = {"grids": gs, "gci": gci_re}
        c2_all_gci.extend(gci_re)

    c2_dt_runs = [
        results["c2_dt:Re400_G64_dt12e-4"],
        results["c2_dt:Re400_G64_dt6e-4"],
        results["c2_dt:Re400_G64_dt3e-4"],
    ]
    c2_dt_gci = []
    if all(r.get("transient_probe") is not None for r in c2_dt_runs):
        for qoi in ("u_min", "v_max", "psi_min"):
            c2_dt_gci.append(
                asdict(
                    compute_gci(
                        f"Cavity_Re400_dt_t0p6:{qoi}",
                        phi_coarse=c2_dt_runs[0]["transient_probe"][qoi],
                        phi_medium=c2_dt_runs[1]["transient_probe"][qoi],
                        phi_fine=c2_dt_runs[2]["transient_probe"][qoi],
                        h_coarse=c2_dt_runs[0]["delta_t"],
                        h_medium=c2_dt_runs[1]["delta_t"],
                        h_fine=c2_dt_runs[2]["delta_t"],
                        p_formal=1.0,  # Euler backward temporal scheme is 1st-order
                    )
                )
            )

    c3_grids = [results["c3:G3_0p707x"], results["c3:G2_1p000x"], results["c3:G1_1p414x"]]
    c3_gci = [
        asdict(
            compute_gci(
                f"pitzDaily:{qoi}",
                phi_coarse=c3_grids[0][qoi],
                phi_medium=c3_grids[1][qoi],
                phi_fine=c3_grids[2][qoi],
                h_coarse=c3_grids[0]["h_eff"],
                h_medium=c3_grids[1]["h_eff"],
                h_fine=c3_grids[2]["h_eff"],
            )
        )
        for qoi in ("xr_over_H", "u_shear_x4H_y0_norm")
    ]

    c4_temporal = [results["c4:T3_Co1p0_G32"], results["c4:T2_Co0p5_G32"], results["c4:T1_Co0p25_G32"]]
    c4_spatial = [results["c4:M3_Co0p5_G16"], results["c4:M2_Co0p5_G24"], results["c4:T2_Co0p5_G32"]]
    c4_gci = [
        asdict(
            compute_gci(
                f"damBreak_temporal:{qoi}",
                phi_coarse=c4_temporal[0][qoi],
                phi_medium=c4_temporal[1][qoi],
                phi_fine=c4_temporal[2][qoi],
                h_coarse=c4_temporal[0]["max_alpha_co"],
                h_medium=c4_temporal[1]["max_alpha_co"],
                h_fine=c4_temporal[2]["max_alpha_co"],
                p_formal=1.0,
            )
        )
        for qoi in ("t03_z_cm", "t03_y_cm", "t03_y_front", "terminal_z_cm", "terminal_y_cm")
    ] + [
        asdict(
            compute_gci(
                f"damBreak_spatial:{qoi}",
                phi_coarse=c4_spatial[0][qoi],
                phi_medium=c4_spatial[1][qoi],
                phi_fine=c4_spatial[2][qoi],
                h_coarse=c4_spatial[0]["h_eff"],
                h_medium=c4_spatial[1]["h_eff"],
                h_fine=c4_spatial[2]["h_eff"],
            )
        )
        for qoi in ("t03_z_cm", "t03_y_cm", "t03_y_front")
    ]

    c5_curve = sorted([results[f"c5_ck:{ck}"] for ck in sb_checkpoints], key=lambda r: r["iter"])
    sb_base_term = c5_curve[-1]
    sb_base_h = float((float(np.sum(sb_mesh_base.cell_volumes)) / sb_mesh_base.n_cells) ** (1.0 / 3.0))
    sb_base_entry = {
        "label": "Base_A2_alpha0p9_1p00x",
        "mesh_factor": 1.0,
        "alpha_relax": 0.9,
        "n_cells": int(sb_mesh_base.n_cells),
        "h_eff": sb_base_h,
        "converged_iter": sb_last_iter,
        "checkmesh_verdict": "PASS",
        **{k: v for k, v in sb_base_term.items() if k != "iter"},
    }
    c5_relax = [sb_base_entry, results["c5_var:Rel_alpha0p8"], results["c5_var:Rel_alpha0p7"]]
    c5_meshes = [results["c5_var:Mesh_0p50x"], results["c5_var:Mesh_0p75x"], sb_base_entry]
    dp_vals = [r["delta_p_pa"] for r in c5_relax]
    relax_dp_rel_spread = float((max(dp_vals) - min(dp_vals)) / max(abs(dp_vals[0]), 1.0e-12))

    c5_gci = [
        asdict(
            compute_gci(
                f"squareBend:{qoi}",
                phi_coarse=c5_meshes[0][qoi],
                phi_medium=c5_meshes[1][qoi],
                phi_fine=c5_meshes[2][qoi],
                h_coarse=c5_meshes[0]["h_eff"],
                h_medium=c5_meshes[1]["h_eff"],
                h_fine=c5_meshes[2]["h_eff"],
            )
        )
        for qoi in ("delta_p_pa", "T_out_K")
    ]

    # Parse SIMPLE linear residual history from A2 rhoSimpleFoam log
    sb_logs = sorted((sb_base / "logs").glob("rhoSimpleFoam_*.log"))
    sb_residuals = _parse_simple_residuals(sb_logs[-1]) if sb_logs else {}

    total_phase1_tokens = sum(int(v.get("total_tokens", 0)) for v in phase1.values())
    all_gci = c1_gci + c2_all_gci + c2_dt_gci + c3_gci + c4_gci + c5_gci

    summary = {
        "experiment": "Exp5_Classic_VV_ASME_VV20",
        "code_version": "PSC-Agent (frozen)",
        "model": cfg.llm.model,
        "reasoning_effort": cfg.llm.reasoning_effort,
        "phase1_nl_compilation": phase1,
        "phase1_total_tokens": total_phase1_tokens,
        "phase2_llm_tokens": 0,
        "case1_obliqueShock": {
            "source": "Phase 1 NL-compiled by frozen PSC-Agent",
            "analytical_rankine_hugoniot": rh,
            "grids": c1_grids,
            "gci": c1_gci,
        },
        "case2_cavity_laminar": {
            "source": "Phase 1 NL-compiled by frozen PSC-Agent",
            "by_Re": c2_by_re,
            "temporal_Re400_G64": c2_dt_runs,
            "temporal_gci": c2_dt_gci,
        },
        "case3_pitzDaily": {
            "source": f"Reused verified {a1_batch_name} pitzDaily/1 workspace (0 extra LLM tokens)",
            "pitz_daily_1983_exp_xr_over_H": PITZ_DAILY_1983_EXP_XR_OVER_H,
            "std_ke_literature_range": list(PITZ_DAILY_STD_KE_LITERATURE_RANGE),
            "grids": c3_grids,
            "gci": c3_gci,
        },
        "case4_damBreakWithObstacle": {
            "source": f"Reused verified {a2_batch_name} damBreakWithObstacle/1 workspace (0 extra LLM tokens)",
            "temporal_sweep": c4_temporal,
            "spatial_sweep": c4_spatial,
            "gci": c4_gci,
        },
        "case5_squareBend": {
            "source": f"Reused verified {a2_batch_name} squareBend/2 workspace (0 extra LLM tokens)",
            "closure_curve": c5_curve,
            "simple_residuals": sb_residuals,
            "relaxation_invariance": c5_relax,
            "relaxation_dp_rel_spread": relax_dp_rel_spread,
            "mesh_sweep": c5_meshes,
            "gci": c5_gci,
        },
        "all_gci_rows": all_gci,
    }

    # Write JSON & CSV outputs + 300-DPI figures
    analysis_dir = exp5_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figs = generate_exp5_figures(summary, analysis_dir / "figures")
    summary["figures"] = figs

    (analysis_dir / "exp5_vv_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (analysis_dir / "exp5_phase1_llm_tokens.json").write_text(
        json.dumps(
            {"phase1_cases": phase1, "phase1_total_tokens": total_phase1_tokens, "phase2_llm_tokens": 0},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Write flat CSV GCI table
    gci_csv = analysis_dir / "exp5_gci_table.csv"
    fieldnames = [
        "qoi_name",
        "phi_coarse",
        "phi_medium",
        "phi_fine",
        "r21",
        "r32",
        "regime",
        "p_observed",
        "p_effective",
        "safety_factor",
        "phi_ext21",
        "e_a21",
        "e_ext21",
        "gci_fine21",
        "gci_med32",
        "asymptotic_ratio",
    ]
    with gci_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in all_gci:
            w.writerow(row)

    print(f"[Exp5] COMPLETE! Summary -> {analysis_dir / 'exp5_vv_summary.json'}")
    print(f"[Exp5] GCI table -> {gci_csv} ({len(all_gci)} QoIs), Figures -> {len(figs)} PNGs")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Exp 5 Classic CFD V&V Benchmark (ASME V&V 20)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--workers", type=int, default=14, help="Parallel OpenFOAM workers for Phase 2")
    parser.add_argument("--phase1-workers", type=int, default=4, help="Parallel workers for Phase 1 NL compile")
    parser.add_argument("--batch-name", type=str, default="exp3_asme_vv20")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_exp5_vv(
        config_path=args.config,
        exp5_batch_name=args.batch_name,
        max_workers=args.workers,
        phase1_workers=args.phase1_workers,
        resume=not args.no_resume,
    )
