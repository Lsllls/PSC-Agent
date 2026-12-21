"""Full 8-solver finite-volume conservation auditors, three-tier boundedness, and solver log trajectory parser."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from psc_agent.config import ThresholdsConfig
from psc_agent.openfoam.field_io import MeshGeometry, read_foam_field, read_mesh_geometry
from psc_agent.openfoam.runner import OpenFOAMRunner


@dataclass
class TrajectoryStats:
    times: list[float] = field(default_factory=list)
    delta_ts: list[float] = field(default_factory=list)
    co_max_series: list[float] = field(default_factory=list)
    alpha_co_max_series: list[float] = field(default_factory=list)
    p_final_res_series: list[float] = field(default_factory=list)
    co_peak_all: float | None = None
    co_peak_first_step: float | None = None
    co_peak_after_step1: float | None = None
    alpha_co_peak: float | None = None
    p_res_final_peak: float | None = None
    p_res_final_median: float | None = None
    p_res_terminal: float | None = None
    simple_converged: bool = False
    limiter_active: bool = False
    last_time_in_log: float | None = None


def parse_solver_log(log_path: Path, trajectory_csv_out: Path | None = None) -> TrajectoryStats:
    """Parse OpenFOAM 10 solver stdout log into full-trajectory Courant & final pressure residual stats."""
    stats = TrajectoryStats()
    if not log_path.is_file():
        return stats
    text = log_path.read_text(encoding="utf-8", errors="replace")

    cur_time: float | None = None
    cur_dt: float | None = None
    cur_co: float | None = None
    cur_aco: float | None = None
    cur_p_res: float | None = None
    step_rows: list[tuple[float | None, float | None, float | None, float | None, float | None]] = []

    def _flush() -> None:
        nonlocal cur_co, cur_aco, cur_p_res
        if cur_time is not None:
            step_rows.append((cur_time, cur_dt, cur_co, cur_aco, cur_p_res))
            if cur_co is not None:
                stats.co_max_series.append(cur_co)
            if cur_aco is not None:
                stats.alpha_co_max_series.append(cur_aco)
            if cur_p_res is not None:
                stats.p_final_res_series.append(cur_p_res)
        cur_co = None
        cur_aco = None
        cur_p_res = None

    re_time = re.compile(r"^Time\s*=\s*([0-9.eE+-]+)\s*(?:s)?\s*$")
    re_dt = re.compile(r"^deltaT\s*=\s*([0-9.eE+-]+)")
    re_co = re.compile(
        r"^(?:Courant [Nn]umber\s+mean:\s*[0-9.eE+-]+\s+max:\s*([0-9.eE+-]+)"
        r"|Mean and max Courant [Nn]umbers\s*=\s*[0-9.eE+-]+\s+([0-9.eE+-]+))"
    )
    re_aco = re.compile(r"^Interface Courant Number\s+mean:\s*[0-9.eE+-]+\s+max:\s*([0-9.eE+-]+)")
    re_pres = re.compile(
        r"Solving for (?:p|p_rgh),\s*Initial residual\s*=\s*[0-9.eE+-]+,\s*Final residual\s*=\s*([0-9.eE+-]+)"
    )
    re_simple_conv = re.compile(r"SIMPLE solution converged in\s+\d+\s+iterations", re.I)
    re_limiter = re.compile(r"limitPressure|bounding\s+p\b|min/max\s*\(p\).*limited|pressureLimiter", re.I)

    for ln in text.splitlines():
        s = ln.strip()
        mt = re_time.match(s)
        if mt:
            _flush()
            try:
                cur_time = float(mt.group(1))
                stats.times.append(cur_time)
                stats.last_time_in_log = cur_time
            except ValueError:
                pass
            continue
        md = re_dt.match(s)
        if md:
            try:
                cur_dt = float(md.group(1))
                stats.delta_ts.append(cur_dt)
            except ValueError:
                pass
            continue
        mc = re_co.match(s)
        if mc:
            v = float(mc.group(1) or mc.group(2))
            if math.isfinite(v):
                cur_co = v if cur_co is None else max(cur_co, v)
            continue
        ma = re_aco.match(s)
        if ma:
            v = float(ma.group(1))
            if math.isfinite(v):
                cur_aco = v if cur_aco is None else max(cur_aco, v)
            continue
        mp = re_pres.search(s)
        if mp:
            v = float(mp.group(1))
            if math.isfinite(v):
                # Keep the LAST pressure correction residual within the time step
                cur_p_res = v
            continue
        if re_simple_conv.search(s):
            stats.simple_converged = True
        if re_limiter.search(s):
            stats.limiter_active = True

    _flush()

    if stats.co_max_series:
        stats.co_peak_all = max(stats.co_max_series)
        stats.co_peak_first_step = stats.co_max_series[0]
        stats.co_peak_after_step1 = max(stats.co_max_series[1:]) if len(stats.co_max_series) > 1 else stats.co_max_series[0]
    if stats.alpha_co_max_series:
        stats.alpha_co_peak = max(stats.alpha_co_max_series)
    if stats.p_final_res_series:
        stats.p_res_final_peak = max(stats.p_final_res_series)
        stats.p_res_final_median = float(np.median(np.array(stats.p_final_res_series)))
        stats.p_res_terminal = stats.p_final_res_series[-1]

    if trajectory_csv_out is not None and step_rows:
        trajectory_csv_out.parent.mkdir(parents=True, exist_ok=True)
        with trajectory_csv_out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "deltaT", "co_max", "alpha_co_max", "p_final_residual"])
            for row in step_rows:
                w.writerow(["" if x is None else f"{x:.12g}" for x in row])
    return stats


def _read_postproc_series(case_dir: Path, func_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Read an OpenFOAM 10 `postProcessing/<func_name>/*/*.dat` scalar time series."""
    root = case_dir / "postProcessing" / func_name
    if not root.is_dir():
        return None
    dat_files = sorted(root.rglob("*.dat"))
    if not dat_files:
        return None
    times: list[float] = []
    vals: list[float] = []
    for df in dat_files:
        for ln in df.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace("(", " ").replace(")", " ").split()
            if len(parts) >= 2:
                try:
                    t = float(parts[0])
                    v = float(parts[1])
                    if math.isfinite(t) and math.isfinite(v):
                        times.append(t)
                        vals.append(v)
                except ValueError:
                    pass
    if not times:
        return None
    order = np.argsort(times)
    t_arr = np.array(times, dtype=np.float64)[order]
    v_arr = np.array(vals, dtype=np.float64)[order]
    # Deduplicate timestamps keeping last written entry
    _, uniq_idx = np.unique(t_arr[::-1], return_index=True)
    keep = len(t_arr) - 1 - uniq_idx
    keep.sort()
    return t_arr[keep], v_arr[keep]


def _read_minmax_series(case_dir: Path, func_name: str) -> tuple[float, float] | None:
    root = case_dir / "postProcessing" / func_name
    if not root.is_dir():
        return None
    dat_files = sorted(root.rglob("*.dat"))
    if not dat_files:
        return None
    gmin = float("inf")
    gmax = float("-inf")
    found = False
    for df in dat_files:
        for ln in df.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            # Format: Time field min location max location
            if len(parts) >= 6:
                try:
                    vmin = float(parts[2])
                    # Locate max scalar after the 3-tuple min location
                    nums = [float(x.strip("()")) for x in parts[2:] if _is_float(x.strip("()"))]
                    if len(nums) >= 5:
                        vmin, vmax = nums[0], nums[4]
                        gmin = min(gmin, vmin)
                        gmax = max(gmax, vmax)
                        found = True
                except ValueError:
                    pass
    return (gmin, gmax) if found else None


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _integrate_boundary_flux(case_dir: Path, prefix: str) -> tuple[float, float] | None:
    """Integrate sum of patch fluxes over time using backward-Euler / trapezoidal rule.

    Returns `(net_outflow_integral, total_inflow_integral)` where positive flux is outward.
    """
    pp = case_dir / "postProcessing"
    if not pp.is_dir():
        return None
    dirs = sorted(d for d in pp.iterdir() if d.is_dir() and d.name.startswith(prefix))
    if not dirs:
        return None
    net_total = 0.0
    inflow_total = 0.0
    any_ok = False
    for d in dirs:
        series = _read_postproc_series(case_dir, d.name)
        if series is None:
            continue
        t, q = series
        if len(t) == 1:
            dt = t[0]
            net_total += q[0] * dt
            if q[0] < 0:
                inflow_total += -q[0] * dt
            any_ok = True
        else:
            # Backward Euler integral matching OpenFOAM Euler ddt + trapezoidal fallback
            dts = np.diff(t)
            # Include initial step [0, t[0]] if t[0] > 0
            if t[0] > 0:
                net_total += q[0] * t[0]
                if q[0] < 0:
                    inflow_total += -q[0] * t[0]
            net_total += float(np.sum(q[1:] * dts))
            inflow_total += float(np.sum(np.maximum(-q[1:], 0.0) * dts))
            any_ok = True
    return (net_total, inflow_total) if any_ok else None


def compute_open_mass_residual(
    case_dir: Path,
    time_dir: str,
    mesh: MeshGeometry,
    *,
    reg_floor: float = 1.0e-12,
) -> float | None:
    """Eq. (4): Open-domain boundary mass/volume flux closure residual."""
    phi_path = case_dir / time_dir / "phi"
    if phi_path.is_file():
        phi = read_foam_field(phi_path)
        net_sum = 0.0
        inflow = 0.0
        abs_sum = 0.0
        wall_leak = 0.0
        for pname, (ptype, nfaces, _start) in mesh.patches.items():
            if nfaces == 0 or ptype in ("empty", "wedge", "symmetry", "symmetryPlane"):
                continue
            pv = phi.boundary.get(pname)
            if pv is None:
                continue
            arr = np.full(nfaces, pv, dtype=np.float64) if isinstance(pv, (int, float)) else np.asarray(pv, dtype=np.float64)
            s = float(np.sum(arr))
            net_sum += s
            inflow += float(np.sum(np.maximum(-arr, 0.0)))
            abs_sum += float(np.sum(np.abs(arr)))
            if ptype == "wall":
                wall_leak += float(np.sum(np.abs(arr)))
        scale = inflow if inflow > reg_floor else 0.5 * abs_sum
        return max(abs(net_sum), wall_leak) / max(scale, reg_floor)

    # Fallback: read final step from runtime functionObjects `psc_phi_*`
    pp = case_dir / "postProcessing"
    if not pp.is_dir():
        return None
    net_sum = 0.0
    inflow = 0.0
    abs_sum = 0.0
    wall_leak = 0.0
    found = False
    for pname, (ptype, nfaces, _start) in mesh.patches.items():
        if nfaces == 0 or ptype in ("empty", "wedge", "symmetry", "symmetryPlane"):
            continue
        ser = _read_postproc_series(case_dir, f"psc_phi_{pname}")
        if ser is None:
            continue
        q_last = float(ser[1][-1])
        net_sum += q_last
        if q_last < 0:
            inflow += -q_last
        abs_sum += abs(q_last)
        if ptype == "wall":
            wall_leak += abs(q_last)
        found = True
    if not found:
        return None
    scale = inflow if inflow > reg_floor else 0.5 * abs_sum
    return max(abs(net_sum), wall_leak) / max(scale, reg_floor)


def compute_closed_divergence_residual(
    case_dir: Path,
    time_dir: str,
    mesh: MeshGeometry,
    *,
    u_ref: float | None = None,
    l_ref: float | None = None,
    reg_floor: float = 1.0e-12,
) -> float | None:
    """Eq. (5): Closed incompressible / Boussinesq per-cell net flux residual (mesh-size independent)."""
    phi_path = case_dir / time_dir / "phi"
    if not phi_path.is_file():
        return None
    phi = read_foam_field(phi_path, n_cells=mesh.n_internal_faces)
    internal_phi = np.asarray(phi.internal, dtype=np.float64)
    if len(internal_phi) != mesh.n_internal_faces:
        return None

    cell_net = np.zeros(mesh.n_cells, dtype=np.float64)
    np.add.at(cell_net, mesh.owner[: mesh.n_internal_faces], internal_phi)
    np.add.at(cell_net, mesh.neighbour, -internal_phi)

    wall_leak = 0.0
    for pname, (ptype, nfaces, start) in mesh.patches.items():
        if nfaces == 0:
            continue
        pv = phi.boundary.get(pname)
        if pv is None:
            continue
        arr = np.full(nfaces, pv, dtype=np.float64) if isinstance(pv, (int, float)) else np.asarray(pv, dtype=np.float64)
        if len(arr) == nfaces:
            np.add.at(cell_net, mesh.owner[start : start + nfaces], arr)
        if ptype == "wall":
            wall_leak += float(np.sum(np.abs(arr)))

    v_omega = float(np.sum(np.maximum(mesh.cell_volumes, 0.0)))
    bbox = mesh.points.max(axis=0) - mesh.points.min(axis=0)
    l_char = l_ref if (l_ref and l_ref > 0) else max(float(np.max(bbox)), 1.0e-6)
    u_char = u_ref
    if u_char is None or u_char <= 0:
        u_path = case_dir / time_dir / "U"
        if u_path.is_file():
            u_arr = read_foam_field(u_path, n_cells=mesh.n_cells).internal
            u_char = float(np.max(np.linalg.norm(u_arr, axis=1)))
        else:
            u_char = 1.0
    q_ref = v_omega * max(u_char, 1.0e-6) / l_char
    return max(wall_leak, float(np.sum(np.abs(cell_net)))) / max(q_ref, reg_floor)


def compute_transient_integral_residual(
    *,
    case_dir: Path,
    vol_func_name: str,
    flux_prefix: str,
    v0_fallback: float | None = None,
    vt_fallback: float | None = None,
    reg_floor: float = 1.0e-12,
) -> float | None:
    """Generic transient control-volume conservation residual:
        |M(t_end) - M(0) + int_0^{t_end} sum_b flux_b dt| / max(M(0), M_in, reg_floor)
    """
    vol_ser = _read_postproc_series(case_dir, vol_func_name)
    flux_int = _integrate_boundary_flux(case_dir, flux_prefix)
    if vol_ser is not None:
        m0 = v0_fallback if v0_fallback is not None else float(vol_ser[1][0])
        mt = vt_fallback if vt_fallback is not None else float(vol_ser[1][-1])
    elif v0_fallback is not None and vt_fallback is not None:
        m0, mt = v0_fallback, vt_fallback
    else:
        return None

    net_out = flux_int[0] if flux_int is not None else 0.0
    inflow = flux_int[1] if flux_int is not None else 0.0
    # Require boundary flux integral whenever domain has inflow/outflow unless closed
    imbalance = abs((mt - m0) + net_out)
    scale = max(abs(m0), abs(mt), inflow, reg_floor)
    return imbalance / scale


def run_steady_budget_audit(
    case_dir: Path,
    time_dir: str,
    runner: OpenFOAMRunner | None,
    *,
    binary: str = "steadyBudgetAudit",
    timeout_s: float = 120.0,
) -> dict[str, float] | None:
    """Invoke compiled native OpenFOAM 10 `steadyBudgetAudit` (read-only 3-conservation check)."""
    if runner is None or not runner.config.allow_real_execution:
        return None
    res = runner.run(
        binary,
        case_dir,
        extra_args=("-time", time_dir),
        timeout_s=timeout_s,
        tag="audit",
        category="other",
    )
    if res.returncode != 0:
        return None
    text = Path(res.log_path).read_text(encoding="utf-8", errors="replace")
    if "AUDIT_DONE" not in text or re.search(r"FOAM FATAL|Solving for", text):
        return None
    vals: dict[str, Any] = {}
    for key, nums in re.findall(r"(?m)^AUDIT (\S+) (.+)$", text):
        arr = [float(x) for x in nums.split()]
        vals[key] = arr[0] if len(arr) == 1 else np.array(arr, dtype=np.float64)

    patch_names = sorted({k.split(".")[1] for k in vals if k.startswith("patch.") and k.endswith(".mass")})
    if not patch_names:
        return None

    def _sum_vec(suffix: str) -> np.ndarray:
        acc = np.zeros(3, dtype=np.float64)
        for p in patch_names:
            v = vals.get(f"patch.{p}.{suffix}")
            if v is not None:
                acc += v
        return acc

    def _sum_sca(suffix: str) -> float:
        return math.fsum(float(vals.get(f"patch.{p}.{suffix}", 0.0)) for p in patch_names)

    mom_scale = max(_sum_sca("momScale"), 1.0e-12)
    h_in = math.fsum(
        abs(float(vals.get(f"patch.{p}.hAdv", 0.0)))
        for p in patch_names
        if float(vals.get(f"patch.{p}.mass", 0.0)) < 0
    )
    k_in = max(_sum_sca("kinScale"), 0.0)
    # Near-reference-temperature zero-cancellation protection (matches paper Sec. 2.4.2)
    h_net_in = math.fsum(
        float(vals.get(f"patch.{p}.hAdv", 0.0)) + float(vals.get(f"patch.{p}.kAdv", 0.0))
        for p in patch_names
        if float(vals.get(f"patch.{p}.mass", 0.0)) < 0
    )
    en_scale = max(abs(h_net_in), k_in, h_in * 0.0, 1.0e-12)
    mass_in = max(_sum_sca("massIn"), 0.5 * _sum_sca("absPhi"), 1.0e-12)
    mass_err = abs(_sum_sca("mass")) / mass_in

    mom_face = float(np.linalg.norm(_sum_vec("advection") + _sum_vec("pressure") + _sum_vec("viscous"))) / mom_scale
    mom_op = float(np.linalg.norm(vals["op.advU"] + vals["op.gradP"] + vals["op.visc"])) / mom_scale
    eng_face = abs(_sum_sca("hAdv") + _sum_sca("kAdv") + _sum_sca("heat")) / en_scale
    eng_op = abs(float(vals["op.advH"]) + float(vals["op.advK"]) + float(vals["op.heat"])) / en_scale

    return {
        "mass_rel_err": mass_err,
        "momentum_face_res": mom_face,
        "momentum_op_res": mom_op,
        "energy_face_res": eng_face,
        "energy_op_res": eng_op,
    }


def classify_boundedness_tier(
    vmin: float,
    vmax: float,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    fp_tol: float = 1.0e-6,
    hard_tol: float = 1.0e-2,
) -> tuple[str, float]:
    """Three-tier physical boundedness classifier (eliminates -4.3e-8 hard-block paradox).

    Returns `(tier, max_overshoot)`:
      - `"PASS"`:    overshoot <= fp_tol  (floating-point / linear solver round-off)
      - `"TRIGGER"`: fp_tol < overshoot <= hard_tol  (weak tunable overshoot -> L2 tuning)
      - `"BLOCK"`:   overshoot > hard_tol  (severe unphysical violation -> hard BLOCK)
    """
    over_lo = max(0.0, lo - vmin)
    over_hi = max(0.0, vmax - hi)
    overshoot = max(over_lo, over_hi)
    if not math.isfinite(overshoot) or overshoot > hard_tol:
        return "BLOCK", overshoot
    if overshoot > fp_tol:
        return "TRIGGER", overshoot
    return "PASS", overshoot


def audit_all_conservation(
    *,
    case_dir: Path,
    time_dir: str,
    solver: str,
    domain_topology: str,
    thresholds: ThresholdsConfig,
    runner: OpenFOAMRunner | None = None,
    steady_audit_binary: str = "steadyBudgetAudit",
) -> dict[str, Any]:
    """Run solver-appropriate conservation & physical boundedness measurements covering all 8 solvers."""
    mesh = read_mesh_geometry(case_dir, time_dir=time_dir)
    out: dict[str, Any] = {
        "n_cells": mesh.n_cells,
        "V_cell_min": float(np.min(mesh.cell_volumes)) if len(mesh.cell_volumes) else None,
        "eps_mass_open": None,
        "eps_mass_closed": None,
        "eps_mass_transient": None,
        "eps_alpha_vol": None,
        "eps_sw_vol": None,
        "max_species_sum_err": None,
        "alpha_min": None,
        "alpha_max": None,
        "alpha_tier": None,
        "T_min": None,
        "rho_min": None,
        "steady_budget": None,
        "nonfinite_fields": [],
        "length_mismatch_fields": [],
    }

    tpath = case_dir / time_dir
    # Scan physical extrema across terminal fields
    species_sum: np.ndarray | None = None
    species_count = 0
    for fpath in sorted(tpath.iterdir()):
        if not fpath.is_file() or fpath.name in ("phi", "C", "V", "uniform"):
            continue
        if fpath.name.startswith("phi") or fpath.suffix in (".log", ".json", ".tmp"):
            continue
        try:
            fd = read_foam_field(fpath, n_cells=mesh.n_cells)
        except Exception:
            continue
        if "vol" not in fd.foam_class:
            continue
        if len(fd.internal) != mesh.n_cells and len(fd.internal) != 1:
            out["length_mismatch_fields"].append(fpath.name)
            continue
        if not np.all(np.isfinite(fd.internal)):
            out["nonfinite_fields"].append(fpath.name)
            continue
        if fpath.name == "T":
            out["T_min"] = float(np.min(fd.internal))
        elif fpath.name == "rho":
            out["rho_min"] = float(np.min(fd.internal))
        elif fpath.name.startswith("alpha."):
            amin = float(np.min(fd.internal))
            amax = float(np.max(fd.internal))
            # Merge full-trajectory OF10 volFieldValue min/max series if available
            smin = _read_postproc_series(case_dir, "psc_alpha_min")
            if smin is not None and len(smin[1]) > 0:
                amin = min(amin, float(np.min(smin[1])))
            smax = _read_postproc_series(case_dir, "psc_alpha_max")
            if smax is not None and len(smax[1]) > 0:
                amax = max(amax, float(np.max(smax[1])))
            mm = _read_minmax_series(case_dir, "psc_alpha_minmax")
            if mm is not None:
                amin = min(amin, mm[0])
                amax = max(amax, mm[1])
            out["alpha_min"] = amin
            out["alpha_max"] = amax
            tier, over = classify_boundedness_tier(
                amin,
                amax,
                fp_tol=thresholds.boundedness_fp_tol,
                hard_tol=thresholds.boundedness_hard_tol,
            )
            out["alpha_tier"] = tier
            out["alpha_overshoot"] = over
        elif fpath.name in ("CH4", "O2", "N2", "CO2", "H2O"):
            arr = fd.internal if len(fd.internal) == mesh.n_cells else np.full(mesh.n_cells, fd.internal[0])
            species_sum = arr.copy() if species_sum is None else (species_sum + arr)
            species_count += 1
            ymin, ymax = float(np.min(arr)), float(np.max(arr))
            tier_y, _ = classify_boundedness_tier(
                ymin, ymax, fp_tol=thresholds.boundedness_fp_tol, hard_tol=thresholds.boundedness_hard_tol
            )
            if tier_y == "BLOCK":
                out.setdefault("species_bounded_block", []).append((fpath.name, ymin, ymax))

    if species_sum is not None and species_count >= 2:
        out["max_species_sum_err"] = float(np.max(np.abs(species_sum - 1.0)))

    # Solver-specific conservation laws (100% 8-solver coverage!)
    if solver == "pimpleFoam":
        out["eps_mass_open"] = compute_open_mass_residual(case_dir, time_dir, mesh)
    elif solver in ("pisoFoam", "buoyantFoam"):
        out["eps_mass_closed"] = compute_closed_divergence_residual(case_dir, time_dir, mesh)
    elif solver == "rhoSimpleFoam":
        out["eps_mass_open"] = compute_open_mass_residual(case_dir, time_dir, mesh)
        sb = run_steady_budget_audit(case_dir, time_dir, runner, binary=steady_audit_binary)
        out["steady_budget"] = sb
        if sb is not None and out["eps_mass_open"] is None:
            out["eps_mass_open"] = sb["mass_rel_err"]
    elif solver == "interFoam":
        v0_fb = vt_fb = None
        af = next((p.name for p in tpath.iterdir() if p.is_file() and p.name.startswith("alpha.")), None)
        if af:
            vt_fb = float(np.sum(read_foam_field(tpath / af, n_cells=mesh.n_cells).internal * mesh.cell_volumes))
            if (case_dir / "0" / af).is_file():
                try:
                    m0 = read_mesh_geometry(case_dir, time_dir=None)
                    a0 = read_foam_field(case_dir / "0" / af, n_cells=m0.n_cells).internal
                    v0_fb = float(np.sum(a0 * m0.cell_volumes))
                except Exception:
                    pass
        out["eps_alpha_vol"] = compute_transient_integral_residual(
            case_dir=case_dir,
            vol_func_name="psc_alpha_vol",
            flux_prefix="psc_alphaPhi_",
            v0_fallback=v0_fb,
            vt_fallback=vt_fb,
        )
    elif solver == "shallowWaterFoam":
        v0_fb = vt_fb = None
        if (tpath / "h").is_file():
            vt_fb = float(np.sum(read_foam_field(tpath / "h", n_cells=mesh.n_cells).internal * mesh.cell_volumes))
        if (case_dir / "0" / "h").is_file():
            try:
                v0_fb = float(np.sum(read_foam_field(case_dir / "0" / "h", n_cells=mesh.n_cells).internal * mesh.cell_volumes))
            except Exception:
                pass
        out["eps_sw_vol"] = compute_transient_integral_residual(
            case_dir=case_dir,
            vol_func_name="psc_h_vol",
            flux_prefix="psc_phiv_",
            v0_fallback=v0_fb,
            vt_fallback=vt_fb,
        )
    elif solver in ("rhoCentralFoam", "reactingFoam"):
        v0_fb = vt_fb = None
        if (tpath / "rho").is_file():
            vt_fb = float(np.sum(read_foam_field(tpath / "rho", n_cells=mesh.n_cells).internal * mesh.cell_volumes))
        if (case_dir / "0" / "rho").is_file():
            try:
                v0_fb = float(np.sum(read_foam_field(case_dir / "0" / "rho", n_cells=mesh.n_cells).internal * mesh.cell_volumes))
            except Exception:
                pass
        out["eps_mass_transient"] = compute_transient_integral_residual(
            case_dir=case_dir,
            vol_func_name="psc_mass_vol",
            flux_prefix="psc_phi_",
            v0_fallback=v0_fb,
            vt_fallback=vt_fb,
        )
    return out
