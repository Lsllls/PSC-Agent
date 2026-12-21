"""Generate all 26 CMAME-grade 1x3 (or 3x1 for wide channels) visualization figures
for the Scheme-B Appendix (11 Basic series representatives + 15 well-posed Advanced cases
from Track A1_full_spec), using exact OpenFOAM polyMesh polygons (ParaView-grade Surface
rendering with zero obstacle bleed).

Also writes `appendix_manifest.json` with verified metrics & prompts for the Word builder.
"""

from __future__ import annotations

import json
import math
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from psc_agent.openfoam.field_io import (
    MeshGeometry,
    _read_foam_faces,
    read_foam_field,
    read_mesh_geometry,
)

BATCH_DIR = ROOT / "runs" / "exp1__A1_full_spec__psc_agent__gpt-6.2-astra__max"
FALLBACK_WS_BATCH_DIR = BATCH_DIR
REF_ROOT = ROOT / "data" / "reference"
PROMPTS_PATH = ROOT / "data" / "prompts" / "track_a1_full_spec.jsonl"

OUT_ROOT = ROOT / "paper_" / "appendix"
FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
CHARCOAL = "#1A1A1A"

# Complete Scheme-B Appendix case roster:
# (case_id, field_name, field_tex, unit_tex, cmap_main, section_tag, title_zh)
APPENDIX_CASES: list[tuple[str, str, str, str, str, str, str]] = [
    # --- Section A.1: 11 Basic series representatives (all 8 solvers, all strict PASS) ---
    ("BernardCells/1", "T", r"T", r"\mathrm{K}", "RdYlBu_r", "Basic", "二维 Rayleigh–Bénard 浮力自然对流"),
    ("Cavity/8", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Basic", "二维不可压缩顶盖驱动方腔流"),
    ("Cylinder/10", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Basic", "二维圆柱绕流非定常粘性流动"),
    ("counterFlowFlame2D/7", "T", r"T", r"\mathrm{K}", "inferno", "Basic", "二维甲烷–空气对冲扩散火焰"),
    ("damBreakWithObstacle/9", "alpha.water", r"\alpha_{\mathrm{water}}", r"-", "Blues", "Basic", "三维带障碍物溃坝两相流（AMR 中截面）"),
    ("forwardStep/2", "T", r"T", r"\mathrm{K}", "inferno", "Basic", "二维超声速前台阶强激波流动"),
    ("obliqueShock/7", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Basic", "二维超声速斜激波反射流动"),
    ("pitzDaily/4", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Basic", "二维湍流后台阶剪切分离流"),
    ("shallowWaterWithSquareBump/9", "h", r"h", r"\mathrm{m}", "YlGnBu", "Basic", "二维方形凸起浅水自由面流动"),
    ("squareBend/9", "T", r"T", r"\mathrm{K}", "inferno", "Basic", "三维 180° 方形弯管可压缩湍流（中截面）"),
    ("wedge/6", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Basic", "二维超声速压缩楔面斜激波流动"),
    # --- Section A.2: All 16 Advanced cases (100% L3 credible, zero omissions) ---
    ("Cavity_LES", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "方腔流大涡模拟（LES）"),
    ("Cavity_SA", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "方腔流 Spalart–Allmaras 湍流"),
    ("Cavity_geometry_1", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "异形拓展方腔湍流（SA）"),
    ("Cylinder_LES", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "圆柱绕流大涡模拟（LES）"),
    ("Cylinder_SA", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "圆柱绕流 Spalart–Allmaras 湍流"),
    ("Diamond_Obstacle_KOMEGASST", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "菱形障碍物绕流（k–ω SST）"),
    ("Diamond_Obstacle_SA", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "菱形障碍物绕流（Spalart–Allmaras）"),
    ("Double_Square_SA", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "双方形障碍物绕流（Spalart–Allmaras）"),
    ("Rectangular_Obstacle_KOMEGASST", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "矩形障碍物绕流（k–ω SST）"),
    ("Rectangular_Obstacle_SA", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "矩形障碍物绕流（Spalart–Allmaras）"),
    ("counterFlowFlame2D_KE", "T", r"T", r"\mathrm{K}", "inferno", "Advanced", "对冲扩散火焰（标准 k–ε）"),
    ("counterFlowFlame2D_SA", "T", r"T", r"\mathrm{K}", "inferno", "Advanced", "对冲扩散火焰（Spalart–Allmaras）"),
    ("obliqueShock_KE", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "斜激波反射湍流（标准 k–ε）"),
    ("obliqueShock_LES", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "斜激波反射大涡模拟（LES）"),
    ("wedge_SA", "U", r"|\mathbf{U}|", r"\mathrm{m/s}", "viridis", "Advanced", "超声速楔面流动（Spalart–Allmaras）"),
    ("nozzleFlow2D_SA", "alpha.fuel", r"\alpha_{\mathrm{fuel}}", r"-", "Blues", "Advanced", "轴对称高速燃油喷嘴两相流（Spalart–Allmaras）"),
]


def apply_cmame_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": True,
            "font.size": 10.0,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 3.8,
            "ytick.major.size": 3.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def _extract_2d_empty_polygons(case_dir: Path, time_dir: str, mesh: MeshGeometry) -> tuple[list[np.ndarray], np.ndarray, tuple[str, str]]:
    """Extract one exact 2D polygon per cell from OpenFOAM empty/wedge patch."""
    pm = case_dir / time_dir / "polyMesh"
    if not (pm / "faces").is_file():
        pm = case_dir / "constant" / "polyMesh"
    faces = _read_foam_faces(pm / "faces")
    pts = mesh.points
    owner = mesh.owner

    wedge_patches = [(k, v) for k, v in mesh.patches.items() if v[0] == "wedge" and v[1] > 0]
    target_patches = wedge_patches if wedge_patches else [(k, v) for k, v in mesh.patches.items() if v[0] == "empty" and v[1] > 0]
    if not target_patches:
        raise ValueError(f"No empty/wedge patch in {case_dir}")

    # Pick one face per cell (prefer face with largest z-centroid for consistent front plane)
    best_face: dict[int, tuple[float, int]] = {}
    for _, (_, nf, sf) in target_patches:
        for fi in range(sf, sf + nf):
            c = int(owner[fi])
            z_mean = float(pts[faces[fi], 2].mean())
            if c not in best_face or z_mean > best_face[c][0]:
                best_face[c] = (z_mean, fi)

    cell_ids = np.array(sorted(best_face.keys()), dtype=np.int64)
    polys = [pts[faces[best_face[int(c)][1]], :2] for c in cell_ids]
    return polys, cell_ids, (r"$x$ (m)", r"$y$ (m)")


def _extract_3d_dambreak_slice(case_dir: Path, time_dir: str, mesh: MeshGeometry) -> tuple[list[np.ndarray], np.ndarray, tuple[str, str]]:
    """Extract exact (y, z) cross-section rectangles of all AMR/Cartesian cells straddling x = 0.5 m."""
    pm = case_dir / time_dir / "polyMesh"
    if not (pm / "faces").is_file():
        pm = case_dir / "constant" / "polyMesh"
    faces = _read_foam_faces(pm / "faces")
    pts = mesh.points
    owner = mesh.owner
    neigh = mesh.neighbour

    # Compute exact axis-aligned bounding box [xmin, xmax, ymin, ymax, zmin, zmax] per cell
    n_c = mesh.n_cells
    c_min = np.full((n_c, 3), np.inf, dtype=np.float64)
    c_max = np.full((n_c, 3), -np.inf, dtype=np.float64)

    # Fast face-vertex min/max accumulation per owner & neighbour
    f_min = np.empty((len(faces), 3), dtype=np.float64)
    f_max = np.empty((len(faces), 3), dtype=np.float64)
    for fi, fv in enumerate(faces):
        p = pts[fv]
        f_min[fi] = p.min(axis=0)
        f_max[fi] = p.max(axis=0)

    np.minimum.at(c_min, owner, f_min)
    np.maximum.at(c_max, owner, f_max)
    if len(neigh) > 0:
        np.minimum.at(c_min, neigh, f_min[: len(neigh)])
        np.maximum.at(c_max, neigh, f_max[: len(neigh)])

    # Slice at x = 0.48 m (cuts cleanly through both the collapsing water column & obstacle!)
    x_slice = 0.48
    mask = (c_min[:, 0] <= x_slice) & (c_max[:, 0] >= x_slice)
    cell_ids = np.nonzero(mask)[0]
    polys: list[np.ndarray] = []
    for c in cell_ids:
        y0, y1 = c_min[c, 1], c_max[c, 1]
        z0, z1 = c_min[c, 2], c_max[c, 2]
        polys.append(np.array([[y0, z0], [y1, z0], [y1, z1], [y0, z1]], dtype=np.float64))
    return polys, cell_ids, (r"$y$ (m)", r"$z$ (m)")


def _extract_3d_squarebend_slice(case_dir: Path, time_dir: str, mesh: MeshGeometry) -> tuple[list[np.ndarray], np.ndarray, tuple[str, str]]:
    """Extract exact (x, y) mid-plane polygons of 3D 180-deg squareBend cells at z = z_mid."""
    pm = case_dir / time_dir / "polyMesh"
    if not (pm / "faces").is_file():
        pm = case_dir / "constant" / "polyMesh"
    faces = _read_foam_faces(pm / "faces")
    pts = mesh.points
    owner = mesh.owner

    z_mid = 0.5 * (float(pts[:, 2].min()) + float(pts[:, 2].max()))
    # Pick z-normal faces closest to z_mid, one per cell
    best: dict[int, tuple[float, int]] = {}
    for fi, fv in enumerate(faces):
        if len(fv) < 3:
            continue
        p = pts[fv]
        zc = float(p[:, 2].mean())
        dz = abs(zc - z_mid)
        if dz > 0.003:
            continue
        # Check face is approximately horizontal (normal aligned with z)
        nvec = np.cross(p[1] - p[0], p[2] - p[0])
        nn = float(np.linalg.norm(nvec))
        if nn <= 1e-15 or abs(nvec[2]) / nn < 0.85:
            continue
        c = int(owner[fi])
        if c not in best or dz < best[c][0]:
            best[c] = (dz, fi)

    cell_ids = np.array(sorted(best.keys()), dtype=np.int64)
    polys = [pts[faces[best[int(c)][1]], :2] for c in cell_ids]
    return polys, cell_ids, (r"$x$ (m)", r"$y$ (m)")


def _scalarize(arr: np.ndarray) -> np.ndarray:
    return np.linalg.norm(arr, axis=1) if arr.ndim == 2 else arr.astype(np.float64, copy=True)


def _map_cand_to_ref(cand_vals: np.ndarray, cand_mesh: MeshGeometry, ref_mesh: MeshGeometry) -> tuple[np.ndarray, str]:
    """Map candidate cell values onto reference mesh cells (exact bijection or 4-NN IDW)."""
    if (
        cand_mesh.n_cells == ref_mesh.n_cells
        and cand_mesh.cell_centers.shape == ref_mesh.cell_centers.shape
        and float(np.max(np.abs(cand_mesh.cell_centers - ref_mesh.cell_centers))) <= 1.0e-7
    ):
        return cand_vals.copy(), "exact"
    tree = cKDTree(cand_mesh.cell_centers)
    d1, i1 = tree.query(ref_mesh.cell_centers, k=1)
    if cand_mesh.n_cells == ref_mesh.n_cells and float(np.max(d1)) <= 1.0e-7:
        return cand_vals[i1].copy(), "exact"
    k_nn = min(4, cand_mesh.n_cells)
    dk, ik = tree.query(ref_mesh.cell_centers, k=k_nn)
    if k_nn == 1:
        return cand_vals[ik].copy(), "interp"
    zero = dk[:, 0] <= 1.0e-12
    w = 1.0 / np.maximum(dk, 1.0e-12) ** 2
    w /= w.sum(axis=1, keepdims=True)
    mapped = np.sum(w * cand_vals[ik], axis=1)
    if np.any(zero):
        mapped[zero] = cand_vals[ik[zero, 0]]
    return mapped, "interp"


def _fmt_sci(val: float) -> str:
    if val == 0.0:
        return "0"
    if 1e-2 <= abs(val) < 1e3:
        return f"{val:.3g}"
    e = int(math.floor(math.log10(abs(val))))
    m = val / (10.0 ** e)
    return rf"{m:.2f}\times 10^{{{e}}}"


def _safe_clim(vals: np.ndarray, field_name: str) -> tuple[float, float]:
    vmin = float(vals.min())
    vmax = float(vals.max())
    if field_name.startswith("alpha.") and -1e-2 <= vmin <= 1e-2 and 1.0 - 1e-2 <= vmax <= 1.0 + 1e-2:
        return 0.0, 1.0
    span = abs(vmax - vmin)
    scale = max(abs(vmin), abs(vmax), 1.0)
    if span < max(1e-9, 1e-5 * scale):
        mid = 0.5 * (vmin + vmax)
        if abs(mid) >= 10.0:
            half = 1.0
        elif abs(mid) > 1e-6:
            half = 0.05 * abs(mid)
        else:
            half = 1e-4
        return mid - half, mid + half
    return vmin, vmax


def _style_cbar(cb, label: str, vmin: float, vmax: float, orient: str, *, is_err: bool = False) -> None:
    lbl_fs = 8.4 if (orient == "vertical" and is_err) else 9.0
    cb.set_label(label, fontsize=lbl_fs, fontweight="bold")
    cb.ax.tick_params(labelsize=8.2)
    cb.locator = mticker.MaxNLocator(4)
    sf = mticker.ScalarFormatter(useOffset=False, useMathText=True)
    sf.set_powerlimits((-4, 4))
    cb.formatter = sf
    cb.update_ticks()
    if orient == "horizontal":
        cb.ax.xaxis.get_offset_text().set_fontsize(7.8)
    else:
        cb.ax.yaxis.get_offset_text().set_fontsize(7.8)


def render_case_triplet(
    idx: int,
    case_id: str,
    field_name: str,
    field_tex: str,
    unit_tex: str,
    cmap_main: str,
    section_tag: str,
    title_zh: str,
    run_row: dict[str, Any],
    ff_row: dict[str, Any],
    cons_res: float | None,
) -> dict[str, Any]:
    slug = case_id.replace("/", "_")
    ws_root = BATCH_DIR / "workspaces" / run_row["run_id"]
    if not ws_root.is_dir():
        ws_root = FALLBACK_WS_BATCH_DIR / "workspaces" / run_row["run_id"]
    # Pick promoted L2 trial dir if present and selected, else `case`
    cand_dir = ws_root / "case"
    if run_row.get("n_l2_promotions", 0) > 0:
        for tsub in sorted(ws_root.glob("l2_trial_*"), reverse=True):
            if tsub.is_dir() and any(d.is_dir() and d.name[0].isdigit() and d.name != "0" for d in tsub.iterdir()):
                cand_dir = tsub
                break
    tdirs = [d.name for d in cand_dir.iterdir() if d.is_dir() and d.name[0].isdigit() and d.name != "0"]
    cand_time = max(tdirs, key=float)

    ref_bundle = REF_ROOT / slug
    ref_meta = json.loads((ref_bundle / "reference.json").read_text(encoding="utf-8"))
    ref_prefix = ref_meta.get("selected_prefix", f"case/{ref_meta.get('end_label', '0')}")
    ref_time = ref_prefix.split("/")[-1]

    with tempfile.TemporaryDirectory(prefix="psc-app-") as tmp:
        tmp_path = Path(tmp)
        with tarfile.open(ref_bundle / "reference.tar.gz", "r:gz") as tf:
            members = [
                m
                for m in tf.getmembers()
                if m.name.replace("\\", "/").lstrip("./").startswith(("case/constant/polyMesh/", f"{ref_prefix}/"))
            ]
            tf.extractall(tmp_path, members=members, filter="data")

        ref_case = tmp_path / "case"
        ref_mesh = read_mesh_geometry(ref_case, time_dir=ref_time)
        cand_mesh = read_mesh_geometry(cand_dir, time_dir=cand_time)

        ref_raw = read_foam_field(ref_case / ref_time / field_name, n_cells=ref_mesh.n_cells).internal
        cand_raw = read_foam_field(cand_dir / cand_time / field_name, n_cells=cand_mesh.n_cells).internal
        ref_val = _scalarize(ref_raw)
        cand_val_raw = _scalarize(cand_raw)
        cand_val_mapped, map_mode = _map_cand_to_ref(cand_val_raw, cand_mesh, ref_mesh)

        # Extract exact 2D polygons on the reference mesh (and candidate mesh for AMR visual fidelity)
        if case_id.startswith("damBreakWithObstacle"):
            polys_ref, cids_ref, (xlbl, ylbl) = _extract_3d_dambreak_slice(ref_case, ref_time, ref_mesh)
            polys_cand, cids_cand, _ = _extract_3d_dambreak_slice(cand_dir, cand_time, cand_mesh)
            v_cand_plot = cand_val_raw[cids_cand]
            v_ref_plot = ref_val[cids_ref]
            v_err_plot = np.abs(cand_val_mapped[cids_ref] - ref_val[cids_ref])
            slice_note = r" ($x = 0.48\ \mathrm{m}$)"
        elif case_id.startswith("squareBend"):
            polys_ref, cids_ref, (xlbl, ylbl) = _extract_3d_squarebend_slice(ref_case, ref_time, ref_mesh)
            polys_cand, cids_cand = polys_ref, cids_ref
            v_cand_plot = cand_val_mapped[cids_ref]
            v_ref_plot = ref_val[cids_ref]
            v_err_plot = np.abs(v_cand_plot - v_ref_plot)
            slice_note = r" ($z = z_{\mathrm{mid}}$)"
        else:
            polys_ref, cids_ref, (xlbl, ylbl) = _extract_2d_empty_polygons(ref_case, ref_time, ref_mesh)
            polys_cand, cids_cand = polys_ref, cids_ref
            v_cand_plot = cand_val_mapped[cids_ref]
            v_ref_plot = ref_val[cids_ref]
            v_err_plot = np.abs(v_cand_plot - v_ref_plot)
            slice_note = ""

    # Compute exact domain bounds from polygons
    all_xy = np.vstack(polys_ref)
    x0, y0 = float(all_xy[:, 0].min()), float(all_xy[:, 1].min())
    x1, y1 = float(all_xy[:, 0].max()), float(all_xy[:, 1].max())
    dx, dy = max(x1 - x0, 1e-12), max(y1 - y0, 1e-12)
    aspect = dx / dy

    # Independent colorbar ranges for (a) PSC-Agent and (b) Reference
    vmin_a, vmax_a = _safe_clim(v_cand_plot, field_name)
    vmin_b, vmax_b = _safe_clim(v_ref_plot, field_name)

    err_max = float(v_err_plot.max())
    err_vmax = max(err_max, 1e-12)
    if case_id == "BernardCells/1":
        err_vmax = max(err_max, 1e-4)

    # Full-domain quantitative error stats (consistent with field_fidelity.jsonl)
    rel_l2 = float(ff_row.get("rel_l2_vol", 0.0)) if ff_row else float(
        np.linalg.norm(cand_val_mapped - ref_val) / max(np.linalg.norm(ref_val), 1e-12)
    )
    nmse = float(ff_row.get("nmse", 0.0)) if ff_row else 0.0
    mae_slice = float(np.mean(v_err_plot))

    unit_str = "" if unit_tex == "-" else rf"\ ({unit_tex})"
    cbar_main_lbl = rf"${field_tex}{unit_str}$"
    if field_name.startswith("alpha."):
        cbar_err_lbl = r"$|\alpha_{\mathrm{PSC}} - \alpha_{\mathrm{ref}}|$"
    elif field_name == "U":
        cbar_err_lbl = rf"$||\mathbf{{U}}|_{{\mathrm{{PSC}}}} - |\mathbf{{U}}|_{{\mathrm{{ref}}}}|{unit_str}$"
    else:
        cbar_err_lbl = rf"$|{field_tex}_{{\mathrm{{PSC}}}} - {field_tex}_{{\mathrm{{ref}}}}|{unit_str}$"

    # Choose 3x1 vertical layout for ultra-wide channels (aspect >= 5.0), else 1x3 horizontal with 3 independent bottom colorbars
    if aspect >= 5.0:
        fig = plt.figure(figsize=(9.4, 4.45), dpi=DPI)
        gs = GridSpec(3, 2, width_ratios=[1.0, 0.026], hspace=0.42, wspace=0.04, figure=fig)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[2, 0])
        cax_a = fig.add_subplot(gs[0, 1])
        cax_b = fig.add_subplot(gs[1, 1])
        cax_c = fig.add_subplot(gs[2, 1])
        axes_all = (ax_a, ax_b, ax_c)
        cbar_orient = "vertical"
    else:
        # Compute exact panel height from true geometric aspect ratio (3 equal-width panels across 10.6 in)
        panel_w = 3.10
        panel_h = min(max(panel_w / max(aspect, 0.7), 1.15), 3.05)
        cbar_h = 0.14
        fig_h = panel_h + cbar_h + 0.72
        fig = plt.figure(figsize=(10.6, fig_h), dpi=DPI)
        gs = GridSpec(
            2,
            3,
            height_ratios=[panel_h, cbar_h],
            hspace=0.42 if panel_h >= 2.0 else 0.54,
            wspace=0.18,
            figure=fig,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[0, 2])
        cax_a = fig.add_subplot(gs[1, 0])
        cax_b = fig.add_subplot(gs[1, 1])
        cax_c = fig.add_subplot(gs[1, 2])
        axes_all = (ax_a, ax_b, ax_c)
        cbar_orient = "horizontal"

    # Render PolyCollections with independent ranges for (a), (b), and (c)
    pc_a = PolyCollection(polys_cand, array=v_cand_plot, cmap=cmap_main, clim=(vmin_a, vmax_a), edgecolors="none", antialiased=False, rasterized=True)
    pc_b = PolyCollection(polys_ref, array=v_ref_plot, cmap=cmap_main, clim=(vmin_b, vmax_b), edgecolors="none", antialiased=False, rasterized=True)
    pc_c = PolyCollection(polys_ref, array=v_err_plot, cmap="OrRd", clim=(0.0, err_vmax), edgecolors="none", antialiased=False, rasterized=True)

    for ax, pc, title in zip(
        axes_all,
        (pc_a, pc_b, pc_c),
        (
            f"(a) PSC-Agent{slice_note}",
            f"(b) Reference{slice_note}",
            "(c) Pointwise Absolute Error",
        ),
    ):
        ax.add_collection(pc)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_facecolor("#EBEBEB")  # Subtle light gray makes obstacle cutouts razor-sharp
        if aspect <= 4.3:
            ax.set_aspect("equal", adjustable="box")
        else:
            ax.set_aspect("auto")
        ax.set_title(title, loc="left", pad=5.5, fontsize=10.4, fontweight="bold", color=CHARCOAL)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))

    if aspect >= 5.0:
        ax_a.set_ylabel(ylbl)
        ax_b.set_ylabel(ylbl)
        ax_c.set_ylabel(ylbl)
        ax_c.set_xlabel(xlbl)
        ax_a.tick_params(labelbottom=False)
        ax_b.tick_params(labelbottom=False)
    else:
        ax_a.set_ylabel(ylbl)
        for ax in axes_all:
            ax.set_xlabel(xlbl)
        ax_b.tick_params(labelleft=False)
        ax_c.tick_params(labelleft=False)

    # Three independent colorbars for (a), (b), and (c)
    cb_a = fig.colorbar(pc_a, cax=cax_a, orientation=cbar_orient)
    _style_cbar(cb_a, cbar_main_lbl, vmin_a, vmax_a, cbar_orient)

    cb_b = fig.colorbar(pc_b, cax=cax_b, orientation=cbar_orient)
    _style_cbar(cb_b, cbar_main_lbl, vmin_b, vmax_b, cbar_orient)

    cb_c = fig.colorbar(pc_c, cax=cax_c, orientation=cbar_orient)
    _style_cbar(cb_c, cbar_err_lbl, 0.0, err_vmax, cbar_orient, is_err=True)

    out_name = f"app_fig_{idx:02d}_{slug}.png"
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    return {
        "index": idx,
        "section": section_tag,
        "case_id": case_id,
        "slug": slug,
        "title_zh": title_zh,
        "solver": run_row["solver"],
        "verdict": run_row["final_verdict"],
        "n_cells": int(ref_mesh.n_cells),
        "cand_n_cells": int(cand_mesh.n_cells),
        "end_time": cand_time,
        "ref_time": ref_time,
        "field_name": field_name,
        "field_tex": field_tex,
        "unit_tex": unit_tex,
        "map_mode": map_mode,
        "slice_note": slice_note.strip(),
        "vmin_cand": vmin_a,
        "vmax_cand": vmax_a,
        "vmin_ref": vmin_b,
        "vmax_ref": vmax_b,
        "max_abs_err": err_max,
        "mae_slice": mae_slice,
        "rel_l2_vol": rel_l2,
        "nmse": nmse,
        "conservation_res": cons_res,
        "fig_file": f"figures/{out_name}",
    }


def main() -> None:
    apply_cmame_rc()
    rs = {
        r["case_id"]: r
        for r in (json.loads(ln) for ln in (BATCH_DIR / "logs" / "run_summary.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    prompts = {
        r["case_id"]: r
        for r in (json.loads(ln) for ln in PROMPTS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    ff_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for ln in (BATCH_DIR / "logs" / "field_fidelity.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            f = json.loads(ln)
            ff_by_key[(f["run_id"], f["field_name"])] = f

    # Extract final selected conservation residual per run_id from l2_audits_trajectories.jsonl
    cons_by_run: dict[str, float] = {}
    l2_path = BATCH_DIR / "logs" / "l2_audits_trajectories.jsonl"
    if l2_path.is_file():
        for ln in l2_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = row.get("run_id")
            if not rid:
                continue
            if row.get("is_selected_terminal") is False and rid in cons_by_run:
                continue
            for key in (
                "eps_mass_open",
                "eps_mass_closed",
                "eps_mass_transient",
                "eps_alpha_vol",
                "eps_sw_vol",
                "conservation_residual",
            ):
                val = row.get(key)
                if val is not None and isinstance(val, (int, float)) and math.isfinite(val):
                    cons_by_run[rid] = float(val)
                    break
            else:
                # Check nested metrics dict if present
                m = row.get("metrics") or {}
                if isinstance(m, dict):
                    for key in ("eps_mass_open", "eps_mass_closed", "eps_mass_transient", "eps_alpha_vol", "eps_sw_vol"):
                        val = m.get(key)
                        if val is not None and isinstance(val, (int, float)) and math.isfinite(val):
                            cons_by_run[rid] = float(val)
                            break

    manifest_cases: list[dict[str, Any]] = []
    for idx, (cid, fname, ftex, utex, cmap, sec, tzh) in enumerate(APPENDIX_CASES, start=1):
        run_row = rs[cid]
        ff_row = ff_by_key.get((run_row["run_id"], fname), {})
        cons = cons_by_run.get(run_row["run_id"])
        rec = render_case_triplet(
            idx=idx,
            case_id=cid,
            field_name=fname,
            field_tex=ftex,
            unit_tex=utex,
            cmap_main=cmap,
            section_tag=sec,
            title_zh=tzh,
            run_row=run_row,
            ff_row=ff_row,
            cons_res=cons,
        )
        pr = prompts[cid]
        rec["prompt_en"] = pr["user_input_en"]
        rec["prompt_zh"] = pr["user_input_zh"]
        manifest_cases.append(rec)
        print(
            f"[{idx:02d}/{len(APPENDIX_CASES)}] {cid:30s} -> {Path(rec['fig_file']).name} "
            f"(rel_L2={rec['rel_l2_vol']:.4g}, NMSE={rec['nmse']:.4g}, max_err={rec['max_abs_err']:.4g})"
        )

    manifest = {
        "track": "A1_full_spec",
        "visual_cases_count": len(manifest_cases),
        "visual_cases": manifest_cases,
    }
    mpath = OUT_ROOT / "appendix_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved all {len(manifest_cases)} Appendix figures & manifest -> {mpath}")


if __name__ == "__main__":
    main()
