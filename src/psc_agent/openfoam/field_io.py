"""OpenFOAM 10 ASCII/compact-binary field and polyMesh reader + exact & interpolated fidelity metrics.

Handles:
  - `volScalarField`, `volVectorField`, `surfaceScalarField` internal & boundary fields.
  - Extracting independent reference bundles from `data/reference/<slug>/reference.tar.gz`.
  - Exact bijection comparison (vertex tol 1e-9 m) AND KDTree inverse-distance / nearest-cell
    mapping for non-matching meshes (e.g. Track A2-Mesh or AMR `interFoam`) — zero silent drops!
"""

from __future__ import annotations

import math
import re
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from psc_agent.openfoam.ast_parser import strip_comments


@dataclass(frozen=True)
class FieldData:
    name: str
    foam_class: str  # volScalarField | volVectorField | surfaceScalarField
    dimensions: tuple[int, int, int, int, int, int, int] | None
    internal: np.ndarray  # shape (N,) or (N, 3)
    boundary: dict[str, np.ndarray | float | None]


@dataclass(frozen=True)
class MeshGeometry:
    n_cells: int
    n_internal_faces: int
    cell_centers: np.ndarray   # (n_cells, 3)
    cell_volumes: np.ndarray   # (n_cells,)
    owner: np.ndarray          # (n_faces,)
    neighbour: np.ndarray      # (n_internal_faces,)
    patches: dict[str, tuple[str, int, int]]  # name -> (type, nFaces, startFace)
    points: np.ndarray         # (n_points, 3)


@dataclass(frozen=True)
class FieldFidelityMetric:
    field_name: str
    field_category: str
    mesh_match_mode: str       # "exact_bijection" | "nearest_cell_interp" | "idw_interp"
    n_ref_cells: int
    n_cand_cells: int
    rel_l2_vol: float
    nmse: float
    nmse_var: float
    linf_abs: float
    mae_vol: float
    rmse_vol: float
    cellwise_zero: bool
    nmse_met: bool
    rel_l2_gauge: float | None = None
    nmse_gauge: float | None = None
    nmse_gauge_met: bool | None = None


def categorize_field(name: str) -> str:
    if name in ("p", "p_rgh"):
        return "Pressure"
    if name == "U":
        return "Velocity"
    if name == "T":
        return "Temperature"
    if name == "rho":
        return "Density"
    if name in ("k", "epsilon", "omega", "nut", "nuTilda", "alphat", "R"):
        return "Turbulence"
    if name in ("CH4", "O2", "N2", "CO2", "H2O", "Ydefault"):
        return "Species"
    if name.startswith("alpha."):
        return "PhaseFraction"
    if name in ("h", "hU", "h0", "hTotal"):
        return "ShallowWater"
    return "Other"


def _read_binary_foam_list(raw: bytes, start: int, count: int, n_comp: int, endian: str) -> tuple[np.ndarray, int]:
    """Decode an OpenFOAM binary List<scalar|vector> payload starting right after '('."""
    if count == 0:
        end_idx = start + 1 if raw[start : start + 1] == b")" else start
        shape = (0, 3) if n_comp == 3 else (0,)
        return np.empty(shape, dtype=np.float64), end_idx
    for sw in (8, 4):
        nbytes = count * n_comp * sw
        end = start + nbytes
        if end < len(raw) and raw[end : end + 1] == b")":
            arr = np.frombuffer(raw, dtype=f"{endian}f{sw}", count=count * n_comp, offset=start).astype(
                np.float64, copy=True
            )
            if n_comp == 3:
                arr = arr.reshape(count, 3)
            return arr, end + 1
    raise ValueError(f"Unable to locate closing ')' for binary OpenFOAM list (count={count}, n_comp={n_comp})")


def _read_binary_foam_field(path: Path, raw: bytes, n_cells: int | None = None) -> FieldData:
    """Read an OpenFOAM binary `volScalarField`, `volVectorField`, or `surfaceScalarField`."""
    hdr = raw[:1200].decode("latin-1")
    endian = ">" if re.search(r'\barch\s+"[^"]*MSB', hdr) else "<"
    cls_m = re.search(r"\bclass\s+([A-Za-z0-9_]+)\s*;", hdr)
    foam_class = cls_m.group(1) if cls_m else "volScalarField"
    is_vec = "Vector" in foam_class

    if_pos = raw.find(b"internalField")
    pre_hdr = raw[: if_pos if if_pos >= 0 else min(len(raw), 4096)].decode("latin-1")
    dim_m = re.search(r"\bdimensions\s*\[\s*([^\]]+)\s*\]\s*;", pre_hdr)
    dims = None
    if dim_m:
        parts = dim_m.group(1).split()
        if len(parts) == 7:
            dims = tuple(int(float(x)) for x in parts)

    search_from = max(0, if_pos)
    m_non = re.search(
        rb"\binternalField\s+nonuniform\s+List<\s*(scalar|vector)\s*>\s*(\d+)\s*\(",
        raw[search_from : search_from + 256],
    )
    m_uni_vec = re.search(
        rb"\binternalField\s+uniform\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)\s*;",
        raw[search_from : search_from + 256],
    )
    m_uni_sca = re.search(
        rb"\binternalField\s+uniform\s+([-+0-9.eE]+)\s*;",
        raw[search_from : search_from + 256],
    )

    if m_non:
        n_comp = 1 if m_non.group(1) == b"scalar" else 3
        count = int(m_non.group(2))
        arr, after_internal = _read_binary_foam_list(raw, search_from + m_non.end(), count, n_comp, endian)
    elif m_uni_vec:
        v = np.array([float(m_uni_vec.group(i)) for i in (1, 2, 3)], dtype=np.float64)
        cnt = n_cells if n_cells is not None else 1
        arr = np.broadcast_to(v, (cnt, 3)).copy()
        after_internal = search_from + m_uni_vec.end()
    elif m_uni_sca:
        s = float(m_uni_sca.group(1))
        cnt = n_cells if n_cells is not None else 1
        arr = np.full(cnt, s, dtype=np.float64)
        after_internal = search_from + m_uni_sca.end()
    else:
        raise ValueError(f"Unable to parse binary internalField in {path}")

    if is_vec and arr.ndim == 1:
        arr = arr.reshape(-1, 3)

    # Walk boundaryField safely while skipping raw binary List<...> payloads (which may contain 0x7d '}')
    boundary: dict[str, np.ndarray | float | None] = {}
    bf_m = re.search(rb"\bboundaryField\s*\{", raw[after_internal:])
    if bf_m:
        pos = after_internal + bf_m.end()
        n_raw = len(raw)
        list_re = re.compile(rb"nonuniform\s+List<\s*(scalar|vector)\s*>\s*(\d+)\s*\(")
        name_re = re.compile(rb'([A-Za-z0-9_.\-"]+)\s*\{')
        while pos < n_raw:
            while pos < n_raw and raw[pos : pos + 1] in b" \t\r\n;":
                pos += 1
            if pos >= n_raw or raw[pos : pos + 1] == b"}":
                break
            pm = name_re.match(raw, pos)
            if not pm:
                break
            pname = pm.group(1).decode("latin-1").strip('"')
            pos = pm.end()
            depth = 1
            pval: np.ndarray | float | None = None
            text_chunks: list[bytes] = []
            while pos < n_raw and depth > 0:
                if raw[pos : pos + 10] == b"nonuniform":
                    lm = list_re.match(raw, pos)
                    if lm:
                        nc = 1 if lm.group(1) == b"scalar" else 3
                        cnt = int(lm.group(2))
                        prev_tail = b"".join(text_chunks[-2:])[-32:]
                        is_value_entry = bool(re.search(rb"\bvalue\s+$", prev_tail))
                        barr, pos = _read_binary_foam_list(raw, lm.end(), cnt, nc, endian)
                        if is_value_entry and depth == 1:
                            pval = barr
                        text_chunks.append(b" ")
                        continue
                ch = raw[pos : pos + 1]
                if ch == b"{":
                    depth += 1
                    pos += 1
                elif ch == b"}":
                    depth -= 1
                    pos += 1
                else:
                    nxt = pos + 1
                    while nxt < n_raw and raw[nxt : nxt + 1] not in b"{}n":
                        nxt += 1
                    text_chunks.append(raw[pos:nxt])
                    pos = nxt
            if pval is None:
                pblock_txt = b"".join(text_chunks).decode("latin-1", errors="replace")
                pval = _parse_patch_value(pblock_txt)
            boundary[pname] = pval

    return FieldData(
        name=path.name,
        foam_class=foam_class,
        dimensions=dims,  # type: ignore[arg-type]
        internal=arr,
        boundary=boundary,
    )


def read_foam_field(path: Path, n_cells: int | None = None) -> FieldData:
    """Read an ASCII or binary OpenFOAM `volScalarField`, `volVectorField`, or `surfaceScalarField`."""
    raw_bytes = path.read_bytes()
    if re.search(rb"\bformat\s+binary\s*;", raw_bytes[:1000]):
        return _read_binary_foam_field(path, raw_bytes, n_cells=n_cells)
    raw = raw_bytes.decode("utf-8", errors="replace")

    cls_m = re.search(r"\bclass\s+([A-Za-z0-9_]+)\s*;", raw[:1200])
    foam_class = cls_m.group(1) if cls_m else "volScalarField"
    is_vec = "Vector" in foam_class

    dim_m = re.search(r"\bdimensions\s*\[\s*([^\]]+)\s*\]\s*;", raw)
    dims = None
    if dim_m:
        parts = dim_m.group(1).split()
        if len(parts) == 7:
            dims = tuple(int(float(x)) for x in parts)

    clean = strip_comments(raw)

    # Parse internalField
    m_uni_vec = re.search(
        r"\binternalField\s+uniform\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)\s*;",
        clean,
    )
    m_uni_sca = re.search(r"\binternalField\s+uniform\s+([-+0-9.eE]+)\s*;", clean)
    m_non = re.search(
        r"\binternalField\s+nonuniform\s+List<\s*(scalar|vector)\s*>\s*(\d+)\s*\(",
        clean,
    )

    if m_non:
        kind = m_non.group(1)
        count = int(m_non.group(2))
        start = m_non.end()
        end = _find_matching_paren(clean, start - 1)
        body = clean[start:end]
        if kind == "scalar":
            arr = np.fromstring(body, sep=" ", dtype=np.float64)
            if len(arr) != count:
                arr = np.array([float(x) for x in body.split()], dtype=np.float64)
        else:
            nums = body.replace("(", " ").replace(")", " ")
            arr = np.fromstring(nums, sep=" ", dtype=np.float64).reshape(-1, 3)
        if len(arr) != count:
            raise ValueError(f"Field {path} expected {count} entries, parsed {len(arr)}")
    elif m_uni_vec:
        v = np.array([float(m_uni_vec.group(i)) for i in (1, 2, 3)], dtype=np.float64)
        cnt = n_cells if n_cells is not None else 1
        arr = np.broadcast_to(v, (cnt, 3)).copy()
    elif m_uni_sca:
        s = float(m_uni_sca.group(1))
        cnt = n_cells if n_cells is not None else 1
        arr = np.full(cnt, s, dtype=np.float64)
    else:
        raise ValueError(f"Unable to parse internalField in {path}")

    if is_vec and arr.ndim == 1:
        arr = arr.reshape(-1, 3)

    # Parse boundaryField values (uniform or nonuniform scalar/vector)
    boundary: dict[str, np.ndarray | float | None] = {}
    bf_m = re.search(r"\bboundaryField\s*\{", clean)
    if bf_m:
        bf_end = _find_matching_brace(clean, bf_m.end() - 1)
        bf_body = clean[bf_m.end() : bf_end]
        pos = 0
        while pos < len(bf_body):
            pm = re.search(r"([A-Za-z0-9_.\-\"]+)\s*\{", bf_body[pos:])
            if not pm:
                break
            pname = pm.group(1).strip('"')
            b_start = pos + pm.end() - 1
            b_end = _find_matching_brace(bf_body, b_start)
            pblock = bf_body[b_start + 1 : b_end]
            boundary[pname] = _parse_patch_value(pblock)
            pos = b_end + 1

    return FieldData(
        name=path.name,
        foam_class=foam_class,
        dimensions=dims,  # type: ignore[arg-type]
        internal=arr,
        boundary=boundary,
    )


def _parse_patch_value(pblock: str) -> np.ndarray | float | None:
    m_non = re.search(r"\bvalue\s+nonuniform\s+List<\s*(scalar|vector)\s*>\s*(\d+)\s*\(", pblock)
    if m_non:
        kind = m_non.group(1)
        start = m_non.end()
        end = _find_matching_paren(pblock, start - 1)
        body = pblock[start:end]
        if kind == "scalar":
            return np.fromstring(body, sep=" ", dtype=np.float64)
        return np.fromstring(body.replace("(", " ").replace(")", " "), sep=" ", dtype=np.float64).reshape(-1, 3)
    m_uv = re.search(r"\bvalue\s+uniform\s*\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)", pblock)
    if m_uv:
        return np.array([float(m_uv.group(i)) for i in (1, 2, 3)], dtype=np.float64)
    m_us = re.search(r"\bvalue\s+uniform\s+([-+0-9.eE]+)", pblock)
    if m_us:
        return float(m_us.group(1))
    return None


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("Unmatched '(' in OpenFOAM field")


def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("Unmatched '{' in OpenFOAM field")


def _read_foam_label_list(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if re.search(rb"\bformat\s+binary\s*;", raw[:1000]):
        pos = raw.index(b"}") + 1
        m = re.search(rb"\n(\d+)\s*\(", raw[pos:])
        if not m:
            raise ValueError(f"Invalid binary labelList: {path}")
        n = int(m.group(1))
        start = pos + m.end()
        return np.frombuffer(raw[start : start + n * 4], dtype="<i4").astype(np.int64)
    text = strip_comments(raw.decode("utf-8", errors="replace"))
    text = re.sub(r"FoamFile\s*\{[^{}]*\}", "", text)
    m = re.search(r"(\d+)\s*\((.*)\)", text, re.S)
    if not m:
        raise ValueError(f"Invalid ASCII labelList: {path}")
    return np.fromstring(m.group(2), sep=" ", dtype=np.int64)


def _read_foam_points(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if re.search(rb"\bformat\s+binary\s*;", raw[:1000]):
        pos = raw.index(b"}") + 1
        m = re.search(rb"\n(\d+)\s*\(", raw[pos:])
        if not m:
            raise ValueError(f"Invalid binary points: {path}")
        n = int(m.group(1))
        start = pos + m.end()
        return np.frombuffer(raw[start : start + n * 24], dtype="<f8").reshape(n, 3).copy()
    text = strip_comments(raw.decode("utf-8", errors="replace"))
    text = re.sub(r"FoamFile\s*\{[^{}]*\}", "", text)
    m = re.search(r"(\d+)\s*\((.*)\)", text, re.S)
    if not m:
        raise ValueError(f"Invalid ASCII points: {path}")
    n = int(m.group(1))
    nums = m.group(2).replace("(", " ").replace(")", " ")
    return np.fromstring(nums, sep=" ", dtype=np.float64).reshape(n, 3)


def _read_foam_faces(path: Path) -> list[np.ndarray]:
    raw = path.read_bytes()
    if re.search(rb"\bformat\s+binary\s*;", raw[:1000]):
        pos = raw.index(b"}") + 1
        arrays = []
        for _ in range(2):
            m = re.search(rb"\n(\d+)\s*\(", raw[pos:])
            if not m:
                raise ValueError(f"Invalid binary compact faceList: {path}")
            n = int(m.group(1))
            begin = pos + m.end()
            end = begin + n * 4
            arrays.append(np.frombuffer(raw[begin:end], dtype="<i4").astype(np.int64))
            pos = end + 1
        offsets, elems = arrays
        return [elems[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    text = strip_comments(raw.decode("utf-8", errors="replace"))
    text = re.sub(r"FoamFile\s*\{[^{}]*\}", "", text)
    m = re.search(r"(\d+)\s*\((.*)\)", text, re.S)
    if not m:
        raise ValueError(f"Invalid ASCII faces: {path}")
    return [
        np.fromstring(labels, sep=" ", dtype=np.int64)
        for _cnt, labels in re.findall(r"(\d+)\s*\(([^()]*)\)", m.group(2))
    ]


def _read_boundary_meta(path: Path) -> dict[str, tuple[str, int, int]]:
    text = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
    text = re.sub(r"FoamFile\s*\{[^{}]*\}", "", text)
    m = re.search(r"(\d+)\s*\((.*)\)\s*$", text, re.S)
    if not m:
        raise ValueError(f"Invalid boundary file: {path}")
    patches: dict[str, tuple[str, int, int]] = {}
    for pm in re.finditer(r"([A-Za-z0-9_.\-]+)\s*\{([^{}]*)\}", m.group(2)):
        pname = pm.group(1)
        blk = pm.group(2)
        tm = re.search(r"\btype\s+([A-Za-z0-9_]+)\s*;", blk)
        nm = re.search(r"\bnFaces\s+(\d+)\s*;", blk)
        sm = re.search(r"\bstartFace\s+(\d+)\s*;", blk)
        if nm and sm:
            patches[pname] = (tm.group(1) if tm else "patch", int(nm.group(1)), int(sm.group(1)))
    return patches


def read_mesh_geometry(case_dir: Path, time_dir: str | None = None) -> MeshGeometry:
    """Compute exact polyhedral cell centers and volumes from `constant/polyMesh` (or cached C/V)."""
    pm = case_dir / "constant" / "polyMesh"
    if time_dir and (case_dir / time_dir / "polyMesh" / "points").is_file():
        pm = case_dir / time_dir / "polyMesh"
    points = _read_foam_points(pm / "points")
    owner = _read_foam_label_list(pm / "owner")
    neighbour = _read_foam_label_list(pm / "neighbour")
    patches = _read_boundary_meta(pm / "boundary")
    n_cells = int(max(owner.max(), neighbour.max() if len(neighbour) else 0)) + 1
    n_internal = len(neighbour)

    # Prefer OpenFOAM-written C and V fields if present (fast for 100k+ cells)
    tpath = case_dir / time_dir if time_dir else None
    if tpath and (tpath / "C").is_file() and (tpath / "V").is_file():
        centers = read_foam_field(tpath / "C", n_cells=n_cells).internal
        volumes = read_foam_field(tpath / "V", n_cells=n_cells).internal
        return MeshGeometry(n_cells, n_internal, centers, volumes, owner, neighbour, patches, points)

    # Exact divergence-theorem cell center & volume calculation from polyMesh faces
    faces = _read_foam_faces(pm / "faces")
    n_faces = len(faces)
    face_centers = np.zeros((n_faces, 3), dtype=np.float64)
    face_areas = np.zeros((n_faces, 3), dtype=np.float64)
    for fi, fverts in enumerate(faces):
        pts = points[fverts]
        if len(fverts) == 3:
            fc = pts.mean(axis=0)
            fa = 0.5 * np.cross(pts[1] - pts[0], pts[2] - pts[0])
        elif len(fverts) == 4:
            a1 = 0.5 * np.cross(pts[1] - pts[0], pts[2] - pts[0])
            a2 = 0.5 * np.cross(pts[2] - pts[0], pts[3] - pts[0])
            fa = a1 + a2
            n1, n2 = np.linalg.norm(a1), np.linalg.norm(a2)
            c1 = (pts[0] + pts[1] + pts[2]) / 3.0
            c2 = (pts[0] + pts[2] + pts[3]) / 3.0
            fc = (n1 * c1 + n2 * c2) / (n1 + n2) if (n1 + n2) > 0 else pts.mean(axis=0)
        else:
            p0 = pts.mean(axis=0)
            fa = np.zeros(3, dtype=np.float64)
            wsum = 0.0
            fc_acc = np.zeros(3, dtype=np.float64)
            nv = len(fverts)
            for k in range(nv):
                pa, pb = pts[k], pts[(k + 1) % nv]
                tri_a = 0.5 * np.cross(pa - p0, pb - p0)
                tri_n = float(np.linalg.norm(tri_a))
                fa += tri_a
                fc_acc += tri_n * (p0 + pa + pb) / 3.0
                wsum += tri_n
            fc = fc_acc / wsum if wsum > 0 else p0
        face_centers[fi] = fc
        face_areas[fi] = fa

    # Approximate cell centroid seed for numerical stability of pyramid volumes
    c_seed = np.zeros((n_cells, 3), dtype=np.float64)
    c_cnt = np.zeros(n_cells, dtype=np.float64)
    np.add.at(c_seed, owner, face_centers)
    np.add.at(c_cnt, owner, 1.0)
    if n_internal > 0:
        np.add.at(c_seed, neighbour, face_centers[:n_internal])
        np.add.at(c_cnt, neighbour, 1.0)
    c_seed /= np.maximum(c_cnt[:, None], 1.0)

    volumes = np.zeros(n_cells, dtype=np.float64)
    centers = np.zeros((n_cells, 3), dtype=np.float64)
    pyr_own = np.einsum("ij,ij->i", face_centers - c_seed[owner], face_areas) / 3.0
    np.add.at(volumes, owner, pyr_own)
    np.add.at(centers, owner, pyr_own[:, None] * (0.75 * face_centers + 0.25 * c_seed[owner]))
    if n_internal > 0:
        pyr_nei = np.einsum("ij,ij->i", c_seed[neighbour] - face_centers[:n_internal], face_areas[:n_internal]) / 3.0
        np.add.at(volumes, neighbour, pyr_nei)
        np.add.at(
            centers,
            neighbour,
            pyr_nei[:, None] * (0.75 * face_centers[:n_internal] + 0.25 * c_seed[neighbour]),
        )
    valid = volumes > 0
    centers[valid] /= volumes[valid, None]
    centers[~valid] = c_seed[~valid]
    return MeshGeometry(n_cells, n_internal, centers, volumes, owner, neighbour, patches, points)


def compare_fields(
    *,
    field_name: str,
    cand_values: np.ndarray,
    cand_mesh: MeshGeometry,
    ref_values: np.ndarray,
    ref_mesh: MeshGeometry,
    align_pressure_mean: bool = False,
    exact_tol_m: float = 1.0e-9,
    nmse_threshold: float = 0.1,
    reg_floor: float = 1.0e-12,
    compute_gauge_stats: bool = False,
) -> FieldFidelityMetric:
    """Compute volume-weighted L2, NMSE, L_inf, MAE, RMSE on exact or interpolated meshes.

    Never drops non-matching meshes (AMR `interFoam` or `Track A2-Mesh`).
    """
    is_exact = (
        cand_mesh.n_cells == ref_mesh.n_cells
        and cand_mesh.cell_centers.shape == ref_mesh.cell_centers.shape
        and float(np.max(np.abs(cand_mesh.cell_centers - ref_mesh.cell_centers))) <= exact_tol_m
    )

    if is_exact:
        mode = "exact_bijection"
        mapped_cand = cand_values.astype(np.float64, copy=True)
    else:
        tree = cKDTree(cand_mesh.cell_centers)
        dists, idxs = tree.query(ref_mesh.cell_centers, k=1)
        if cand_mesh.n_cells == ref_mesh.n_cells and float(np.max(dists)) <= exact_tol_m:
            # Same coordinates up to cell permutation (e.g., renumberMesh)
            mode = "exact_bijection"
            mapped_cand = cand_values[idxs].astype(np.float64, copy=True)
        else:
            # 4-neighbor IDW interpolation when >= 4 cells available
            k_nn = min(4, cand_mesh.n_cells)
            dk, ik = tree.query(ref_mesh.cell_centers, k=k_nn)
            if k_nn == 1:
                mapped_cand = cand_values[ik].astype(np.float64, copy=True)
                mode = "nearest_cell_interp"
            else:
                mode = "idw_interp"
                zero_mask = dk[:, 0] <= 1.0e-12
                w = 1.0 / np.maximum(dk, 1.0e-12) ** 2
                w /= w.sum(axis=1, keepdims=True)
                if cand_values.ndim == 2:
                    mapped_cand = np.einsum("ij,ijk->ik", w, cand_values[ik])
                else:
                    mapped_cand = np.einsum("ij,ij->i", w, cand_values[ik])
                if np.any(zero_mask):
                    mapped_cand[zero_mask] = cand_values[ik[zero_mask, 0]]

    ref = ref_values.astype(np.float64, copy=True)
    vols = np.maximum(ref_mesh.cell_volumes, 0.0)
    v_tot = float(np.sum(vols)) if float(np.sum(vols)) > 0 else float(len(vols))
    weights = vols / v_tot if float(np.sum(vols)) > 0 else np.full(len(vols), 1.0 / max(len(vols), 1))

    # Align gauge pressure for closed incompressible solvers with zeroGradient pressure BCs
    if align_pressure_mean and ref.ndim == 1:
        mapped_cand = mapped_cand - float(np.sum(weights * mapped_cand))
        ref = ref - float(np.sum(weights * ref))

    rel_l2_gauge: float | None = None
    nmse_gauge: float | None = None
    nmse_gauge_met: bool | None = None
    if compute_gauge_stats and ref.ndim == 1:
        mc_g = mapped_cand - float(np.sum(weights * mapped_cand))
        rf_g = ref - float(np.sum(weights * ref))
        dg_sq = (mc_g - rf_g) ** 2
        rf_g_sq = rf_g**2
        num_g = math.sqrt(float(np.sum(vols * dg_sq)))
        den_g = max(math.sqrt(float(np.sum(vols * rf_g_sq))), reg_floor)
        rel_l2_gauge = num_g / den_g
        mse_g = float(np.mean(dg_sq))
        ref_g_ms = float(np.mean(rf_g_sq))
        nmse_gauge = 0.0 if (mse_g == 0.0) else mse_g / max(ref_g_ms, reg_floor**2)
        nmse_gauge_met = nmse_gauge < nmse_threshold

    diff = mapped_cand - ref
    if diff.ndim == 2:
        diff_sq = np.sum(diff**2, axis=1)
        diff_norm = np.sqrt(diff_sq)
        ref_sq = np.sum(ref**2, axis=1)
        ref_mean = np.sum(weights[:, None] * ref, axis=0)
        ref_var = float(np.sum(weights * np.sum((ref - ref_mean) ** 2, axis=1)))
    else:
        diff_sq = diff**2
        diff_norm = np.abs(diff)
        ref_sq = ref**2
        ref_mean = float(np.sum(weights * ref))
        ref_var = float(np.sum(weights * (ref - ref_mean) ** 2))

    num_l2 = math.sqrt(float(np.sum(vols * diff_sq)))
    den_l2 = max(math.sqrt(float(np.sum(vols * ref_sq))), reg_floor)
    rel_l2 = num_l2 / den_l2

    mse = float(np.mean(diff_sq))
    ref_ms = float(np.mean(ref_sq))
    nmse = 0.0 if (mse == 0.0) else mse / max(ref_ms, reg_floor**2)
    nmse_var = 0.0 if (mse == 0.0) else float(np.sum(weights * diff_sq)) / max(ref_var, reg_floor**2)

    linf = float(np.max(diff_norm)) if len(diff_norm) else 0.0
    mae = float(np.sum(weights * diff_norm))
    rmse = math.sqrt(float(np.sum(weights * diff_sq)))
    exact_zero = bool(np.all(diff == 0.0))

    return FieldFidelityMetric(
        field_name=field_name,
        field_category=categorize_field(field_name),
        mesh_match_mode=mode,
        n_ref_cells=ref_mesh.n_cells,
        n_cand_cells=cand_mesh.n_cells,
        rel_l2_vol=rel_l2,
        nmse=nmse,
        nmse_var=nmse_var,
        linf_abs=linf,
        mae_vol=mae,
        rmse_vol=rmse,
        cellwise_zero=exact_zero,
        nmse_met=(nmse < nmse_threshold),
        rel_l2_gauge=rel_l2_gauge,
        nmse_gauge=nmse_gauge,
        nmse_gauge_met=nmse_gauge_met,
    )


def evaluate_case_against_reference(
    *,
    cand_dir: Path,
    cand_time: str,
    ref_bundle_dir: Path,
    required_fields: tuple[str, ...],
    solver: str,
    domain_topology: str,
    exact_tol_m: float = 1.0e-9,
    nmse_threshold: float = 0.1,
) -> tuple[list[FieldFidelityMetric], bool, list[str]]:
    """Extract reference.tar.gz temporarily and compute per-field fidelity metrics."""
    import json

    ref_json = ref_bundle_dir / "reference.json"
    tar_path = ref_bundle_dir / "reference.tar.gz"
    if not ref_json.is_file() or not tar_path.is_file():
        return [], False, [f"Missing reference bundle at {ref_bundle_dir}"]

    meta = json.loads(ref_json.read_text(encoding="utf-8"))
    ref_prefix = meta.get("selected_prefix", f"case/{meta.get('end_label', '0')}")
    ref_time = ref_prefix.split("/")[-1]
    notes: list[str] = []
    metrics: list[FieldFidelityMetric] = []

    with tempfile.TemporaryDirectory(prefix="psc-ref-") as tmp:
        tmp_path = Path(tmp)
        with tarfile.open(tar_path, "r:gz") as tf:
            # Extract only polyMesh and terminal time directory for speed
            wanted = []
            for m in tf.getmembers():
                nm = m.name.replace("\\", "/").lstrip("./")
                if nm.startswith(("case/constant/polyMesh/", f"{ref_prefix}/")):
                    wanted.append(m)
            tf.extractall(tmp_path, members=wanted, filter="data")

        ref_case = tmp_path / "case"
        if not (ref_case / "constant" / "polyMesh" / "points").is_file():
            return [], False, ["Reference archive missing constant/polyMesh"]

        ref_mesh = read_mesh_geometry(ref_case, time_dir=ref_time)
        cand_mesh = read_mesh_geometry(cand_dir, time_dir=cand_time)

        all_met = True
        for fname in required_fields:
            rf = ref_case / ref_time / fname
            cf = cand_dir / cand_time / fname
            if not rf.is_file():
                notes.append(f"Reference missing field {fname} at {ref_time}")
                continue
            if not cf.is_file():
                notes.append(f"Candidate missing required field {fname} at {cand_time}")
                all_met = False
                continue
            try:
                r_data = read_foam_field(rf, n_cells=ref_mesh.n_cells)
                c_data = read_foam_field(cf, n_cells=cand_mesh.n_cells)
                align_p = (fname in ("p", "p_rgh") and domain_topology == "closed" and solver in ("pisoFoam", "buoyantFoam"))
                compute_gauge_p = (fname in ("p", "p_rgh") and solver in ("pisoFoam", "pimpleFoam"))
                fm = compare_fields(
                    field_name=fname,
                    cand_values=c_data.internal,
                    cand_mesh=cand_mesh,
                    ref_values=r_data.internal,
                    ref_mesh=ref_mesh,
                    align_pressure_mean=align_p,
                    exact_tol_m=exact_tol_m,
                    nmse_threshold=nmse_threshold,
                    compute_gauge_stats=compute_gauge_p,
                )
                metrics.append(fm)
                if not fm.nmse_met:
                    all_met = False
            except Exception as exc:
                notes.append(f"Error comparing {fname}: {exc}")
                all_met = False

    if not metrics:
        all_met = False
    return metrics, all_met, notes
