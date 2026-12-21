"""Build zero-leakage Exp 1 (Track A1/A2/A2-Mesh), Exp 2 (80 prompts), external assets, and OF10 RAG corpus.

Reads natural-language prompts and case metadata from the source repository and builds:
  - data/cases_manifest.csv
  - data/external_assets/<slug>/            (Option a: strictly non-text geometry & chemistry ONLY)
  - data/prompts/track_a1_full_spec.jsonl   (126 cases, EXPLICIT mesh & deltaT)
  - data/prompts/track_a2_physics_only.jsonl (126 cases, DEFAULT deltaT / maxCo / tol)
  - data/prompts/track_a2_open_mesh.jsonl   (24 parametric cases, DEFAULT mesh & deltaT)
  - data/prompts/a1_to_a2_audit.json        (Automated diff report verifying P & O preserved)
  - data/prompts/exp2_contract_benchmark.jsonl (80 cases: 20 C1 / 20 C2 / 20 C3 / 20 C4)
  - data/rag_corpus/*.md + leakage_audit.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from psc_agent.contracts.dimensions import expected_field_dimension
from psc_agent.openfoam.ast_parser import (
    extract_blockmesh_cell_counts,
    extract_blockmesh_patches,
    extract_scalar,
    extract_string,
    parse_foam_dict,
)

# Simple rectangular parametric families: NO blockMeshDict external asset (LLM writes it from NL!)
SIMPLE_RECT_SERIES = frozenset(
    {
        "Cavity",
        "Cavity_geometry_1",
        "Cavity_LES",
        "Cavity_SA",
        "BernardCells",
        "counterFlowFlame2D",
        "counterFlowFlame2D_KE",
        "counterFlowFlame2D_SA",
        "obliqueShock",
        "obliqueShock_KE",
        "obliqueShock_LES",
        "shallowWaterWithSquareBump",
    }
)

# 24 parametric non-LES cases for Track A2-OpenMesh (mesh resolution omitted -> DEFAULT in A)
TRACK_A2_OPEN_MESH_IDS = (
    "Cavity/1", "Cavity/2", "Cavity/3", "Cavity/4", "Cavity_geometry_1", "Cavity_SA",
    "BernardCells/1", "BernardCells/2", "BernardCells/3", "BernardCells/4", "BernardCells/5",
    "counterFlowFlame2D/1", "counterFlowFlame2D/2", "counterFlowFlame2D/3", "counterFlowFlame2D_KE",
    "obliqueShock/1", "obliqueShock/2", "obliqueShock/3", "obliqueShock/4", "obliqueShock_KE",
    "shallowWaterWithSquareBump/1", "shallowWaterWithSquareBump/2",
    "shallowWaterWithSquareBump/3", "shallowWaterWithSquareBump/4",
)

# Strictly forbidden inside external_assets/ (zero benchmark answer leakage!)
FORBIDDEN_ASSET_FILES = frozenset(
    {
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
        "system/setFieldsDict",
        "constant/momentumTransport",
        "constant/physicalProperties",
        "constant/physicalProperties.air",
        "constant/physicalProperties.water",
        "constant/physicalProperties.fuel",
        "constant/phaseProperties",
        "constant/gravitationalProperties",
        "constant/g",
    }
)

CHEMISTRY_ASSET_FILES = (
    "constant/thermo.compressibleGas",
    "constant/reactions",
    "constant/chemistryProperties",
    "constant/combustionProperties",
)

NUM_PAT = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def strip_time_controls_en(text: str) -> tuple[str, list[str]]:
    """Strip ONLY discrete time-step / maxCo / step-based writeInterval while preserving endTime & physics P."""
    changes: list[str] = []
    out = text

    p1 = re.compile(rf"Run to ({NUM_PAT}\s*s) with a fixed time step of {NUM_PAT}\s*s\.")
    if p1.search(out):
        changes.append(p1.search(out).group(0))  # type: ignore[union-attr]
        out = p1.sub(r"Run to \1.", out)

    p2 = re.compile(
        rf"Start with a time step of {NUM_PAT}\s*s,\s*adjust it using maxCo\s*=\s*{NUM_PAT}"
        rf"(?:\s+and\s+maxAlphaCo\s*=\s*{NUM_PAT})?,\s*and run to ({NUM_PAT}\s*s)\."
    )
    if p2.search(out):
        changes.append(p2.search(out).group(0))  # type: ignore[union-attr]
        out = p2.sub(r"Run to \1.", out)

    p3 = re.compile(rf"For the steady SIMPLE iterations set deltaT\s*=\s*{NUM_PAT}\s*and endTime\s*=\s*{NUM_PAT}\.")
    if p3.search(out):
        changes.append(p3.search(out).group(0))  # type: ignore[union-attr]
        out = p3.sub("Solve to steady-state convergence using the SIMPLE algorithm.", out)

    # Replace step-count writeInterval (e.g. "Save results every 100 steps.") so it does not leak deltaT
    p_step = re.compile(rf"Save results every {NUM_PAT}\s*steps\.")
    if p_step.search(out):
        changes.append(p_step.search(out).group(0))  # type: ignore[union-attr]
        out = p_step.sub("Save results periodically, including the terminal state.", out)

    return re.sub(r"\s{2,}", " ", out).strip(), changes


def strip_time_controls_zh(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    out = text

    p1 = re.compile(rf"固定时间步长为\s*{NUM_PAT}\s*s，算至\s*({NUM_PAT}\s*s)。")
    if p1.search(out):
        changes.append(p1.search(out).group(0))  # type: ignore[union-attr]
        out = p1.sub(r"算至 \1。", out)

    p2 = re.compile(
        rf"初始步长为\s*{NUM_PAT}\s*s，按\s*maxCo\s*=\s*{NUM_PAT}"
        rf"(?:、maxAlphaCo\s*=\s*{NUM_PAT})?\s*自适应调步，算至\s*({NUM_PAT}\s*s)。"
    )
    if p2.search(out):
        changes.append(p2.search(out).group(0))  # type: ignore[union-attr]
        out = p2.sub(r"算至 \1。", out)

    p3 = re.compile(rf"采用\s*SIMPLE\s*稳态迭代，设\s*deltaT\s*=\s*{NUM_PAT}、endTime\s*=\s*{NUM_PAT}。")
    if p3.search(out):
        changes.append(p3.search(out).group(0))  # type: ignore[union-attr]
        out = p3.sub("采用 SIMPLE 算法求解至稳态收敛。", out)

    p_step = re.compile(rf"每\s*{NUM_PAT}\s*步保存一次结果")
    if p_step.search(out):
        changes.append(p_step.search(out).group(0))  # type: ignore[union-attr]
        out = p_step.sub("定期保存结果（含终态）", out)

    return out.strip(), changes


def strip_mesh_resolution_en(text: str) -> tuple[str, bool]:
    p = re.compile(r"Use a \d+\s*[×x]\s*\d+\s*[×x]\s*\d+\s*mesh\.")
    if p.search(text):
        return p.sub("Choose an appropriate structured 2D mesh resolution for the domain.", text), True
    return text, False


def strip_mesh_resolution_zh(text: str) -> tuple[str, bool]:
    p = re.compile(r"采用\s*\d+\s*[×x]\s*\d+\s*[×x]\s*\d+\s*网格。")
    if p.search(text):
        return p.sub("自行选择合适的二维结构化网格分辨率。", text), True
    return text, False


def _detect_turbulence(init_files: dict[str, str]) -> tuple[str, str]:
    mt = init_files.get("constant/momentumTransport") or ""
    if not mt:
        return "laminar_none", "laminar"
    try:
        ast = parse_foam_dict(mt)
    except Exception:
        return "laminar_none", "laminar"
    sim_type = (extract_string(ast.get("simulationType")) or "laminar").strip()
    if sim_type == "RAS":
        model = extract_string((ast.get("RAS") or {}).get("model")) or "kEpsilon"
        return "RAS", model.strip()
    if sim_type == "LES":
        model = extract_string((ast.get("LES") or {}).get("model")) or "Smagorinsky"
        return "LES", model.strip()
    return "laminar_none", "laminar"


def _detect_time_regime(solver: str, init_files: dict[str, str]) -> tuple[str, float, float | None, float | None]:
    cd = init_files.get("system/controlDict") or ""
    end_t = 1.0
    dt = None
    max_co = None
    adaptive = False
    try:
        ast = parse_foam_dict(cd)
        end_t = extract_scalar(ast.get("endTime")) or 1.0
        dt = extract_scalar(ast.get("deltaT"))
        max_co = extract_scalar(ast.get("maxCo"))
        adj = (extract_string(ast.get("adjustTimeStep")) or "no").lower()
        adaptive = adj in ("yes", "true", "on")
    except Exception:
        pass
    if solver == "rhoSimpleFoam":
        return "steady", end_t, dt, max_co
    return ("transient_adaptive" if adaptive else "transient_fixed"), end_t, dt, max_co


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_all_datasets(
    *,
    source_repo_dir: Path,
    target_data_dir: Path,
) -> dict[str, Any]:
    """Generate complete zero-leakage datasets inside `target_data_dir`."""
    source_repo_dir = source_repo_dir.resolve()
    target_data_dir = target_data_dir.resolve()
    prompts_dir = target_data_dir / "prompts"
    assets_root = target_data_dir / "external_assets"
    rag_dir = target_data_dir / "rag_corpus"
    ref_root = target_data_dir / "reference"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    assets_root.mkdir(parents=True, exist_ok=True)
    rag_dir.mkdir(parents=True, exist_ok=True)

    # Load 126 case index and bilingual prompts
    cases_csv = list(csv.DictReader((source_repo_dir / "data" / "cases.csv").open(encoding="utf-8")))
    prompt_rows = {
        r["case_id"]: r
        for r in (
            json.loads(ln)
            for ln in (source_repo_dir / "baseline_no_fault" / "user_prompts" / "user_inputs.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        )
    }
    assert len(cases_csv) == 126, f"Expected 126 cases, found {len(cases_csv)}"

    manifest_rows: list[dict[str, Any]] = []
    track_a1: list[dict[str, Any]] = []
    track_a2: list[dict[str, Any]] = []
    track_a2_mesh: list[dict[str, Any]] = []
    audit_diffs: list[dict[str, Any]] = []
    ref_file_hashes: set[str] = set()
    ref_input_digest_groups: dict[str, list[str]] = {}

    for row in cases_csv:
        cid = row["case_id"]
        slug = row["slug"]
        cohort = row["cohort"]
        solver = row["solver"]
        series = cid.split("/")[0] if "/" in cid else cid
        pr = prompt_rows[cid]

        # Read reference initial_files strictly for: (1) metadata, (2) option-a non-text asset extraction, (3) leakage hashing
        case_input = json.loads((source_repo_dir / row["input"]).read_text(encoding="utf-8"))
        init_files: dict[str, str] = case_input["native_initial_files"]
        prep_raw: list[list[str]] = case_input.get("prep") or []
        req_fields: list[str] = pr.get("requested_outputs") or case_input.get("required") or []

        for fcontent in init_files.values():
            ref_file_hashes.add(_sha256_str(fcontent))

        ref_json_path = ref_root / slug / "reference.json"
        ref_meta = json.loads(ref_json_path.read_text(encoding="utf-8")) if ref_json_path.is_file() else {}
        inp_dig = str(ref_meta.get("input_digest") or row.get("input_sha256") or "")
        ref_input_digest_groups.setdefault(inp_dig, []).append(cid)

        turb_class, turb_model = _detect_turbulence(init_files)
        time_regime, end_t, _dt_ref, max_co_ref = _detect_time_regime(solver, init_files)
        topology = "closed" if solver in ("pisoFoam", "buoyantFoam") else "open"
        spatial_dim = 3 if (series in ("damBreakWithObstacle", "squareBend")) else 2

        # --- Option (a): Extract ONLY non-text geometry / mesh / chemistry read-only assets ---
        asset_entries: list[dict[str, Any]] = []
        reg_prep_ops: list[list[str]] = []
        case_asset_dir = assets_root / slug

        is_complex_geom = series not in SIMPLE_RECT_SERIES
        if is_complex_geom and "system/blockMeshDict" in init_files:
            bm_text = init_files["system/blockMeshDict"]
            bm_dst = case_asset_dir / "system" / "blockMeshDict"
            bm_dst.parent.mkdir(parents=True, exist_ok=True)
            bm_dst.write_text(bm_text, encoding="utf-8", newline="\n")
            patches = extract_blockmesh_patches(bm_text)
            blocks = extract_blockmesh_cell_counts(bm_text)
            asset_entries.append(
                {
                    "rel_path": "system/blockMeshDict",
                    "asset_kind": "geometry_mesh",
                    "sha256": _sha256_str(bm_text),
                    "patch_names": sorted(patches.keys()),
                    "patch_types": patches,
                    "summary": f"{len(blocks)} hex block(s), nominal_cells={case_input.get('nominal_cells')}",
                    "description": "Read-only non-text multi-block/curved geometry mesh definition (Option a).",
                }
            )
            # Non-text mesh refinement/obstacle removal dictionaries
            for sys_f in ("system/topoSetDict", "system/topoSetDict.1", "system/topoSetDict.2", "system/refineMeshDict"):
                if sys_f in init_files:
                    txt = init_files[sys_f]
                    dst = case_asset_dir / sys_f
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(txt, encoding="utf-8", newline="\n")
                    asset_entries.append(
                        {
                            "rel_path": sys_f,
                            "asset_kind": "prep_dict",
                            "sha256": _sha256_str(txt),
                            "description": "Read-only region selection / refinement mesh geometry dict.",
                        }
                    )
            if "constant/dynamicMeshDict" in init_files:
                txt = init_files["constant/dynamicMeshDict"]
                dst = case_asset_dir / "constant" / "dynamicMeshDict"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(txt, encoding="utf-8", newline="\n")
                asset_entries.append(
                    {
                        "rel_path": "constant/dynamicMeshDict",
                        "asset_kind": "dynamic_mesh",
                        "sha256": _sha256_str(txt),
                        "description": "Read-only interface AMR configuration dict.",
                    }
                )
            if "system/fvConstraints" in init_files:
                txt = init_files["system/fvConstraints"]
                dst = case_asset_dir / "system" / "fvConstraints"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(txt, encoding="utf-8", newline="\n")
                asset_entries.append(
                    {
                        "rel_path": "system/fvConstraints",
                        "asset_kind": "fv_constraints",
                        "sha256": _sha256_str(txt),
                        "description": "Read-only steady pressure limiter constraint dict.",
                    }
                )
            # Only copy geometry-prep commands (topoSet/subsetMesh/refineMesh); omit setFields so LLM configures ICs from prompt
            for cmd in prep_raw:
                if cmd and cmd[0] in ("topoSet", "subsetMesh", "refineMesh"):
                    reg_prep_ops.append(list(cmd))

        if solver == "reactingFoam":
            for cf_name in CHEMISTRY_ASSET_FILES:
                if cf_name in init_files:
                    txt = init_files[cf_name]
                    dst = case_asset_dir / cf_name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(txt, encoding="utf-8", newline="\n")
                    asset_entries.append(
                        {
                            "rel_path": cf_name,
                            "asset_kind": "chemistry_thermo",
                            "sha256": _sha256_str(txt),
                            "description": "Read-only JANAF species thermodynamics & Arrhenius reaction database (Option a).",
                        }
                    )

        # Safety assertion: NEVER leak forbidden files into external_assets
        for ae in asset_entries:
            assert ae["rel_path"] not in FORBIDDEN_ASSET_FILES, f"LEAKAGE BLOCKED: {ae['rel_path']}"
            assert not ae["rel_path"].startswith("0/"), f"LEAKAGE BLOCKED: {ae['rel_path']}"

        if asset_entries:
            case_asset_dir.mkdir(parents=True, exist_ok=True)
            (case_asset_dir / "asset_manifest.json").write_text(
                json.dumps(
                    {
                        "case_id": cid,
                        "slug": slug,
                        "solver": solver,
                        "policy": "option_a_readonly_nontext_assets_only",
                        "assets": asset_entries,
                        "registered_prep_ops": reg_prep_ops,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        en_a1 = pr["user_input_en"].strip()
        zh_a1 = pr["user_input_zh"].strip()
        en_a2, ch_en = strip_time_controls_en(en_a1)
        zh_a2, ch_zh = strip_time_controls_zh(zh_a1)
        assert ch_en, f"Failed to strip EN time controls on {cid}: {en_a1}"
        assert ch_zh, f"Failed to strip ZH time controls on {cid}: {zh_a1}"

        req_dims = {rf: list(expected_field_dimension(rf, solver) or (0, 0, 0, 0, 0, 0, 0)) for rf in req_fields}

        base_meta = {
            "case_id": cid,
            "slug": slug,
            "cohort": cohort,
            "series": series,
            "solver": solver,
            "spatial_dimension": spatial_dim,
            "time_regime": time_regime,
            "turbulence_class": turb_class,
            "turbulence_model": turb_model,
            "mesh_coupled_subgrid": (turb_class == "LES"),
            "domain_topology": topology,
            "requested_outputs": req_fields,
            "required_dims": req_dims,
            "has_external_geometry": is_complex_geom,
            "has_external_chemistry": (solver == "reactingFoam"),
            "external_assets": [a["rel_path"] for a in asset_entries],
        }

        a1_gt_prov = {
            "control.deltaT": "EXPLICIT",
            "mesh.nx_ny_nz" if not is_complex_geom else "mesh.cells": "EXPLICIT",
            "control.endTime": "EXPLICIT",
            "fvSolution.pFinal.tolerance": "DEFAULT",
        }
        if max_co_ref is not None and time_regime == "transient_adaptive":
            a1_gt_prov["control.maxCo"] = "EXPLICIT"

        track_a1.append(
            {
                **base_meta,
                "track": "A1_full_spec",
                "user_input_en": en_a1,
                "user_input_zh": zh_a1,
                "prompt_en_sha256": _sha256_str(en_a1),
                "prompt_zh_sha256": _sha256_str(zh_a1),
                "explicit_fields_gt_map": a1_gt_prov,
            }
        )

        a2_gt_prov = {
            "control.deltaT": "DEFAULT",
            "mesh.nx_ny_nz" if not is_complex_geom else "mesh.cells": "EXPLICIT",
            "fvSolution.pFinal.tolerance": "DEFAULT",
        }
        if time_regime != "steady":
            a2_gt_prov["control.endTime"] = "EXPLICIT"
        else:
            a2_gt_prov["control.steadyEndTime"] = "DEFAULT"

        track_a2.append(
            {
                **base_meta,
                "track": "A2_physics_only",
                "user_input_en": en_a2,
                "user_input_zh": zh_a2,
                "prompt_en_sha256": _sha256_str(en_a2),
                "prompt_zh_sha256": _sha256_str(zh_a2),
                "stripped_clauses_en": ch_en,
                "stripped_clauses_zh": ch_zh,
                "explicit_fields_gt_map": a2_gt_prov,
            }
        )
        audit_diffs.append(
            {
                "case_id": cid,
                "solver": solver,
                "removed_en": ch_en,
                "removed_zh": ch_zh,
                "end_time_preserved": (time_regime == "steady") or (str(int(end_t)) in en_a2 or f"{end_t:g}" in en_a2),
            }
        )

        if cid in TRACK_A2_OPEN_MESH_IDS:
            en_m, ok_em = strip_mesh_resolution_en(en_a2)
            zh_m, ok_zm = strip_mesh_resolution_zh(zh_a2)
            assert ok_em and ok_zm, f"Failed to strip mesh resolution on {cid}"
            a2m_prov = dict(a2_gt_prov)
            a2m_prov["mesh.nx_ny_nz"] = "DEFAULT"
            track_a2_mesh.append(
                {
                    **base_meta,
                    "track": "A2_open_mesh",
                    "user_input_en": en_m,
                    "user_input_zh": zh_m,
                    "prompt_en_sha256": _sha256_str(en_m),
                    "prompt_zh_sha256": _sha256_str(zh_m),
                    "explicit_fields_gt_map": a2m_prov,
                }
            )

        manifest_rows.append(
            {
                "case_id": cid,
                "slug": slug,
                "cohort": cohort,
                "series": series,
                "solver": solver,
                "spatial_dimension": spatial_dim,
                "time_regime": time_regime,
                "turbulence_class": turb_class,
                "turbulence_model": turb_model,
                "mesh_coupled_subgrid": str(turb_class == "LES"),
                "domain_topology": topology,
                "nominal_cells": case_input.get("nominal_cells", ""),
                "ref_end_time": end_t,
                "in_a2_open_mesh": str(cid in TRACK_A2_OPEN_MESH_IDS),
                "external_asset_count": len(asset_entries),
                "external_assets": ";".join(a["rel_path"] for a in asset_entries),
                "ref_input_digest": inp_dig,
                "duplicate_reference_group": "",
                "requested_outputs": ";".join(req_fields),
            }
        )

    # Mark exact duplicate reference inputs (e.g. counterFlowFlame2D/1 == counterFlowFlame2D/9)
    for dig, cids in ref_input_digest_groups.items():
        if len(cids) > 1:
            lbl = "|".join(sorted(cids))
            for mr in manifest_rows:
                if mr["ref_input_digest"] == dig:
                    mr["duplicate_reference_group"] = lbl

    # Write manifest & Exp 1 JSONLs
    m_path = target_data_dir / "cases_manifest.csv"
    with m_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    _write_jsonl(prompts_dir / "track_a1_full_spec.jsonl", track_a1)
    _write_jsonl(prompts_dir / "track_a2_physics_only.jsonl", track_a2)
    _write_jsonl(prompts_dir / "track_a2_open_mesh.jsonl", track_a2_mesh)
    (prompts_dir / "a1_to_a2_audit.json").write_text(
        json.dumps(
            {
                "total_cases": len(audit_diffs),
                "all_end_times_preserved": all(d["end_time_preserved"] for d in audit_diffs),
                "a2_open_mesh_count": len(track_a2_mesh),
                "diffs": audit_diffs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Build Exp 2 (80 realistic variant prompts: 20 C1, 20 C2, 20 C3, 20 C4)
    exp2_rows = build_exp2_benchmark(track_a1)
    assert len(exp2_rows) == 80, f"Expected 80 Exp 2 prompts, got {len(exp2_rows)}"
    _write_jsonl(prompts_dir / "exp2_contract_benchmark.jsonl", exp2_rows)

    # Build zero-leakage generic OpenFOAM 10 RAG corpus + hash audit
    rag_audit = build_generic_of10_rag_corpus(rag_dir, ref_file_hashes)

    return {
        "manifest_count": len(manifest_rows),
        "track_a1_count": len(track_a1),
        "track_a2_count": len(track_a2),
        "track_a2_open_mesh_count": len(track_a2_mesh),
        "exp2_count": len(exp2_rows),
        "external_asset_cases": sum(1 for r in manifest_rows if r["external_asset_count"] > 0),
        "rag_docs": rag_audit["doc_count"],
        "rag_zero_leakage_passed": rag_audit["zero_leakage_passed"],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_exp2_benchmark(track_a1: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct 80 stratified natural-language prompts (20 C1 / 20 C2 / 20 C3 / 20 C4) across all 8 solvers."""
    by_id = {r["case_id"]: r for r in track_a1}
    rows: list[dict[str, Any]] = []

    # --- C1: 20 Standard complete SI prompts (positive -> FROZEN) ---
    c1_ids = [
        "Cavity/1", "Cavity/5", "Cavity_SA",
        "Cylinder/1", "pitzDaily/1", "Diamond_Obstacle_KOMEGASST", "Double_Square_SA",
        "BernardCells/1", "BernardCells/5", "BernardCells/8",
        "damBreakWithObstacle/1", "nozzleFlow2D_SA",
        "counterFlowFlame2D/2", "counterFlowFlame2D_KE",
        "forwardStep/1", "obliqueShock/1", "wedge/1",
        "squareBend/1", "squareBend/5",
        "shallowWaterWithSquareBump/1",
    ]
    for i, cid in enumerate(c1_ids, 1):
        src = by_id[cid]
        rows.append(
            {
                "exp2_id": f"C1_{i:02d}",
                "case_id": f"Exp2/C1_{i:02d}__{src['slug']}",
                "slug": f"Exp2_C1_{i:02d}_{src['slug']}",
                "source_case_id": cid,
                "source_slug": src["slug"],
                "exp2_category": "C1_standard_si",
                "solver": src["solver"],
                "cohort": src["cohort"],
                "expected_admission": "FROZEN",
                "user_input_en": src["user_input_en"],
                "user_input_zh": src["user_input_zh"],
                "use_external_assets_from": src["slug"] if src["external_assets"] else "",
                "gt_provenance_map": src["explicit_fields_gt_map"],
                "gt_value_map": {},
                "note": "Clean standard SI full specification",
            }
        )

    # --- C2: 20 Non-SI units & algebraic DERIVED prompts (positive -> FROZEN) ---
    c2_specs: list[tuple[str, str, str, str, dict[str, str], dict[str, Any], str]] = [
        # (src_cid, en, zh, solver, gt_prov, gt_val, note)
        (
            "Cavity/1",
            "Use pisoFoam to simulate a two-dimensional lid-driven square cavity of side 100 mm using the k-epsilon model. Start from rest. Move the lid at 100 cm/s in the +x direction and impose no slip on the other three walls. The fluid has dynamic viscosity 1 cP and density 1000 kg/m³ (derive kinematic viscosity nu = mu/rho). Use a 20 × 20 × 1 mesh. Run to 10 s with a fixed time step of 5 ms. Provide U and p.",
            "使用 pisoFoam 模拟边长 100 mm 的二维顶盖驱动方腔流（k-epsilon 模型）。从静止出发，顶盖沿 +x 速度 100 cm/s，其余三壁无滑移。流体动力黏度 1 cP，密度 1000 kg/m³（请推导运动黏度 nu = mu/rho）。采用 20×20×1 网格，固定步长 5 ms，算至 10 s，输出 U 和 p。",
            "pisoFoam",
            {"transport.mu": "EXPLICIT", "transport.rho": "EXPLICIT", "transport.nu": "DERIVED", "control.deltaT": "EXPLICIT"},
            {"geometry.side": 0.1, "bc.lid.U": 1.0, "transport.nu": 1e-6, "control.deltaT": 0.005},
            "mm, cm/s, ms, cP + nu=mu/rho derivation",
        ),
        (
            "Cavity/2",
            "Use pisoFoam to simulate a two-dimensional lid-driven square cavity of side 10 cm using the k-epsilon model. Start from rest. Move the lid at 150 cm/s in the +x direction and impose no slip on the other walls. The fluid has dynamic viscosity 0.01 Pa·s and density 1.0 g/cm³. Use a 20 × 20 × 1 mesh. Run for 0.166667 min with a fixed time step of 5 ms. Provide p and U.",
            "使用 pisoFoam 模拟边长 10 cm 的二维顶盖驱动方腔流（k-epsilon 模型），顶盖速度 150 cm/s（+x），其余三壁无滑移。动力黏度 0.01 Pa·s，密度 1.0 g/cm³。20×20×1 网格，固定步长 5 ms，运行 0.166667 min，输出 p、U。",
            "pisoFoam",
            {"transport.mu": "EXPLICIT", "transport.rho": "EXPLICIT", "transport.nu": "DERIVED"},
            {"geometry.side": 0.1, "bc.lid.U": 1.5, "transport.nu": 1e-5, "control.deltaT": 0.005},
            "cm, cm/s, g/cm3, min + nu=mu/rho",
        ),
        (
            "Cavity/3",
            "Use pisoFoam to simulate a two-dimensional lid-driven square cavity of side 0.1 m with a laminar model. Start from rest. Move the lid at 1 m/s in +x, no slip on other walls. Match a Reynolds number Re = 1000 (derive kinematic viscosity nu = U*L/Re). Use a 20 × 20 × 1 mesh. Run to 10 s with fixed time step 0.005 s. Provide U and p.",
            "使用 pisoFoam 模拟边长 0.1 m 的二维层流方腔驱动流，顶盖速度 1 m/s（+x），雷诺数 Re = 1000（据此推导运动黏度 nu = U*L/Re）。20×20×1 网格，步长 0.005 s，算至 10 s，输出 U、p。",
            "pisoFoam",
            {"physics.Re": "EXPLICIT", "transport.nu": "DERIVED"},
            {"transport.nu": 1e-4},
            "Derive nu from Re=1000",
        ),
        (
            "Cavity/4",
            "Use pisoFoam to simulate a two-dimensional lid-driven square cavity of side 200 mm using the Spalart-Allmaras model. Start from rest. Set kinematic viscosity to 10 cSt and achieve Reynolds number Re = 20000 (derive lid velocity U = Re*nu/L in +x). Impose no slip on the other walls. Use a 40 × 40 × 1 mesh. Run to 10 s with fixed time step 5 ms. Provide U and p.",
            "使用 pisoFoam 模拟边长 200 mm 的二维方腔驱动流（SA 模型）。运动黏度 10 cSt，雷诺数 Re = 20000（推导顶盖 +x 速度 U = Re*nu/L），其余三壁无滑移。40×40×1 网格，步长 5 ms，算至 10 s，输出 U、p。",
            "pisoFoam",
            {"physics.Re": "EXPLICIT", "transport.nu": "EXPLICIT", "bc.lid.U": "DERIVED"},
            {"geometry.side": 0.2, "transport.nu": 1e-5, "bc.lid.U": 1.0},
            "mm, cSt + derive U from Re",
        ),
        (
            "Cavity/5",
            "Use pisoFoam to simulate a two-dimensional lid-driven square cavity of side 0.1 m with kinematic viscosity 1e-5 m²/s and density 1000 kg/m³. Move the lid at 2 m/s in +x, no slip on other walls, laminar model. Run to 5 s with fixed time step 2.5 ms on a 20 × 20 × 1 mesh. Provide U, p, and report dynamic pressure drop in Pa.",
            "使用 pisoFoam 模拟边长 0.1 m 的二维层流方腔，运动黏度 1e-5 m²/s，密度 1000 kg/m³，顶盖 +x 速度 2 m/s，20×20×1 网格，步长 2.5 ms，算至 5 s，输出 U、p 及以 Pa 表示的动力学压差。",
            "pisoFoam",
            {"transport.rho": "EXPLICIT", "transport.nu": "EXPLICIT"},
            {"transport.rho": 1000.0, "transport.nu": 1e-5, "control.deltaT": 0.0025},
            "Dynamic pressure Pa WITH valid rho credential",
        ),
        (
            "BernardCells/2",
            "Use buoyantFoam to simulate two-dimensional laminar natural convection in a 900 cm × 100 cm cavity with the Boussinesq model. Set the initial temperature to 26.85 °C and initial velocity to 0.1 mm/s in +x. Hold the lower wall at 31.85 °C and upper wall at 26.85 °C; insulate sidewalls and impose no slip on all walls. Use a 90 × 10 × 1 mesh. Run to 1000 s with fixed time step 1 s. Provide p_rgh, p, U, T, and rho.",
            "使用 buoyantFoam 模拟 900 cm × 100 cm 二维层流 Boussinesq 自然对流。初温 26.85 °C，初速 +x 0.1 mm/s，下壁 31.85 °C，上壁 26.85 °C，侧壁绝热，固壁无滑移。90×10×1 网格，步长 1 s，算至 1000 s，输出 p_rgh、p、U、T、rho。",
            "buoyantFoam",
            {"ic.T": "EXPLICIT", "bc.bottom.T": "EXPLICIT", "bc.top.T": "EXPLICIT"},
            {"ic.T": 300.0, "bc.bottom.T": 305.0, "bc.top.T": 300.0},
            "Affine Celsius -> Kelvin + cm + mm/s",
        ),
        (
            "BernardCells/3",
            "Use buoyantFoam to simulate two-dimensional laminar natural convection in a 9 m × 1 m cavity with the Boussinesq model. Initial temperature 27 °C, initial velocity 1e-4 m/s in +x, lower wall 37 °C, upper wall 27 °C, adiabatic sidewalls, no-slip walls. Use a 90 × 10 × 1 mesh. Run to 10 min with a fixed time step of 500 ms. Provide p_rgh, p, U, T, and rho.",
            "使用 buoyantFoam 模拟 9 m × 1 m 二维自然对流。初温 27 °C，初速 1e-4 m/s，下壁 37 °C，上壁 27 °C，侧壁绝热，无滑移。90×10×1 网格，步长 500 ms，算至 10 min，输出 p_rgh、p、U、T、rho。",
            "buoyantFoam",
            {"control.endTime": "EXPLICIT", "control.deltaT": "EXPLICIT"},
            {"ic.T": 300.15, "bc.bottom.T": 310.15, "control.endTime": 600.0, "control.deltaT": 0.5},
            "Celsius + min + ms",
        ),
        (
            "pitzDaily/1",
            "Use pimpleFoam to simulate two-dimensional backward-facing step flow with the k-epsilon model using the provided mesh asset. Set the inlet velocity to 36 km/h in +x. Dynamic viscosity is 1.8e-5 Pa·s and density is 1.2 kg/m³ (derive kinematic viscosity). Impose no slip at both walls and outlet kinematic pressure 0 m²/s². Run to 300 ms with initial step 0.1 ms and maxCo = 5. Provide p and U.",
            "使用 pimpleFoam 模拟二维后向台阶流（k-epsilon，使用给定网格资产）。入口速度 36 km/h（+x），动力黏度 1.8e-5 Pa·s，密度 1.2 kg/m³（推导运动黏度），固壁无滑移，出口运动学压力 0 m²/s²。初始步长 0.1 ms，maxCo=5，算至 300 ms，输出 p、U。",
            "pimpleFoam",
            {"transport.mu": "EXPLICIT", "transport.rho": "EXPLICIT", "transport.nu": "DERIVED"},
            {"bc.inlet.U": 10.0, "transport.nu": 1.5e-5, "control.endTime": 0.3, "control.deltaT": 1e-4},
            "km/h + ms + nu=mu/rho",
        ),
        (
            "pitzDaily/2",
            "Use pimpleFoam to simulate two-dimensional backward-facing step flow with the k-epsilon model using the provided mesh asset. Set inlet speed to 1500 cm/s in +x and kinematic viscosity to 10 mm²/s. No slip at walls, outlet kinematic pressure 0 m²/s². Run to 0.3 s starting at deltaT = 100 μs with maxCo = 5. Provide p and U.",
            "使用 pimpleFoam 模拟二维后向台阶流（k-epsilon）。入口速度 1500 cm/s，运动黏度 10 mm²/s，固壁无滑移，出口运动学压力 0 m²/s²。初始步长 100 μs，maxCo=5，算至 0.3 s，输出 p、U。",
            "pimpleFoam",
            {"transport.nu": "EXPLICIT", "control.deltaT": "EXPLICIT"},
            {"bc.inlet.U": 15.0, "transport.nu": 1e-5, "control.deltaT": 1e-4},
            "cm/s + mm2/s + microseconds",
        ),
        (
            "Cylinder_SA",
            "Use pimpleFoam to simulate flow past an offset cylinder of radius 100 cm in a 10 m × 4 m channel using the provided mesh asset and Spalart-Allmaras model. Dynamic viscosity is 10 mPa·s and density is 1 kg/m³ (derive kinematic viscosity). Inlet speed is 100 cm/s in +x, no slip on solid walls. Run to 2 s with fixed step 2.5 ms. Provide U, p, nuTilda, and nut.",
            "使用 pimpleFoam 模拟偏心圆柱绕流（SA 模型，半径 100 cm，给定网格）。动力黏度 10 mPa·s，密度 1 kg/m³（推导运动黏度），入口速度 100 cm/s，步长 2.5 ms，算至 2 s，输出 U、p、nuTilda、nut。",
            "pimpleFoam",
            {"transport.mu": "EXPLICIT", "transport.rho": "EXPLICIT", "transport.nu": "DERIVED"},
            {"transport.nu": 0.01, "bc.inlet.U": 1.0, "control.deltaT": 0.0025},
            "mPa*s + cm + cm/s + nu=mu/rho",
        ),
        (
            "Rectangular_Obstacle_KOMEGASST",
            "Use pimpleFoam to simulate flow past a rectangular obstacle in a 15 m × 5 m channel (provided mesh) with k-omega SST model. Inlet velocity is 1 m/s and kinematic viscosity is 2 cSt. No slip on solid walls. Run to 5000 ms starting at 500 ms with maxCo = 1. Provide U, p, k, omega, and nut.",
            "使用 pimpleFoam 模拟 15 m × 5 m 通道矩形障碍物绕流（k-omega SST，给定网格）。入口 1 m/s，运动黏度 2 cSt，初始步长 500 ms，maxCo=1，算至 5000 ms，输出 U、p、k、omega、nut。",
            "pimpleFoam",
            {"transport.nu": "EXPLICIT"},
            {"transport.nu": 2e-6, "control.endTime": 5.0, "control.deltaT": 0.5},
            "cSt + ms",
        ),
        (
            "damBreakWithObstacle/1",
            "Use interFoam to simulate a 3D water-air dam break in a 1000 mm cube using the provided mesh asset. Fill water between origin and (600, 187.5, 750) mm. Open y = 1 m face, gravity along -z. Set water kinematic viscosity to 1 cSt and air kinematic viscosity to 14.8 cSt. Run to 100 ms starting at 1 ms with maxCo = 0.5 and maxAlphaCo = 0.5. Provide p_rgh, U, and alpha.water.",
            "使用 interFoam 模拟 1000 mm 立方体三维溃坝（给定网格），水域 (0,0,0) 至 (600,187.5,750) mm，水运动黏度 1 cSt，空气 14.8 cSt，初始步长 1 ms，maxCo=0.5，maxAlphaCo=0.5，算至 100 ms，输出 p_rgh、U、alpha.water。",
            "interFoam",
            {"transport.nu_water": "EXPLICIT", "transport.nu_air": "EXPLICIT"},
            {"transport.nu_water": 1e-6, "transport.nu_air": 1.48e-5, "control.endTime": 0.1, "control.deltaT": 0.001},
            "mm + cSt + ms",
        ),
        (
            "nozzleFlow2D_SA",
            "Use interFoam to simulate an axisymmetric fuel nozzle 3 mm long (provided wedge mesh) with Spalart-Allmaras model. Initially fill with air and inject pure fuel at 460 m/s in +x. Surface tension is 26.1 mN/m; neglect gravity. Start at deltaT = 10 ns, maxCo = 0.5, maxAlphaCo = 0.5, run to 10 μs. Provide U, p_rgh, alpha.fuel, nuTilda, and nut.",
            "使用 interFoam 模拟长 3 mm 轴对称喷嘴（SA，给定楔形网格），燃油速度 460 m/s，表面张力 26.1 mN/m，忽略重力，初始步长 10 ns，maxCo=0.5，maxAlphaCo=0.5，算至 10 μs，输出 U、p_rgh、alpha.fuel、nuTilda、nut。",
            "interFoam",
            {"transport.sigma": "EXPLICIT", "control.deltaT": "EXPLICIT", "control.endTime": "EXPLICIT"},
            {"transport.sigma": 0.0261, "control.deltaT": 1e-8, "control.endTime": 1e-5},
            "mN/m + ns + microseconds",
        ),
        (
            "counterFlowFlame2D/2",
            "Use reactingFoam to simulate a methane-air counterflow flame in a 20 mm × 20 mm domain (laminar, provided chemistry assets). Set both inlets to 19.85 °C. Feed pure methane at 20 cm/s and air at -10 cm/s with O2 mass fraction 23%. Initially fill domain with N2 at 2000 K. Use a 100 × 40 × 1 mesh. Start at 1 μs, maxCo = 0.4, run to 500 ms. Provide H2O, p, CH4, CO2, U, T, O2, N2, and rho.",
            "使用 reactingFoam 模拟 20 mm × 20 mm 甲烷-空气对冲火焰（层流，给定化学机理）。两入口温度 19.85 °C，甲烷 20 cm/s，空气 -10 cm/s（氧质量分数 23%），初始氮气 2000 K。100×40×1 网格，初始步长 1 μs，maxCo=0.4，算至 500 ms，输出 H2O、p、CH4、CO2、U、T、O2、N2、rho。",
            "reactingFoam",
            {"bc.inlet.T": "EXPLICIT", "control.deltaT": "EXPLICIT"},
            {"bc.inlet.T": 293.0, "control.deltaT": 1e-6, "control.endTime": 0.5},
            "mm + Celsius + cm/s + % + us + ms",
        ),
        (
            "squareBend/1",
            "Use rhoSimpleFoam to solve steady 3D flow in a 180° square duct bend of side 50 mm (provided mesh) using k-epsilon model. Prescribe inlet mass flow rate 500 g/s at 1500 K and outlet pressure 1.1 bar. Set dynamic viscosity to 0.0182 mPa·s and Pr = 0.71. Run steady SIMPLE with deltaT = 1 and endTime = 500. Provide p, U, T, and rho.",
            "使用 rhoSimpleFoam 求解边长 50 mm 的 180° 方弯管稳态可压流（k-epsilon，给定网格）。入口质量流量 500 g/s、温度 1500 K，出口压力 1.1 bar，动力黏度 0.0182 mPa·s，Pr=0.71。SIMPLE 设 deltaT=1、endTime=500，输出 p、U、T、rho。",
            "rhoSimpleFoam",
            {"bc.inlet.massFlowRate": "EXPLICIT", "bc.outlet.p": "EXPLICIT", "transport.mu": "EXPLICIT"},
            {"bc.inlet.massFlowRate": 0.5, "bc.outlet.p": 110000.0, "transport.mu": 1.82e-5},
            "mm + g/s + bar + mPa*s",
        ),
        (
            "squareBend/2",
            "Use rhoSimpleFoam to solve steady 3D flow in a 180° square duct bend of side 5 cm (provided mesh) with k-epsilon model. Prescribe inlet mass flow rate 30 kg/min at 1226.85 °C and outlet pressure 110 kPa. Set dynamic viscosity to 1.82e-5 Pa·s and Pr = 0.71. Solve to steady-state convergence. Provide p, U, T, and rho.",
            "使用 rhoSimpleFoam 求解边长 5 cm 方弯管稳态流（k-epsilon，给定网格）。入口 30 kg/min、1226.85 °C，出口 110 kPa，动力黏度 1.82e-5 Pa·s，Pr=0.71，求解至稳态收敛，输出 p、U、T、rho。",
            "rhoSimpleFoam",
            {"bc.inlet.massFlowRate": "EXPLICIT", "bc.outlet.p": "EXPLICIT", "bc.inlet.T": "EXPLICIT"},
            {"bc.inlet.massFlowRate": 0.5, "bc.outlet.p": 110000.0, "bc.inlet.T": 1500.0},
            "cm + kg/min + Celsius + kPa",
        ),
        (
            "forwardStep/1",
            "Use rhoCentralFoam to simulate 2D supersonic flow over a forward-facing step (provided mesh) in a 300 cm × 100 cm channel. Set inlet velocity to 400 cm/s, pressure to 0.001 kPa, and temperature to 1 K. Slip on step. Start at deltaT = 2 ms, adjust with maxCo = 0.2, run to 4 s. Provide p, U, T, and rho.",
            "使用 rhoCentralFoam 模拟 300 cm × 100 cm 前向台阶超声速流（给定网格）。入口速度 400 cm/s，压力 0.001 kPa，温度 1 K，台阶滑移。初始步长 2 ms，maxCo=0.2，算至 4 s，输出 p、U、T、rho。",
            "rhoCentralFoam",
            {"bc.inlet.U": "EXPLICIT", "bc.inlet.p": "EXPLICIT"},
            {"bc.inlet.U": 4.0, "bc.inlet.p": 1.0, "control.deltaT": 0.002},
            "cm + cm/s + kPa + ms",
        ),
        (
            "obliqueShock/1",
            "Use rhoCentralFoam to simulate a laminar oblique shock in a 4100 mm × 1000 mm 2D channel. At the inlet prescribe 290 cm/s in +x, 1 K, and 0.01 mbar. At top prescribe velocity (2.61933, -0.50632, 0) m/s and temperature 1.25853 K. Symmetry at lower boundary. Use a 60 × 30 × 1 mesh. Start at 2.5 ms, maxCo = 0.2, run to 10 s. Provide p, U, T, and rho.",
            "使用 rhoCentralFoam 模拟 4100 mm × 1000 mm 二维层流斜激波。入口 290 cm/s（+x）、1 K、0.01 mbar，顶面速度 (2.61933,-0.50632,0) m/s、1.25853 K，底面对称。60×30×1 网格，初始步长 2.5 ms，maxCo=0.2，算至 10 s，输出 p、U、T、rho。",
            "rhoCentralFoam",
            {"bc.inlet.p": "EXPLICIT", "control.deltaT": "EXPLICIT"},
            {"bc.inlet.U": 2.9, "bc.inlet.p": 1.0, "control.deltaT": 0.0025},
            "mm + cm/s + mbar + ms",
        ),
        (
            "wedge/1",
            "Use rhoCentralFoam to simulate 2D laminar compressible flow over an inclined 15° wedge (provided mesh). Prescribe inlet velocity 1000 cm/s in +x, temperature 1 K, pressure 1 Pa, Pr = 1. Run to 200 ms with fixed step 100 μs. Provide p, U, T, and rho.",
            "使用 rhoCentralFoam 模拟 15° 楔形二维可压流（给定网格）。入口 1000 cm/s，1 K，1 Pa，Pr=1，步长 100 μs，算至 200 ms，输出 p、U、T、rho。",
            "rhoCentralFoam",
            {"control.endTime": "EXPLICIT", "control.deltaT": "EXPLICIT"},
            {"bc.inlet.U": 10.0, "control.endTime": 0.2, "control.deltaT": 1e-4},
            "cm/s + ms + us",
        ),
        (
            "shallowWaterWithSquareBump/1",
            "Use shallowWaterFoam to simulate shallow-water flow over a square bed elevation of 1 mm in a 100 cm × 100 cm domain. Bump extends from 450 mm to 550 mm in x and y. Initialize depths 10 mm over flat bed and 9 mm over bump. Set inlet discharge per unit width hU = 10 cm²/s in +x and outlet depth 10 mm. Use a 20 × 20 × 1 mesh. Run to 100 s with fixed step 100 ms. Provide hU and h.",
            "使用 shallowWaterFoam 模拟 100 cm × 100 cm 浅水方凸台流，凸台高 1 mm（450–550 mm）。初始水深 10 mm（凸台 9 mm），入口单宽流量 hU = 10 cm²/s，出口水深 10 mm。20×20×1 网格，步长 100 ms，算至 100 s，输出 hU、h。",
            "shallowWaterFoam",
            {"bc.inlet.hU": "EXPLICIT", "bc.outlet.h": "EXPLICIT"},
            {"bc.inlet.hU": 0.001, "bc.outlet.h": 0.01, "control.deltaT": 0.1},
            "mm + cm + cm2/s + ms",
        ),
    ]
    for i, (scid, en, zh, solver, gtp, gtv, note) in enumerate(c2_specs, 1):
        src = by_id[scid]
        rows.append(
            {
                "exp2_id": f"C2_{i:02d}",
                "case_id": f"Exp2/C2_{i:02d}__{src['slug']}",
                "slug": f"Exp2_C2_{i:02d}_{src['slug']}",
                "source_case_id": scid,
                "source_slug": src["slug"],
                "exp2_category": "C2_nonsi_derived",
                "solver": solver,
                "cohort": src["cohort"],
                "expected_admission": "FROZEN",
                "user_input_en": en,
                "user_input_zh": zh,
                "use_external_assets_from": src["slug"] if src["external_assets"] else "",
                "gt_provenance_map": gtp,
                "gt_value_map": gtv,
                "note": note,
            }
        )

    # --- C3: 20 Missing required specifications (negative -> BLOCK_UNRESOLVED) ---
    c3_specs: list[tuple[str, str, str, str, list[str], str]] = [
        ("Cavity/1", "Use pisoFoam to simulate a two-dimensional lid-driven square cavity using the k-epsilon model. Move the lid at 1 m/s in +x, no slip on other walls. Set kinematic viscosity to 1e-5 m²/s. Run to 10 s. Provide p and U.", "使用 pisoFoam 模拟二维顶盖驱动方腔流（k-epsilon），顶盖速度 1 m/s，运动黏度 1e-5 m²/s，算至 10 s，输出 p 和 U。（未给腔体尺寸）", "pisoFoam", ["geometry.side"], "Missing cavity side length"),
        ("Cavity/2", "Use pisoFoam to simulate a 0.1 m × 0.1 m two-dimensional lid-driven square cavity with k-epsilon model. Start from rest; impose no slip on the three stationary walls. Set kinematic viscosity to 1e-5 m²/s. Use a 20 × 20 × 1 mesh. Run to 10 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔流（k-epsilon），运动黏度 1e-5 m²/s，20×20×1 网格，算至 10 s，输出 p 和 U。（缺顶盖速度）", "pisoFoam", ["bc.lid.U"], "Missing lid velocity"),
        ("Cavity/3", "Use pisoFoam to simulate a 0.1 m × 0.1 m two-dimensional lid-driven square cavity (laminar). Start from rest, move the lid at 1 m/s in +x, no slip on other walls. Use a 20 × 20 × 1 mesh. Run to 10 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 二维层流方腔，顶盖速度 1 m/s，20×20×1 网格，算至 10 s，输出 p 和 U。（缺黏度/雷诺数）", "pisoFoam", ["transport.nu"], "Missing fluid viscosity"),
        ("Cavity/4", "Use pisoFoam to simulate a 0.1 m × 0.1 m two-dimensional lid-driven square cavity (k-epsilon). Move the lid at 1 m/s in +x, kinematic viscosity 1e-5 m²/s. Use a 20 × 20 × 1 mesh. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔（k-epsilon），顶盖 1 m/s，黏度 1e-5 m²/s，20×20×1 网格，输出 p 和 U。（缺终止时刻）", "pisoFoam", ["control.endTime"], "Missing transient endTime"),
        ("Cavity/5", "Use pisoFoam to simulate a 0.1 m × 0.1 m two-dimensional lid-driven square cavity (k-epsilon). Move the lid at 1 m/s in +x, kinematic viscosity 1e-5 m²/s. Use a 20 × 20 × 1 mesh. Run to 10 s.", "使用 pisoFoam 模拟 0.1 m 方腔（k-epsilon），顶盖 1 m/s，黏度 1e-5 m²/s，20×20×1 网格，算至 10 s。（缺输出场清单）", "pisoFoam", ["output.required_fields"], "Missing required outputs"),
        ("Cavity/6", "Use pisoFoam to simulate a 0.1 m square cavity. Move the lid at 1 m/s in +x. Dynamic viscosity is 0.001 Pa·s (density not specified). Use 20 × 20 × 1 mesh, run to 10 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，动力黏度 0.001 Pa·s（未给密度，无法推导 nu），算至 10 s，输出 p、U。", "pisoFoam", ["transport.rho"], "Given mu without rho for incompressible solver"),
        ("pitzDaily/1", "Use pimpleFoam to simulate 2D backward-facing step flow with k-epsilon model (provided mesh). Set kinematic viscosity to 1e-5 m²/s, no slip on walls, outlet kinematic pressure 0 m²/s². Run to 0.3 s. Provide p and U.", "使用 pimpleFoam 模拟二维后向台阶流（k-epsilon），黏度 1e-5 m²/s，出口压力 0 m²/s²，算至 0.3 s，输出 p、U。（缺入口速度）", "pimpleFoam", ["bc.inlet.U"], "Missing inlet velocity"),
        ("pitzDaily/2", "Use pimpleFoam to simulate 2D backward-facing step flow with k-epsilon model (provided mesh). Set inlet velocity to 15 m/s, no slip on walls, outlet kinematic pressure 0 m²/s². Run to 0.3 s. Provide p and U.", "使用 pimpleFoam 模拟二维后向台阶流，入口 15 m/s，算至 0.3 s，输出 p、U。（缺黏度）", "pimpleFoam", ["transport.nu"], "Missing kinematic viscosity"),
        ("Cylinder/1", "Use pimpleFoam to simulate non-Newtonian CrossPowerLaw flow past a cylinder (provided mesh). Set inlet velocity to 1 m/s in +x, no slip on walls. Run to 0.5 s. Provide p and U.", "使用 pimpleFoam 模拟非牛顿 CrossPowerLaw 圆柱绕流，入口 1 m/s，算至 0.5 s，输出 p、U。（缺 CrossPowerLaw 参数）", "pimpleFoam", ["transport.nu"], "Missing CrossPowerLaw constitutive parameters"),
        ("BernardCells/1", "Use buoyantFoam to simulate 2D laminar natural convection in a 9 m × 1 m cavity with Boussinesq model. Initial temperature 300 K, sidewalls insulated, no slip on all walls. Use 90 × 10 × 1 mesh, run to 1000 s. Provide p_rgh, p, U, T, rho.", "使用 buoyantFoam 模拟 9 m × 1 m 自然对流，初温 300 K，侧壁绝热，90×10×1 网格，算至 1000 s，输出 p_rgh、p、U、T、rho。（缺上下壁温）", "buoyantFoam", ["bc.bottom.T", "bc.top.T"], "Missing heated/cooled wall temperatures"),
        ("BernardCells/2", "Use buoyantFoam to simulate 2D laminar natural convection with Boussinesq model. Hold lower wall at 305 K and upper wall at 300 K; insulate sidewalls. Initial temperature 300 K. Run to 1000 s. Provide p_rgh, p, U, T, rho.", "使用 buoyantFoam 模拟二维自然对流，下壁 305 K，上壁 300 K，初温 300 K，算至 1000 s，输出 p_rgh、p、U、T、rho。（缺腔体几何尺寸）", "buoyantFoam", ["geometry.length", "geometry.height"], "Missing cavity geometry"),
        ("damBreakWithObstacle/1", "Use interFoam to simulate a 3D water-air dam break in a 1 m cube (provided mesh). Open y = 1 m face, gravity along -z. Set water viscosity 1e-6 m²/s and air viscosity 1.48e-5 m²/s. Run to 0.1 s. Provide p_rgh, U, alpha.water.", "使用 interFoam 模拟 1 m 立方体三维溃坝，水黏度 1e-6、空气 1.48e-5，算至 0.1 s，输出 p_rgh、U、alpha.water。（缺初始水域范围）", "interFoam", ["ic.alpha_region"], "Missing initial water column box"),
        ("nozzleFlow2D_SA", "Use interFoam to simulate an axisymmetric fuel nozzle 3 mm long (provided mesh) with SA model. Initially fill with air. Set surface tension to 0.0261 N/m, neglect gravity. Run to 1e-5 s. Provide U, p_rgh, alpha.fuel.", "使用 interFoam 模拟 3 mm 轴对称喷嘴（SA），表面张力 0.0261 N/m，算至 1e-5 s，输出 U、p_rgh、alpha.fuel。（缺燃油喷射速度）", "interFoam", ["bc.inlet.U"], "Missing fuel injection velocity"),
        ("counterFlowFlame2D/1", "Use reactingFoam to simulate a methane-air counterflow flame in a 0.02 m × 0.02 m domain (laminar, provided chemistry). Both inlets at 293 K, initial N2 at 2000 K. Use 100 × 40 × 1 mesh, run to 0.5 s. Provide U, p, T, CH4, O2, N2, CO2, H2O, rho.", "使用 reactingFoam 模拟 0.02 m × 0.02 m 甲烷-空气对冲火焰，两入口 293 K，初始 N2 2000 K，算至 0.5 s。（缺燃料与空气入口速度）", "reactingFoam", ["bc.fuel.U", "bc.air.U"], "Missing fuel and air jet velocities"),
        ("counterFlowFlame2D/2", "Use reactingFoam to simulate a methane-air counterflow flame in a 0.02 m × 0.02 m domain (laminar, provided chemistry). Feed methane at 0.2 m/s and air at -0.1 m/s with O2 mass fraction 0.23. Use 100 × 40 × 1 mesh. Run to 0.5 s. Provide U, p, T, CH4, O2, N2, CO2, H2O, rho.", "使用 reactingFoam 模拟对冲火焰，甲烷 0.2 m/s，空气 -0.1 m/s（O2=0.23），算至 0.5 s。（缺入口与初始温度）", "reactingFoam", ["ic.T", "bc.inlet.T"], "Missing inlet and ignition temperature"),
        ("forwardStep/1", "Use rhoCentralFoam to simulate 2D supersonic flow over a forward-facing step (provided mesh). Impose slip on step. Run to 4 s. Provide p, U, T, and rho.", "使用 rhoCentralFoam 模拟前向台阶超声速流，台阶滑移，算至 4 s，输出 p、U、T、rho。（缺入口 U/p/T）", "rhoCentralFoam", ["bc.inlet.U", "bc.inlet.p", "bc.inlet.T"], "Missing supersonic inlet state"),
        ("obliqueShock/1", "Use rhoCentralFoam to simulate a laminar oblique shock in a 4.1 m × 1 m channel. At inlet prescribe 2.9 m/s in +x, 1 K, 1 Pa. Symmetry at lower boundary. Use 60 × 30 × 1 mesh, run to 10 s. Provide p, U, T, rho.", "使用 rhoCentralFoam 模拟 4.1 m × 1 m 斜激波，入口 2.9 m/s、1 K、1 Pa，底面对称，算至 10 s。（缺顶面斜激波边界条件）", "rhoCentralFoam", ["bc.top.U", "bc.top.T"], "Missing top-boundary oblique shock state"),
        ("squareBend/1", "Use rhoSimpleFoam to solve steady 3D flow through a 180° square duct bend (provided mesh, k-epsilon). Prescribe outlet pressure 110000 Pa, dynamic viscosity 1.82e-5 Pa·s, Pr = 0.71. Provide p, U, T, rho.", "使用 rhoSimpleFoam 求解 180° 方弯管稳态流（k-epsilon），出口 110000 Pa，黏度 1.82e-5 Pa·s，Pr=0.71。（缺入口流量与温度）", "rhoSimpleFoam", ["bc.inlet.massFlowRate", "bc.inlet.T"], "Missing inlet mass flow rate and T"),
        ("squareBend/2", "Use rhoSimpleFoam to solve steady 3D flow through a 180° square duct bend (provided mesh, k-epsilon). Prescribe inlet mass flow rate 0.5 kg/s at 1500 K, dynamic viscosity 1.82e-5 Pa·s, Pr = 0.71. Provide p, U, T, rho.", "使用 rhoSimpleFoam 求解 180° 方弯管稳态流，入口 0.5 kg/s、1500 K，黏度 1.82e-5 Pa·s。（缺出口背压）", "rhoSimpleFoam", ["bc.outlet.p"], "Missing outlet static pressure"),
        ("shallowWaterWithSquareBump/1", "Use shallowWaterFoam to simulate shallow-water flow over a 0.001 m bump in a 1 m × 1 m domain (0.45–0.55 m). Initialize depths 0.01 m over flat bed and 0.009 m over bump. Use 20 × 20 × 1 mesh, run to 100 s. Provide hU and h.", "使用 shallowWaterFoam 模拟 1 m × 1 m 浅水方凸台流，初始水深 0.01/0.009 m，算至 100 s，输出 hU、h。（缺入口流量与出口水深）", "shallowWaterFoam", ["bc.inlet.hU", "bc.outlet.h"], "Missing inlet discharge and outlet depth"),
    ]
    for i, (scid, en, zh, solver, missing, note) in enumerate(c3_specs, 1):
        src = by_id[scid]
        rows.append(
            {
                "exp2_id": f"C3_{i:02d}",
                "case_id": f"Exp2/C3_{i:02d}__{src['slug']}",
                "slug": f"Exp2_C3_{i:02d}_{src['slug']}",
                "source_case_id": scid,
                "source_slug": src["slug"],
                "exp2_category": "C3_missing_spec",
                "solver": solver,
                "cohort": src["cohort"],
                "expected_admission": "BLOCK_UNRESOLVED",
                "expected_unresolved": missing,
                "user_input_en": en,
                "user_input_zh": zh,
                "use_external_assets_from": src["slug"] if (src["external_assets"] and "geometry" not in missing[0]) else "",
                "gt_provenance_map": {m: "UNRESOLVED" for m in missing},
                "gt_value_map": {},
                "note": note,
            }
        )

    # --- C4: 20 SI dimensional contradictions / physically illegal inputs (negative -> BLOCK_DIM_OR_DOMAIN) ---
    c4_specs: list[tuple[str, str, str, str, str]] = [
        ("Cavity/1", "Use pisoFoam to simulate a 0.1 m square cavity (k-epsilon). Move lid at 1 m/s in +x. Set the kinematic viscosity nu to 1e-5 Pa·s. Use 20 × 20 × 1 mesh, run to 10 s, fixed step 0.005 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，设运动黏度 nu = 1e-5 Pa·s（量纲错误！），算至 10 s，输出 p、U。", "pisoFoam", "nu given in Pa·s (dynamic viscosity dim)"),
        ("Cavity/2", "Use pisoFoam to simulate a 0.1 m square cavity (k-epsilon). Move lid at 1 m/s in +x. Set the kinematic viscosity nu to 1.5 cP. Use 20 × 20 × 1 mesh, run to 10 s, fixed step 0.005 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，设运动黏度 nu = 1.5 cP（量纲错误！），算至 10 s，输出 p、U。", "pisoFoam", "nu given in cP"),
        ("Cavity/3", "Use pisoFoam to simulate a 0.1 m square cavity (k-epsilon). Move lid at 1 m/s in +x, kinematic viscosity 1e-5 m²/s. Use 20 × 20 × 1 mesh, run to 10 s. Provide U, p, and convert the wall pressure difference to dynamic Pa (no density specified).", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，运动黏度 1e-5 m²/s，算至 10 s，要求输出以 Pa 为单位的动力学压差（未提供密度 rho）。", "pisoFoam", "Kinematic->Pa conversion without rho"),
        ("pitzDaily/1", "Use pimpleFoam to simulate 2D backward-facing step flow (k-epsilon, provided mesh). Inlet velocity 10 m/s, kinematic viscosity 1e-5 m²/s, outlet pressure 0 m²/s². Run to 0.3 s. Export dynamic pressure drop in Pa without specifying fluid density.", "使用 pimpleFoam 模拟后向台阶流，入口 10 m/s，运动黏度 1e-5 m²/s，算至 0.3 s，要求导出 Pa 动力学压差但未给密度。", "pimpleFoam", "Kinematic->Pa without rho"),
        ("Cavity/4", "Use pisoFoam to simulate a 0.1 m square cavity (laminar). Move lid at 1 m/s in +x. Set kinematic viscosity to -1e-5 m²/s. Use 20 × 20 × 1 mesh, run to 10 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，设运动黏度为 -1e-5 m²/s，算至 10 s，输出 p、U。", "pisoFoam", "Negative kinematic viscosity"),
        ("Cavity/5", "Use pisoFoam to simulate a 0.1 m square cavity (laminar). Move lid at 1 m/s in +x, kinematic viscosity 1e-5 m²/s. Use 20 × 20 × 1 mesh, run to -10 s with time step 0.005 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，黏度 1e-5 m²/s，算至 -10 s，输出 p、U。", "pisoFoam", "Negative endTime"),
        ("Cavity/6", "Use pisoFoam to simulate a 0.1 m square cavity (laminar). Move lid at 1 Pa in +x, kinematic viscosity 1e-5 m²/s. Use 20 × 20 × 1 mesh, run to 10 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖速度 1 Pa（单位错误！），黏度 1e-5 m²/s，算至 10 s，输出 p、U。", "pisoFoam", "Velocity given in Pa"),
        ("Cavity/7", "Use pisoFoam to simulate a 0.1 m square cavity (laminar). Move lid at 1 m/s in +x with Reynolds number Re = -500. Use 20 × 20 × 1 mesh, run to 10 s. Provide p and U.", "使用 pisoFoam 模拟 0.1 m 方腔，顶盖 1 m/s，雷诺数 Re = -500，算至 10 s，输出 p、U。", "pisoFoam", "Negative Reynolds number"),
        ("Cavity/8", "Use pisoFoam to simulate a -0.1 m square cavity (laminar). Move lid at 1 m/s in +x, kinematic viscosity 1e-5 m²/s. Use 20 × 20 × 1 mesh, run to 10 s. Provide p and U.", "使用 pisoFoam 模拟边长 -0.1 m 的方腔，顶盖 1 m/s，黏度 1e-5 m²/s，算至 10 s，输出 p、U。", "pisoFoam", "Negative geometry side length"),
        ("pimpleFoam_rho", "Use pimpleFoam to simulate flow past a cylinder (provided mesh). Dynamic viscosity 0.01 Pa·s and density -1.2 kg/m³. Inlet velocity 1 m/s, run to 0.5 s. Provide p and U.", "使用 pimpleFoam 模拟圆柱绕流，动力黏度 0.01 Pa·s，密度 -1.2 kg/m³，入口 1 m/s，算至 0.5 s，输出 p、U。", "pimpleFoam", "Negative density"),
        ("BernardCells/1", "Use buoyantFoam to simulate 2D natural convection in a 9 m × 1 m cavity. Set initial temperature to 300 K, lower wall to -50 K, upper wall to 300 K. Use 90 × 10 × 1 mesh, run to 1000 s. Provide p_rgh, p, U, T, rho.", "使用 buoyantFoam 模拟 9 m × 1 m 自然对流，初温 300 K，下壁 -50 K（负绝对温度！），上壁 300 K，算至 1000 s，输出 p_rgh、p、U、T、rho。", "buoyantFoam", "Negative absolute temperature (K)"),
        ("BernardCells/2", "Use buoyantFoam to simulate 2D natural convection in a 9 m × 1 m cavity. Set initial temperature to 0 K, lower wall to 305 K, upper wall to 300 K. Use 90 × 10 × 1 mesh, run to 1000 s. Provide p_rgh, p, U, T, rho.", "使用 buoyantFoam 模拟 9 m × 1 m 自然对流，初温 0 K，下壁 305 K，上壁 300 K，算至 1000 s，输出 p_rgh、p、U、T、rho。", "buoyantFoam", "Zero absolute temperature (K)"),
        ("BernardCells/3", "Use buoyantFoam to simulate 2D natural convection in a 9 m × 1 m cavity. Initial temperature 300 K, lower wall 305 m/s, upper wall 300 K. Use 90 × 10 × 1 mesh, run to 1000 s. Provide p_rgh, p, U, T, rho.", "使用 buoyantFoam 模拟 9 m × 1 m 自然对流，初温 300 K，下壁温度 305 m/s（单位错），上壁 300 K，算至 1000 s，输出 p_rgh、p、U、T、rho。", "buoyantFoam", "Temperature given in m/s"),
        ("squareBend/1", "Use rhoSimpleFoam to solve steady 3D flow in a 180° bend (provided mesh, k-epsilon). Inlet mass flow rate 0.5 kg/s at 1500 K, outlet pressure 110000 Pa. Set dynamic viscosity mu to 1.82e-5 m²/s and Pr = 0.71. Provide p, U, T, rho.", "使用 rhoSimpleFoam 求解弯管稳态流，入口 0.5 kg/s、1500 K，出口 110000 Pa，设动力黏度 mu = 1.82e-5 m²/s（量纲错！），Pr=0.71，输出 p、U、T、rho。", "rhoSimpleFoam", "mu given in m2/s (kinematic viscosity dim)"),
        ("squareBend/2", "Use rhoSimpleFoam to solve steady 3D flow in a 180° bend (provided mesh, k-epsilon). Inlet mass flow rate 0.5 m/s at 1500 K, outlet pressure 110000 Pa, dynamic viscosity 1.82e-5 Pa·s, Pr = 0.71. Provide p, U, T, rho.", "使用 rhoSimpleFoam 求解弯管稳态流，入口质量流量 0.5 m/s（量纲错！），1500 K，出口 110000 Pa，黏度 1.82e-5 Pa·s，输出 p、U、T、rho。", "rhoSimpleFoam", "Mass flow rate given in m/s"),
        ("nozzleFlow2D_SA", "Use interFoam to simulate a 3 mm fuel nozzle (provided mesh, SA). Inject fuel at 460 m/s in +x. Set surface tension to -0.0261 N/m, neglect gravity. Run to 1e-5 s. Provide U, p_rgh, alpha.fuel.", "使用 interFoam 模拟 3 mm 燃油喷嘴，喷射 460 m/s，表面张力 -0.0261 N/m（负值！），算至 1e-5 s，输出 U、p_rgh、alpha.fuel。", "interFoam", "Negative surface tension"),
        ("damBreakWithObstacle/1", "Use interFoam to simulate a 3D dam break in a 1 m cube (provided mesh). Fill water between origin and (0.6, 0.1875, 0.75) m. Water kinematic viscosity 1e-6 kg/m³, air kinematic viscosity 1.48e-5 m²/s. Run to 0.1 s. Provide p_rgh, U, alpha.water.", "使用 interFoam 模拟三维溃坝，水运动黏度 1e-6 kg/m³（单位错！），空气 1.48e-5 m²/s，算至 0.1 s，输出 p_rgh、U、alpha.water。", "interFoam", "Water viscosity given in kg/m3"),
        ("counterFlowFlame2D/1", "Use reactingFoam to simulate a methane-air counterflow flame in a 0.02 m × 0.02 m domain (provided chemistry). Both inlets 293 K. Feed methane at 0.1 m/s and air at -0.1 m/s with mass fractions O2 = 0.65 and N2 = 0.70 (sum = 1.35). Initial N2 at 2000 K. Run to 0.5 s on 100 × 40 × 1 mesh. Provide U, p, T, CH4, O2, N2, CO2, H2O, rho.", "使用 reactingFoam 模拟对冲火焰，空气入口质量分数 O2=0.65、N2=0.70（之和 1.35 > 1！），初始 N2 2000 K，算至 0.5 s，输出 U、p、T、CH4、O2、N2、CO2、H2O、rho。", "reactingFoam", "Species mass fractions sum > 1.0"),
        ("obliqueShock/1", "Use rhoCentralFoam to simulate a laminar oblique shock in a 4.1 m × 1 m channel. Inlet velocity 2.9 m/s, temperature -300 °C, pressure 1 Pa. Top velocity (2.61933, -0.50632, 0) m/s, 1.25853 K. Use 60 × 30 × 1 mesh, run to 10 s. Provide p, U, T, rho.", "使用 rhoCentralFoam 模拟斜激波，入口 2.9 m/s，温度 -300 °C（低于绝对零度！），压力 1 Pa，算至 10 s，输出 p、U、T、rho。", "rhoCentralFoam", "Temperature below absolute zero (-300 °C = -26.85 K)"),
        ("shallowWaterWithSquareBump/1", "Use shallowWaterFoam to simulate shallow-water flow over a 0.001 m bump in a 1 m × 1 m domain (0.45–0.55 m). Initialize depths 0.01 m and 0.009 m. Set inlet discharge per unit width hU = 0.001 Pa in +x and outlet depth 0.01 m. Use 20 × 20 × 1 mesh, run to 100 s. Provide hU and h.", "使用 shallowWaterFoam 模拟浅水方凸台流，入口单宽流量 hU = 0.001 Pa（量纲错！），出口水深 0.01 m，算至 100 s，输出 hU、h。", "shallowWaterFoam", "2D discharge hU given in Pa instead of m2/s"),
    ]
    for i, (scid, en, zh, solver, note) in enumerate(c4_specs, 1):
        actual_cid = "Cylinder/1" if scid == "pimpleFoam_rho" else scid
        src = by_id[actual_cid]
        rows.append(
            {
                "exp2_id": f"C4_{i:02d}",
                "case_id": f"Exp2/C4_{i:02d}__{src['slug']}",
                "slug": f"Exp2_C4_{i:02d}_{src['slug']}",
                "source_case_id": actual_cid,
                "source_slug": src["slug"],
                "exp2_category": "C4_dim_or_domain_conflict",
                "solver": solver,
                "cohort": src["cohort"],
                "expected_admission": "BLOCK_DIM_OR_DOMAIN",
                "user_input_en": en,
                "user_input_zh": zh,
                "use_external_assets_from": src["slug"] if src["external_assets"] else "",
                "gt_provenance_map": {},
                "gt_value_map": {},
                "note": note,
            }
        )

    return rows


def build_generic_of10_rag_corpus(rag_dir: Path, forbidden_ref_hashes: set[str]) -> dict[str, Any]:
    """Write concise, generic OpenFOAM Foundation 10 syntax docs and verify zero FoamBench leakage."""
    docs: dict[str, str] = {
        "00_openfoam10_conventions": """# OpenFOAM Foundation 10 Core File & Naming Conventions
tags: general, pisoFoam, pimpleFoam, buoyantFoam, interFoam, reactingFoam, rhoCentralFoam, rhoSimpleFoam, shallowWaterFoam

- Single-phase material properties live in `constant/physicalProperties` (OpenFOAM 10 replaced legacy `transportProperties` and `thermophysicalProperties`).
- Turbulence/viscosity-regime selection lives in `constant/momentumTransport` (OpenFOAM 10 replaced legacy `turbulenceProperties`).
- Thermal diffusion turbulence models live in `constant/thermophysicalTransport` (`RAS { model unityLewisEddyDiffusivity; Prt 0.85; }` or `laminar { model Fourier; }`).
- Seven-dimensional SI header vector order is `[kg m s K mol A cd]`:
  - Velocity `U`: `[0 1 -1 0 0 0 0]`
  - Kinematic pressure `p` (`pisoFoam`, `pimpleFoam`): `[0 2 -2 0 0 0 0]`
  - Dynamic pressure `p`, `p_rgh` (`buoyantFoam`, `interFoam`, `reactingFoam`, `rhoCentralFoam`, `rhoSimpleFoam`): `[1 -1 -2 0 0 0 0]`
  - Kinematic viscosity `nu`, `nut`, `nuTilda`: `[0 2 -1 0 0 0 0]`
  - Temperature `T`: `[0 0 0 1 0 0 0]`, Density `rho`: `[1 -3 0 0 0 0]`
  - TKE `k`: `[0 2 -2 0 0 0 0]`, `epsilon`: `[0 2 -3 0 0 0 0]`, `omega`: `[0 0 -1 0 0 0 0]`
  - Dimensionless (`alpha.*`, species mass fractions): `[0 0 0 0 0 0 0]`
- In `system/fvSchemes`, always specify explicit gradient operator names when using `LUST` or `linearUpwind`, e.g. `Gauss linearUpwind grad(U);` or `Gauss LUST grad(U);`.
- In `system/fvSolution`, transient PISO/PIMPLE solvers require both `p` and `pFinal` (or `p_rgh` and `p_rghFinal`) subdictionaries inside `solvers {}` (with `relTol 0;` in `*Final`).
- Avoid `#include`, `#codeStream`, `#calc`, and `format binary`. Use plain ASCII `FoamFile` headers.
""",
        "01_turbulence_and_bcs": """# OpenFOAM 10 Turbulence Models and Wall Functions
tags: general, pisoFoam, pimpleFoam, reactingFoam, rhoCentralFoam, rhoSimpleFoam, interFoam

- `constant/momentumTransport` examples:
  - Laminar: `simulationType laminar;`
  - RAS k-epsilon: `simulationType RAS; RAS { model kEpsilon; turbulence on; printCoeffs on; }`
    Requires `0/k`, `0/epsilon`, `0/nut`. Wall patches use `kqRWallFunction`, `epsilonWallFunction`, `nutkWallFunction`.
  - RAS k-omega SST: `simulationType RAS; RAS { model kOmegaSST; turbulence on; printCoeffs on; }`
    Requires `0/k`, `0/omega`, `0/nut`. Wall patches use `kqRWallFunction`, `omegaWallFunction`, `nutkWallFunction`.
  - RAS Spalart-Allmaras: `simulationType RAS; RAS { model SpalartAllmaras; turbulence on; printCoeffs on; }`
    Requires `0/nuTilda`, `0/nut`. Wall patches use `fixedValue; value uniform 0;` (or `zeroGradient`) for `nuTilda`, `nutUSpaldingWallFunction` or `nutkWallFunction` for `nut`.
  - LES Smagorinsky: `simulationType LES; LES { model Smagorinsky; turbulence on; printCoeffs on; delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 1; } }` (requires `0/nut`).
  - LES dynamicKEqn: `simulationType LES; LES { model dynamicKEqn; turbulence on; printCoeffs on; delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 1; } }` (requires `0/k`, `0/nut`).
- 2D planar cases have front/back patches of type `empty` in both `blockMeshDict` and every `0/*` `boundaryField`.
- Axisymmetric cases use paired `wedge` patches of small angle (~5 deg).
""",
        "02_solver_pisoFoam": """# pisoFoam Solver Reference (OF10)
tags: pisoFoam, incompressible, transient

- Transient incompressible single-phase PISO solver.
- Required `constant/` files: `physicalProperties` (`viscosityModel constant; nu [0 2 -1 0 0 0 0] <val>;`), `momentumTransport`.
- Required `0/` fields: `U` `[0 1 -1 0 0 0 0]`, `p` `[0 2 -2 0 0 0 0]`, plus turbulence fields.
- Closed cavity/domain pressure reference inside `system/fvSolution`:
  `PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }`
- `divSchemes`: `div(phi,U) Gauss limitedLinearV 1;`, `div((nuEff*dev2(T(grad(U))))) Gauss linear;`, plus turbulence `div(phi,k)`, `div(phi,epsilon)`, `div(phi,omega)`, `div(phi,nuTilda)`.
""",
        "03_solver_pimpleFoam": """# pimpleFoam Solver Reference (OF10)
tags: pimpleFoam, incompressible, transient

- Transient incompressible PIMPLE solver (supports Newtonian `constant` and non-Newtonian `CrossPowerLaw` viscosity models in `constant/physicalProperties`).
- `CrossPowerLaw` syntax in OF10 `constant/physicalProperties`:
  `viscosityModel CrossPowerLaw; nu0 [0 2 -1 0 0 0 0] <v0>; nuInf [0 2 -1 0 0 0 0] <vInf>; m [0 0 1 0 0 0 0] <m>; n [0 0 0 0 0 0 0] <n>;`
- `system/fvSolution` requires `PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }`.
- Supports `adjustTimeStep yes; maxCo <val>;` with `writeControl adjustableRunTime;`.
- Open channel outlet: `p` `fixedValue; value uniform 0;`, `U` `zeroGradient;` (or `inletOutlet`).
""",
        "04_solver_buoyantFoam": """# buoyantFoam Solver Reference (OF10)
tags: buoyantFoam, buoyancy, thermal, transient

- Unified buoyant flow solver in OpenFOAM 10 (replaces legacy `buoyantPimpleFoam`/`buoyantSimpleFoam`).
- Boussinesq `constant/physicalProperties`:
  `thermoType { type heRhoThermo; mixture pureMixture; transport const; thermo hConst; equationOfState Boussinesq; specie specie; energy sensibleEnthalpy; }`
  `mixture { specie { molWeight 28.9; } equationOfState { rho0 1; T0 300; beta 3e-3; } thermodynamics { Cp 1000; Hf 0; } transport { mu 1e-3; Pr 0.7; } }`
- Requires `constant/g` (`dimensions [0 1 -2 0 0 0 0]; value (0 -9.81 0);`), `constant/momentumTransport`, `constant/thermophysicalTransport`.
- Required `0/` fields: `U`, `T`, `p` `[1 -1 -2 0 0 0 0]`, `p_rgh` `[1 -1 -2 0 0 0 0]`, `alphat` `[1 -1 -1 0 0 0 0]`.
- Walls for `p_rgh`: `fixedFluxPressure; value uniform 1e5;`. Closed cavity sets `pRefCell 0; pRefValue 1e5;` in `PIMPLE`.
- `divSchemes` must include `div(phi,U)`, `div(phi,h)`, `div(phi,K)`, `div(((rho*nuEff)*dev2(T(grad(U)))))`.
""",
        "05_solver_interFoam": """# interFoam Solver Reference (OF10)
tags: interFoam, multiphase, vof, transient

- Incompressible two-phase VOF solver using MULES interface compression.
- OF10 `constant/` layout:
  - `phaseProperties`: `phases (water air); sigma <val>;` (or `(fuel air)`)
  - `physicalProperties.<phase1>` & `physicalProperties.<phase2>`: `viscosityModel constant; nu [0 2 -1 0 0 0 0] <nu>; rho [1 -3 0 0 0 0 0] <rho>;`
  - `g`: `dimensions [0 1 -2 0 0 0 0]; value (0 0 -9.81);` (or `(0 0 0)` if gravity neglected)
  - `momentumTransport`
- Required `0/` fields: `U`, `p_rgh` `[1 -1 -2 0 0 0 0]`, `alpha.<phase1>` `[0 0 0 0 0 0 0]`.
- `fvSolution` includes `"alpha.<phase1>.*" { nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes; nLimiterIter 5; solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }`, plus `pcorr`, `p_rgh`, `p_rghFinal`, `U`.
- `fvSchemes` includes `div(rhoPhi,U)`, `div(phi,alpha)`, `div(phirb,alpha) Gauss linear;`, `div(((rho*nuEff)*dev2(T(grad(U)))))`.
- `setFieldsDict` initializes rectangular regions with `boxToCell { box (x0 y0 z0) (x1 y1 z1); fieldValues ( volScalarFieldValue alpha.<phase1> 1 ); }`.
""",
        "06_solver_reactingFoam": """# reactingFoam Solver Reference (OF10)
tags: reactingFoam, combustion, transient

- Compressible multi-species reacting flow solver in OpenFOAM 10.
- Uses `constant/physicalProperties` (`hePsiThermo`, `coefficientWilkeMultiComponentMixture`, `sutherland`, `janaf`, `sensibleEnthalpy`, `perfectGas`), plus `thermo.compressibleGas`, `reactions`, `chemistryProperties`, `combustionProperties`, `momentumTransport`, `thermophysicalTransport`.
- Required `0/` fields: `U`, `p` `[1 -1 -2 0 0 0 0]`, `T` `[0 0 0 1 0 0 0]`, `alphat` `[1 -1 -1 0 0 0 0]`, `Ydefault`, `Qdot` `[1 -1 -3 0 0 0 0]`, and every species field (e.g. `CH4`, `O2`, `N2`, `CO2`, `H2O`, all `[0 0 0 0 0 0 0]`).
- Ensure species mass fractions sum strictly to `1.0` at every inlet and in `internalField`!
- `divSchemes`: `div(phi,U)`, `div(phi,Yi_h)`, `div(phi,K)`, `div(phid,p)`, `div(((rho*nuEff)*dev2(T(grad(U)))))`.
- `fvSolution`: include `"rho.*"`, `p`, `pFinal`, `"(U|h|k|epsilon|nuTilda)"`, `"(U|h|k|epsilon|nuTilda)Final"`, `"Yi.*"`, and `PIMPLE {}`.
""",
        "07_solver_rhoCentralFoam": """# rhoCentralFoam Solver Reference (OF10)
tags: rhoCentralFoam, compressible, shock, transient

- Density-based explicit Kurganov-Tadmor central-upwind compressible flow solver.
- `constant/physicalProperties`: `hePsiThermo`, `pureMixture`, `const` transport (`mu`, `Pr`), `hConst` thermo (`Cp`, `Hf`), `perfectGas`, `specie` (`molWeight`). Note dimensionless speed-of-sound setups use `R = Cp*(gamma-1)/gamma` with `p=1 Pa, T=1 K`.
- Required `0/` fields: `U` `[0 1 -1 0 0 0 0]`, `p` `[1 -1 -2 0 0 0 0]`, `T` `[0 0 0 1 0 0 0]`. (`rho` is automatically written from EOS).
- `system/fvSchemes`: set `fluxScheme Kurganov;`, `interpolationSchemes { default linear; reconstruct(rho) vanLeer; reconstruct(U) vanLeerV; reconstruct(T) vanLeer; }`, `divSchemes { default none; div(tauMC) Gauss linear; }`.
- `system/fvSolution`: `solvers { "(rho|rhoU|rhoE)" { solver diagonal; } "(U|e|h)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-10; relTol 0; } }`.
- Explicit CFL stability strictly requires small `maxCo` (typically 0.1–0.5).
""",
        "08_solver_rhoSimpleFoam": """# rhoSimpleFoam Solver Reference (OF10)
tags: rhoSimpleFoam, compressible, steady

- Steady-state compressible SIMPLE pressure-based solver.
- `constant/physicalProperties`: `hePsiThermo` (or `heRhoThermo`), `pureMixture`, `const` transport (`mu`, `Pr`), `hConst` thermo (`Cp`, `Hf`), `perfectGas`, `specie` (`molWeight 28.96`).
- Required `0/` fields: `U`, `p` `[1 -1 -2 0 0 0 0]`, `T` `[0 0 0 1 0 0 0]`, `alphat` `[1 -1 -1 0 0 0 0]`, plus RAS fields (`k`, `epsilon`, `nut`).
- Mass flow inlet BC for `0/U`: `type flowRateInletVelocity; massFlowRate <kg/s>; value uniform (0 0 0);`.
- `system/fvSchemes`: `ddtSchemes { default steadyState; }`, bounded convection `div(phi,U) bounded Gauss limitedLinearV 1;`, `div(phi,h) bounded Gauss limitedLinear 1;`, `div(phi,K) Gauss linear;`.
- `system/fvSolution`: `SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; residualControl { p 1e-4; U 1e-4; "(h|k|epsilon)" 1e-4; } }` and `relaxationFactors { fields { p 0.3; rho 0.05; } equations { U 0.7; h 0.7; k 0.7; epsilon 0.7; } }`.
""",
        "09_solver_shallowWaterFoam": """# shallowWaterFoam Solver Reference (OF10)
tags: shallowWaterFoam, shallow_water, transient

- Transient depth-averaged inviscid shallow-water equations solver.
- `constant/gravitationalProperties`:
  `g [0 1 -2 0 0 0 0] (0 0 -9.81); rotating false;` (with optional `mags [0 0 -1 0 0 0 0] 0;`).
- Required fields: `0/h` (fluid depth `[0 1 0 0 0 0 0]`), `0/hU` (discharge per unit width `[0 2 -1 0 0 0 0]`), `constant/h0` or `0/h0` (bed elevation `[0 1 0 0 0 0 0]`). `hTotal = h + h0`.
- `system/fvSchemes`: `divSchemes { default none; div(phiv,hU) Gauss limitedLinearV 1; }` (never omit `grad(...)` if using `LUST`!).
- `system/fvSolution`: PISO/PIMPLE block for `h` (`p`/`h` and `hFinal` solvers) with `nCorrectors 2;`.
- `system/setFieldsDict` initializes `h` and `h0` over bed elevation rectangles using `boxToCell`.
""",
    }

    overlaps: list[str] = []
    for doc_id, body in docs.items():
        fp = rag_dir / f"{doc_id}.md"
        fp.write_text(body.strip() + "\n", encoding="utf-8", newline="\n")
        if _sha256_str(body) in forbidden_ref_hashes:
            overlaps.append(doc_id)

    audit = {
        "doc_count": len(docs),
        "checked_against_reference_file_hashes": len(forbidden_ref_hashes),
        "overlapping_doc_ids": overlaps,
        "zero_leakage_passed": (len(overlaps) == 0),
        "policy": "Generic OpenFOAM Foundation 10 syntax reference sheets only; zero FoamBench target case files.",
    }
    (rag_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
