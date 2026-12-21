"""Regression tests for DEFAULT geometric patch harmonization and gauge-aligned pressure fidelity."""

from pathlib import Path

import numpy as np

from psc_agent.config import ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.experiments.analyzer import summarize_exp1_batch
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.loops.l1_execution import stage2_contract_projection_check
from psc_agent.openfoam.field_io import MeshGeometry, compare_fields
from psc_agent.openfoam.patch_dsl import PatchOp, PatchProposal, validate_and_stage_patch


def _make_wedge_case(tmp_path: Path, *, mesh_top_type: str = "symmetryPlane", use_polymesh: bool = True) -> Path:
    cdir = tmp_path / "case"
    (cdir / "system").mkdir(parents=True)
    (cdir / "0").mkdir(parents=True)
    (cdir / "system" / "controlDict").write_text(
        "FoamFile { format ascii; class dictionary; object controlDict; }\n"
        "application rhoCentralFoam;\n"
        "startTime 0;\n"
        "endTime 0.2;\n"
        "deltaT 1e-4;\n",
        encoding="utf-8",
    )
    if use_polymesh:
        (cdir / "constant" / "polyMesh").mkdir(parents=True)
        (cdir / "constant" / "polyMesh" / "boundary").write_text(
            "FoamFile { format ascii; class polyBoundaryMesh; object boundary; }\n"
            "2\n(\n"
            "    inlet { type patch; nFaces 10; startFace 0; }\n"
            f"    top {{ type {mesh_top_type}; nFaces 20; startFace 10; }}\n"
            ")\n",
            encoding="utf-8",
        )
    else:
        (cdir / "system" / "blockMeshDict").write_text(
            "FoamFile { format ascii; class dictionary; object blockMeshDict; }\n"
            "boundary\n(\n"
            f"    top {{ type {mesh_top_type}; faces ( (0 1 2 3) ); }}\n"
            ");\n",
            encoding="utf-8",
        )
    (cdir / "0" / "T").write_text(
        "FoamFile { format ascii; class volScalarField; object T; }\n"
        "dimensions [0 0 0 1 0 0 0];\n"
        "internalField uniform 1;\n"
        "boundaryField\n{\n"
        "    top { type zeroGradient; value uniform 1; }\n"
        "}\n",
        encoding="utf-8",
    )
    return cdir


def _make_contract(provenance: str):
    draft = {
        "solver": "rhoCentralFoam",
        "time_regime": "transient_adaptive",
        "end_time": 0.2,
        "required_fields": ["T"],
        "fields": [
            {
                "field_path": "bc.top.T.type",
                "category": "P_physics",
                "provenance": provenance,
                "value": "zeroGradient",
                "raw_value_str": "zeroGradient" if provenance == "EXPLICIT" else "",
                "foam_file": "0/T",
                "foam_key_path": "boundaryField.top.type",
            },
            {
                "field_path": "bc.top.T.value",
                "category": "P_physics",
                "provenance": provenance,
                "value": 1.0,
                "raw_value_str": "1 K" if provenance == "EXPLICIT" else "",
                "raw_unit": "K" if provenance == "EXPLICIT" else "",
                "foam_file": "0/T",
                "foam_key_path": "boundaryField.top.value",
            },
        ],
    }
    res = compile_contract_from_draft(
        case_id="wedge/2",
        track="A1_full_spec",
        user_prompt="Supersonic wedge flow with top zeroGradient 1 K." if provenance == "EXPLICIT" else "Supersonic wedge flow.",
        prompt_language="en",
        draft=draft,
        thresholds=ThresholdsConfig(),
    )
    assert res.status == "FROZEN", res.errors + res.dim_errors
    return res.contract


def test_default_geom_constraint_patch_allowed_in_l1_and_stage2(tmp_path: Path):
    cdir = _make_wedge_case(tmp_path, mesh_top_type="symmetryPlane", use_polymesh=True)
    contract = _make_contract("DEFAULT")
    prop = PatchProposal(
        diagnosis="Match symmetryPlane constraint patch",
        ops=(
            PatchOp(op="set_entry", file="0/T", key_path="boundaryField.top.type", value="symmetryPlane"),
            PatchOp(op="delete_entry", file="0/T", key_path="boundaryField.top.value"),
        ),
    )
    chk, staged, _ = validate_and_stage_patch(
        case_dir=cdir, proposal=prop, contract=contract, allowed_tools=("blockMesh",), phase="l1"
    )
    assert chk.allowed, chk.detail
    (cdir / "0" / "T").write_text(staged["0/T"], encoding="utf-8")
    tampered, issues, code = stage2_contract_projection_check(cdir, contract)
    assert not tampered and not issues and code == "NONE", (tampered, issues)


def test_default_geom_constraint_patch_blockmesh_fallback(tmp_path: Path):
    cdir = _make_wedge_case(tmp_path, mesh_top_type="symmetryPlane", use_polymesh=False)
    contract = _make_contract("DEFAULT")
    prop = PatchProposal(
        ops=(PatchOp(op="set_entry", file="0/T", key_path="boundaryField.top.type", value="symmetryPlane"),)
    )
    chk, _, _ = validate_and_stage_patch(
        case_dir=cdir, proposal=prop, contract=contract, allowed_tools=(), phase="l1"
    )
    assert chk.allowed, chk.detail


def test_explicit_patch_remains_strictly_frozen_on_symmetry_plane(tmp_path: Path):
    cdir = _make_wedge_case(tmp_path, mesh_top_type="symmetryPlane", use_polymesh=True)
    contract = _make_contract("EXPLICIT")
    prop = PatchProposal(
        ops=(PatchOp(op="set_entry", file="0/T", key_path="boundaryField.top.type", value="symmetryPlane"),)
    )
    chk, _, _ = validate_and_stage_patch(
        case_dir=cdir, proposal=prop, contract=contract, allowed_tools=(), phase="l1"
    )
    assert not chk.allowed and chk.rejection_reason == "violates_x_fix"

    # Even if modified on disk, Stage 2 flags EXPLICIT tampering
    (cdir / "0" / "T").write_text(
        "FoamFile { format ascii; class volScalarField; object T; }\n"
        "dimensions [0 0 0 1 0 0 0];\n"
        "internalField uniform 1;\n"
        "boundaryField { top { type symmetryPlane; value uniform 1; } }\n",
        encoding="utf-8",
    )
    tampered, _, code = stage2_contract_projection_check(cdir, contract)
    assert tampered and code == "X_FIX_CONTRACT_VIOLATION"


def test_default_patch_blocked_for_non_constraint_or_mismatch_or_l2(tmp_path: Path):
    contract = _make_contract("DEFAULT")
    c_wall = _make_wedge_case(tmp_path / "w", mesh_top_type="wall", use_polymesh=True)
    chk_wall, _, _ = validate_and_stage_patch(
        case_dir=c_wall,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="0/T", key_path="boundaryField.top.type", value="symmetryPlane"),)),
        contract=contract,
        allowed_tools=(),
        phase="l1",
    )
    assert not chk_wall.allowed and chk_wall.rejection_reason == "violates_x_fix"

    c_sym = _make_wedge_case(tmp_path / "s", mesh_top_type="symmetryPlane", use_polymesh=True)
    chk_mis, _, _ = validate_and_stage_patch(
        case_dir=c_sym,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="0/T", key_path="boundaryField.top.type", value="empty"),)),
        contract=contract,
        allowed_tools=(),
        phase="l1",
    )
    assert not chk_mis.allowed and chk_mis.rejection_reason == "violates_x_fix"

    chk_l2, _, _ = validate_and_stage_patch(
        case_dir=c_sym,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="0/T", key_path="boundaryField.top.type", value="symmetryPlane"),)),
        contract=contract,
        allowed_tools=(),
        phase="l2",
    )
    assert not chk_l2.allowed and chk_l2.rejection_reason == "violates_x_fix"


def test_compare_fields_parallel_gauge_pressure_and_analyzer_rollup(tmp_path: Path):
    centers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    vols = np.ones(4, dtype=np.float64)
    mesh = MeshGeometry(
        n_cells=4,
        n_internal_faces=0,
        cell_centers=centers,
        cell_volumes=vols,
        owner=np.zeros(0, dtype=np.int64),
        neighbour=np.zeros(0, dtype=np.int64),
        patches={},
        points=np.zeros((0, 3), dtype=np.float64),
    )
    cand_p = np.array([-1.5, -0.5, 0.5, 1.5])
    ref_p = cand_p + 101325.0
    fm = compare_fields(
        field_name="p",
        cand_values=cand_p,
        cand_mesh=mesh,
        ref_values=ref_p,
        ref_mesh=mesh,
        align_pressure_mean=False,
        compute_gauge_stats=True,
        nmse_threshold=0.1,
    )
    # Raw NMSE untouched (~1.0), gauge-aligned NMSE near 0
    assert fm.nmse > 0.99 and fm.nmse_met is False
    assert fm.nmse_gauge is not None and fm.nmse_gauge < 1e-10 and fm.nmse_gauge_met is True

    # Analyzer reports L4_primary_gauge_aligned alongside raw L4_primary
    store = ExperimentLogStore(tmp_path / "batch")
    store.append(
        "run_summary",
        {
            "run_id": "r1",
            "case_id": "Double_Square_SA",
            "cohort": "Advanced",
            "solver": "pimpleFoam",
            "final_verdict": "WARN",
            "level1_exit0": True,
            "level2_contract_faithful": True,
            "level3_verified_credible": True,
            "level4_field_fidelity": False,
        },
    )
    store.append(
        "field_fidelity",
        {
            "run_id": "r1",
            "field_name": "U",
            "field_category": "Velocity",
            "rel_l2_vol": 0.05,
            "nmse": 0.0025,
            "nmse_met": True,
        },
    )
    store.append(
        "field_fidelity",
        {
            "run_id": "r1",
            "field_name": "p",
            "field_category": "Pressure",
            "rel_l2_vol": 1.0,
            "nmse": 1.0,
            "nmse_met": False,
            "rel_l2_gauge": 0.2,
            "nmse_gauge": 0.04,
            "nmse_gauge_met": True,
        },
    )
    rep = summarize_exp1_batch(tmp_path / "batch")
    assert rep["credibility_funnel"]["L4_primary_field_fidelity_count"] == 0
    assert rep["credibility_funnel"]["L4_primary_gauge_aligned_count"] == 1
    assert rep["by_cohort"]["Advanced"]["L4_primary_field_fidelity_count"] == 0
    assert rep["by_cohort"]["Advanced"]["L4_primary_gauge_aligned_count"] == 1
    assert rep["field_fidelity_by_category"]["Pressure"]["nmse_gauge_eval_count"] == 1
    assert rep["field_fidelity_by_category"]["Pressure"]["nmse_gauge_met_count"] == 1
    assert rep["field_fidelity_by_category"]["Velocity"]["nmse_gauge_eval_count"] == 0
