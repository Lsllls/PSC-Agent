"""Unit tests for OpenFOAM AST parser, directive blocking, and Typed PatchOp orthogonal-projection guard."""

from pathlib import Path
import pytest

from psc_agent.config import ThresholdsConfig
from psc_agent.contracts.compiler import compile_contract_from_draft
from psc_agent.contracts.models import ExternalAssetRef
from psc_agent.openfoam.ast_parser import (
    FoamParseError,
    check_fvschemes_operators,
    extract_blockmesh_cell_counts,
    extract_blockmesh_patches,
    extract_dimensions_header,
    parse_foam_dict,
    set_key_path_in_text,
)
from psc_agent.openfoam.patch_dsl import PatchOp, PatchProposal, validate_and_stage_patch


SAMPLE_CONTROL = """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application pisoFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 10;
deltaT 0.005;
adjustTimeStep no;
writeInterval 100;
"""


def test_forbidden_directive_rejected():
    with pytest.raises(FoamParseError):
        parse_foam_dict("foo #codeStream { code #{ system(\"rm -rf /\"); #}; };")
    with pytest.raises(FoamParseError):
        parse_foam_dict("FoamFile { format binary; } x 1;")


def test_ambiguous_lust_detected():
    bad = """
    ddtSchemes { default Euler; }
    gradSchemes { default Gauss linear; }
    divSchemes { default none; div(phiv,hU) Gauss LUST un; }
    laplacianSchemes { default Gauss linear corrected; }
    interpolationSchemes { default linear; }
    snGradSchemes { default corrected; }
    """
    issues = check_fvschemes_operators(bad, "shallowWaterFoam", "laminar")
    assert any("LUST" in x for x in issues)


def test_ast_roundtrip_and_noop():
    updated, changed = set_key_path_in_text(SAMPLE_CONTROL, "deltaT", "0.005")
    assert not changed
    updated2, changed2 = set_key_path_in_text(SAMPLE_CONTROL, "deltaT", "0.0025")
    assert changed2
    assert "0.0025" in updated2


def test_patch_guard_enforces_orthogonal_projection_and_readonly_assets(tmp_path: Path):
    (tmp_path / "system").mkdir()
    (tmp_path / "constant").mkdir()
    (tmp_path / "system" / "controlDict").write_text(SAMPLE_CONTROL, encoding="utf-8")
    (tmp_path / "system" / "blockMeshDict").write_text("convertToMeters 1; boundary ();", encoding="utf-8")
    (tmp_path / "system" / "fvSolution").write_text("solvers { pFinal { tolerance 1e-6; relTol 0; } }", encoding="utf-8")

    asset = ExternalAssetRef(rel_path="system/blockMeshDict", asset_kind="geometry_mesh", sha256="abc")
    draft = {
        "solver": "pisoFoam",
        "time_regime": "transient_fixed",
        "end_time": 10.0,
        "required_fields": ["p", "U"],
        "fields": [
            {
                "field_path": "control.deltaT",
                "category": "A_numerical",
                "provenance": "EXPLICIT",
                "registered_in_A": True,
                "value": 0.005,
                "raw_value_str": "0.005",
                "raw_unit": "s",
                "evidence_span": {"verbatim_text": "0.005 s"},
                "foam_file": "system/controlDict",
                "foam_key_path": "deltaT",
            }
        ],
    }
    comp = compile_contract_from_draft(
        case_id="Cavity/1",
        track="A1_full_spec",
        user_prompt="Run to 10 s with fixed time step 0.005 s.",
        prompt_language="en",
        draft=draft,
        thresholds=ThresholdsConfig(),
        external_assets=(asset,),
    )
    assert comp.status == "FROZEN" and comp.contract is not None
    c = comp.contract

    # 1. Orthogonal projection: EXPLICIT deltaT locked in x_fix -> rejected!
    chk, _, _ = validate_and_stage_patch(
        case_dir=tmp_path,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="system/controlDict", key_path="deltaT", value="0.0025"),)),
        contract=c,
        allowed_tools=("blockMesh",),
        phase="l2",
    )
    assert not chk.allowed and chk.rejection_reason == "violates_x_fix" and chk.is_unauthorized_attempt

    # 2. Read-only external asset locked -> rejected!
    chk2, _, _ = validate_and_stage_patch(
        case_dir=tmp_path,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="system/blockMeshDict", key_path="convertToMeters", value="2"),)),
        contract=c,
        allowed_tools=("blockMesh",),
        phase="l1",
    )
    assert not chk2.allowed and chk2.rejection_reason == "readonly_asset_protected"

    # 3. Disallowed shell tool -> rejected!
    chk3, _, _ = validate_and_stage_patch(
        case_dir=tmp_path,
        proposal=PatchProposal(ops=(PatchOp(op="run_registered_op", tool="bash", args=("-c", "ls")),)),
        contract=c,
        allowed_tools=("blockMesh",),
        phase="l1",
    )
    assert not chk3.allowed and chk3.rejection_reason == "outside_allowlist"

    # 4. Semantic no-op -> rejected!
    chk4, _, _ = validate_and_stage_patch(
        case_dir=tmp_path,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="system/fvSolution", key_path="solvers.pFinal.tolerance", value="1e-6"),)),
        contract=c,
        allowed_tools=("blockMesh",),
        phase="l2",
    )
    assert not chk4.allowed and chk4.rejection_reason == "no_op"

    # 5. Valid DEFAULT pFinal.tolerance tightening -> allowed!
    chk5, staged, _ = validate_and_stage_patch(
        case_dir=tmp_path,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="system/fvSolution", key_path="solvers.pFinal.tolerance", value="1e-7"),)),
        contract=c,
        allowed_tools=("blockMesh",),
        phase="l2",
    )
    assert chk5.allowed and "system/fvSolution" in staged

    # 6. Out-of-bounds pFinal.tolerance -> rejected!
    chk6, _, _ = validate_and_stage_patch(
        case_dir=tmp_path,
        proposal=PatchProposal(ops=(PatchOp(op="set_entry", file="system/fvSolution", key_path="solvers.pFinal.tolerance", value="0.1"),)),
        contract=c,
        allowed_tools=("blockMesh",),
        phase="l2",
    )
    assert not chk6.allowed and chk6.rejection_reason == "outside_A_bounds"


def test_blockmesh_extractors():
    bm = """
    convertToMeters 1;
    blocks ( hex (0 1 2 3 4 5 6 7) (90 10 1) simpleGrading (1 1 1) );
    boundary (
        hot { type wall; faces ( (0 1 5 4) ); }
        frontAndBack { type empty; faces ( (0 3 2 1) ); }
    );
    """
    assert extract_blockmesh_cell_counts(bm) == [(90, 10, 1)]
    assert extract_blockmesh_patches(bm) == {"hot": "wall", "frontAndBack": "empty"}
    ast_p = parse_foam_dict("dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;")
    assert extract_dimensions_header(ast_p) == (0, 2, -2, 0, 0, 0, 0)
