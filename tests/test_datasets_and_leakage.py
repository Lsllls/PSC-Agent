"""Verify built FoamBench datasets (126 A1, 126 A2, 24 A2-Mesh, 80 Exp 2) and ZERO template leakage."""

import csv
import json
from collections import Counter
from pathlib import Path

from psc_agent.experiments.dataset_builder import FORBIDDEN_ASSET_FILES
from psc_agent.rag.retriever import ZeroLeakageRAG

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_reference_bundles_all_126_present():
    ref_dir = DATA_DIR / "reference"
    manifests = sorted(ref_dir.glob("*/reference.json"))
    assert len(manifests) == 126
    for mf in manifests:
        data = json.loads(mf.read_text(encoding="utf-8"))
        assert len(data.get("archive_sha256", "")) == 64
        assert data.get("member_sha256")
    # Binary reference.tar.gz archives (1.64 GB) are optional in the lightweight GitHub mirror;
    # if present locally, verify complete 126-case coverage.
    tarballs = list(ref_dir.glob("*/reference.tar.gz"))
    if tarballs:
        assert len(tarballs) == 126


def test_exp1_tracks_and_a1_a2_integrity():
    a1 = _read_jsonl(DATA_DIR / "prompts" / "track_a1_full_spec.jsonl")
    a2 = _read_jsonl(DATA_DIR / "prompts" / "track_a2_physics_only.jsonl")
    a2m = _read_jsonl(DATA_DIR / "prompts" / "track_a2_open_mesh.jsonl")
    assert len(a1) == 126
    assert len(a2) == 126
    assert len(a2m) == 24
    assert {r["case_id"] for r in a1} == {r["case_id"] for r in a2}

    for r in a2:
        # Must NOT contain fixed time step or maxCo hints in Track A2!
        assert "time step" not in r["user_input_en"].lower(), r["case_id"]
        assert "maxco" not in r["user_input_en"].lower(), r["case_id"]
        assert "步长" not in r["user_input_zh"], r["case_id"]
        assert r["explicit_fields_gt_map"]["control.deltaT"] == "DEFAULT"

    for r in a2m:
        assert r["explicit_fields_gt_map"]["mesh.nx_ny_nz"] == "DEFAULT"
        assert not r["has_external_geometry"]
        assert not r["mesh_coupled_subgrid"]

    audit = json.loads((DATA_DIR / "prompts" / "a1_to_a2_audit.json").read_text(encoding="utf-8"))
    assert audit["all_end_times_preserved"] is True

    manifest = list(csv.DictReader((DATA_DIR / "cases_manifest.csv").open(encoding="utf-8")))
    assert len(manifest) == 126
    dups = [r["case_id"] for r in manifest if r["duplicate_reference_group"]]
    assert "counterFlowFlame2D/1" in dups and "counterFlowFlame2D/9" in dups


def test_external_assets_zero_template_leakage():
    assets_root = DATA_DIR / "external_assets"
    manifests = list(assets_root.glob("*/asset_manifest.json"))
    # 69 complex geometry + 12 reactingFoam chemistry = 81 asset dirs
    assert len(manifests) == 81
    for mf in manifests:
        case_dir = mf.parent
        for fp in case_dir.rglob("*"):
            if not fp.is_file() or fp.name == "asset_manifest.json":
                continue
            rel = fp.relative_to(case_dir).as_posix()
            assert rel not in FORBIDDEN_ASSET_FILES, f"Forbidden file leaked: {case_dir.name}/{rel}"
            assert not rel.startswith("0/"), f"Initial field leaked: {case_dir.name}/{rel}"


def test_exp2_80_balanced_prompts():
    rows = _read_jsonl(DATA_DIR / "prompts" / "exp2_contract_benchmark.jsonl")
    assert len(rows) == 80
    cats = Counter(r["exp2_category"] for r in rows)
    assert cats == {
        "C1_standard_si": 20,
        "C2_nonsi_derived": 20,
        "C3_missing_spec": 20,
        "C4_dim_or_domain_conflict": 20,
    }
    solvers = {r["solver"] for r in rows}
    assert len(solvers) == 8


def test_rag_corpus_zero_leakage():
    rag = ZeroLeakageRAG(DATA_DIR / "rag_corpus", enforce_zero_leakage=True)
    assert rag.leakage_audit_ok is True
    assert len(rag.docs) == 10
    hits = rag.retrieve("rhoSimpleFoam steady compressible mass flow inlet", solver="rhoSimpleFoam", top_k=3)
    assert hits and hits[0].doc.doc_id == "08_solver_rhoSimpleFoam"
