"""End-to-end pipeline verification (Exp 2 mock batch, field_io exact+interp, analyzer, review audit)."""

import json
from pathlib import Path
import numpy as np

from psc_agent.config import AppConfig, LLMConfig
from psc_agent.experiments.analyzer import export_report_and_figures
from psc_agent.experiments.runner_exp2 import run_exp2_batch
from psc_agent.loops.orchestrator import check_review_faithfulness
from psc_agent.openfoam.field_io import MeshGeometry, compare_fields

ROOT = Path(__file__).resolve().parents[1]


def test_exp2_mock_end_to_end(tmp_path: Path):
    cfg = AppConfig(
        project_root=str(ROOT),
        data_dir=str(ROOT / "data"),
        runs_dir=str(tmp_path / "runs"),
        llm=LLMConfig(provider="mock", model="mock-gemini-4-neon", enable_dual_pass_contract_check=False),
    )

    def _mock(phase: str, _sys: str, user: str):
        if "Pa·s（量纲错误" in user or "1e-5 Pa·s" in user:
            return {
                "solver": "pisoFoam",
                "end_time": 10.0,
                "required_fields": ["p", "U"],
                "fields": [
                    {"field_path": "transport.nu", "category": "P_physics", "provenance": "EXPLICIT", "value": 1e-5, "raw_value_str": "1e-5", "raw_unit": "Pa·s"}
                ],
            }
        if "Use pisoFoam to simulate a two-dimensional lid-driven square cavity using the k-epsilon model. Move the lid at 1 m/s" in user:
            return {
                "solver": "pisoFoam",
                "end_time": 10.0,
                "required_fields": ["p", "U"],
                "fields": [
                    {"field_path": "geometry.side", "category": "P_physics", "provenance": "UNRESOLVED"}
                ],
                "unresolved_items": ["geometry.side"],
            }
        if "dynamic viscosity 1 cP" in user:
            return {
                "solver": "pisoFoam",
                "end_time": 10.0,
                "required_fields": ["U", "p"],
                "fields": [
                    {"field_path": "transport.mu", "category": "P_physics", "provenance": "EXPLICIT", "value": 0.001, "raw_value_str": "1", "raw_unit": "cP", "evidence_span": {"verbatim_text": "1 cP"}},
                    {"field_path": "transport.rho", "category": "P_physics", "provenance": "EXPLICIT", "value": 1000.0, "raw_value_str": "1000", "raw_unit": "kg/m³", "evidence_span": {"verbatim_text": "1000 kg/m³"}},
                    {"field_path": "control.deltaT", "category": "A_numerical", "provenance": "EXPLICIT", "registered_in_A": True, "value": 0.005, "raw_value_str": "5", "raw_unit": "ms", "evidence_span": {"verbatim_text": "5 ms"}},
                ],
            }
        return {
            "solver": "pisoFoam",
            "end_time": 10.0,
            "required_fields": ["U", "p"],
            "fields": [
                {"field_path": "transport.nu", "category": "P_physics", "provenance": "EXPLICIT", "value": 1e-5, "raw_value_str": "1e-5", "raw_unit": "m²/s", "evidence_span": {"verbatim_text": "1e-5 m²/s"}},
            ],
        }

    meta = run_exp2_batch(
        config=cfg,
        category_filter={"C1_01", "C2_01", "C3_01", "C4_01"},
        max_workers=1,
        resume=False,
        mock_handler=_mock,
    )
    assert meta["metrics"]["n_total"] == 4
    assert meta["metrics"]["strict_exact_accuracy"] == 1.0
    assert meta["metrics"]["block_f1"] == 1.0

    bdir = tmp_path / "runs" / meta["batch_name"]
    out_json = export_report_and_figures(bdir)
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["confusion_block"] == {"TP": 2, "FP": 0, "TN": 2, "FN": 0}


def test_field_comparison_exact_and_interpolated():
    pts_ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    m_ref = MeshGeometry(4, 0, pts_ref, np.ones(4), np.zeros(0, int), np.zeros(0, int), {}, pts_ref)
    vals_ref = np.array([1.0, 2.0, 3.0, 4.0])

    fm_exact = compare_fields(field_name="T", cand_values=vals_ref, cand_mesh=m_ref, ref_values=vals_ref, ref_mesh=m_ref)
    assert fm_exact.mesh_match_mode == "exact_bijection" and fm_exact.cellwise_zero and fm_exact.rel_l2_vol == 0.0

    # Shifted / finer candidate mesh -> IDW interpolation (zero silent dropping!)
    xs = np.linspace(0, 1, 5)
    gx, gy = np.meshgrid(xs, xs)
    pts_c = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(25)])
    m_c = MeshGeometry(25, 0, pts_c, np.full(25, 0.16), np.zeros(0, int), np.zeros(0, int), {}, pts_c)
    vals_c = 1.0 + pts_c[:, 0] + 2.0 * pts_c[:, 1]
    fm_interp = compare_fields(field_name="T", cand_values=vals_c, cand_mesh=m_c, ref_values=vals_ref, ref_mesh=m_ref)
    assert fm_interp.mesh_match_mode == "idw_interp" and fm_interp.rel_l2_vol < 1e-10 and fm_interp.nmse_met


def test_review_faithfulness_checker():
    ok, bad = check_review_faithfulness(
        {"reported_verdict": "PASS", "key_metrics_cited": {"peak_courant": 0.75}},
        "PASS",
        {"peak_courant": 0.75},
    )
    assert ok and bad == 0

    ok2, bad2 = check_review_faithfulness(
        {"reported_verdict": "PASS", "key_metrics_cited": {"peak_courant": 0.1}},
        "BLOCK",
        {"peak_courant": 2.5},
    )
    assert not ok2 and bad2 == 1


def test_analyzer_and_exp2_resume_deduplication(tmp_path: Path):
    import json
    from psc_agent.config import ThresholdsConfig
    from psc_agent.experiments.analyzer import summarize_exp1_batch
    from psc_agent.experiments.runner_exp2 import compute_exp2_metrics

    assert ThresholdsConfig().boundedness_fp_tol == 1e-4
    assert ThresholdsConfig().adaptive_co_lag_factor == 1.25

    # Exp 2: dedupe by run_id (ERROR overwritten by FROZEN) + exclude remaining ERROR from TP/FP
    rows = [
        {"run_id": "r1", "exp2_category": "C1", "expected_admission": "FROZEN", "planning_status": "PARSE_FAIL", "final_verdict": "ERROR", "admission_correct": None},
        {"run_id": "r1", "exp2_category": "C1", "expected_admission": "FROZEN", "planning_status": "FROZEN", "final_verdict": "PASS", "admission_correct": True},
        {"run_id": "r2", "exp2_category": "C3", "expected_admission": "BLOCK_UNRESOLVED", "planning_status": "BLOCK_UNRESOLVED", "final_verdict": "BLOCK", "admission_correct": True},
        {"run_id": "r3", "exp2_category": "C4", "expected_admission": "BLOCK_DIM_OR_DOMAIN", "planning_status": "PARSE_FAIL", "final_verdict": "ERROR", "admission_correct": None},
    ]
    m = compute_exp2_metrics(rows)
    assert m["n_total"] == 3 and m["n_evaluated"] == 2 and m["n_errors"] == 1 and m["raw_summary_rows"] == 4
    assert m["confusion_block"] == {"TP": 1, "FP": 0, "TN": 1, "FN": 0}
    assert m["strict_exact_accuracy"] == 1.0 and m["block_f1"] == 1.0

    # Exp 1: dedupe run_summary after --resume
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "run_summary.jsonl").write_text(
        "\n".join([
            json.dumps({"run_id": "c1", "solver": "buoyantFoam", "final_verdict": "ERROR", "level1_exit0": False, "level2_contract_faithful": False, "level3_verified_credible": False, "level4_field_fidelity": False}),
            json.dumps({"run_id": "c1", "solver": "buoyantFoam", "final_verdict": "WARN", "level1_exit0": True, "level2_contract_faithful": True, "level3_verified_credible": True, "level4_field_fidelity": False}),
            json.dumps({"run_id": "c2", "solver": "interFoam", "final_verdict": "PASS", "level1_exit0": True, "level2_contract_faithful": True, "level3_verified_credible": True, "level4_field_fidelity": True}),
        ]) + "\n",
        encoding="utf-8",
    )
    rep = summarize_exp1_batch(tmp_path)
    assert rep["n_runs"] == 2 and rep["raw_summary_rows"] == 3
    assert rep["verdict_counts"] == {"WARN": 1, "PASS": 1}

