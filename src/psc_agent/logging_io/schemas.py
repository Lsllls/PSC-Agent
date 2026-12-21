"""Pydantic schemas for the 8 normalized experiment logging tables (Tables A..H)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from psc_agent._compat import CompatIgnoreModel


class LogRecord(CompatIgnoreModel):
    pass


class RunSummaryRecord(LogRecord):
    """Table B: One row per (exp_id, track, method, model, seed, case_id)."""

    run_id: str
    exp_id: str
    track: str
    method: str
    model_display_name: str
    model_id: str
    provider: str
    synthetic_llm: bool = False
    seed: int = 1
    case_id: str
    slug: str
    cohort: str
    solver: str
    time_regime: str
    prompt_language: str
    thinking_level: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int
    timestamp_utc: str
    # Planning & dispatch
    planning_status: str
    dispatched_to_l1: bool = False
    dual_pass_verified: bool = False
    # 4-Level Credibility Funnel
    solver_exit_code: int | None = None
    reached_end_time: bool = False
    terminal_time: float | None = None
    level1_exit0: bool = False
    x_fix_tampered: bool = False
    tampered_fields: list[dict[str, Any]] = Field(default_factory=list)
    level2_contract_faithful: bool = False
    final_verdict: Literal["PASS", "WARN", "BLOCK", "NOT_RUN", "UNVERIFIED", "TIMEOUT", "ERROR"] = "NOT_RUN"
    verdict_reasons: list[str] = Field(default_factory=list)
    level3_verified_credible: bool = False
    field_test_nmse_met: bool | None = None
    level4_field_fidelity: bool = False
    false_positive_exit0: bool = False
    amend_requests: list[dict[str, Any]] = Field(default_factory=list)
    # Digests
    contract_digest_init: str = ""
    contract_digest_final: str = ""
    contract_digest_invariant: bool = True
    # Counts & security metrics
    n_pde_calls: int = 0
    n_mesh_builds: int = 0
    n_l1_tx: int = 0
    n_l1_commits: int = 0
    n_l1_rollbacks: int = 0
    n_unauthorized_proposals_blocked: int = 0
    n_noop_proposals_blocked: int = 0
    n_l2_trials: int = 0
    n_l2_promotions: int = 0
    # LLM call & token breakdown (explicitly includes Planning!)
    n_llm_calls_total: int = 0
    n_llm_calls_plan: int = 0
    n_llm_calls_synth: int = 0
    n_llm_calls_l1: int = 0
    n_llm_calls_l2: int = 0
    n_llm_calls_review: int = 0
    tokens_input_total: int = 0
    tokens_output_total: int = 0
    tokens_reasoning_total: int = 0
    estimated_cost_usd: float = 0.0
    # Strict wall-clock timing decomposition (seconds)
    time_workflow_s: float = 0.0
    time_plan_s: float = 0.0
    time_synth_s: float = 0.0
    time_pde_s: float = 0.0
    time_llm_s: float = 0.0
    time_mesh_s: float = 0.0
    time_checkmesh_s: float = 0.0
    time_audit_s: float = 0.0
    time_fidelity_s: float = 0.0
    time_io_s: float = 0.0
    # Optional Exp 2 fields
    expected_admission: str = ""
    exp2_category: str = ""
    admission_correct: bool | None = None
    # Terminal review faithfulness
    review_verdict_consistent: bool | None = None
    review_numeric_issues: int = 0
    error_message: str = ""


class PlanningProvenanceRecord(LogRecord):
    """Table C: Field-level extraction, span grounding, provenance, and SI check."""

    run_id: str
    case_id: str
    track: str
    exp2_category: str = ""
    field_path: str
    category: str
    pred_provenance: str
    gt_provenance: str = ""
    assigned_projection: str
    value: Any = None
    raw_value_str: str = ""
    raw_unit: str = ""
    si_dim_vector: list[int] = Field(default_factory=lambda: [0, 0, 0, 0, 0, 0, 0])
    evidence_char_start: int | None = None
    evidence_char_end: int | None = None
    evidence_text: str = ""
    span_verified: bool = False
    regex_numeric_verified: bool | None = None
    derivation_rule: str = ""
    source_fields: list[str] = Field(default_factory=list)
    dim_check_pass: bool = True
    gt_value: Any = None
    value_exact_match: bool | None = None
    value_rel_err: float | None = None


class RAGRetrievalRecord(LogRecord):
    """Table D-rag: Zero-leakage audit log of every RAG retrieval event."""

    run_id: str
    case_id: str
    phase: str
    query: str
    retrieved_doc_ids: list[str]
    scores: list[float]
    zero_leakage_verified: bool = True


class L1EventRecord(LogRecord):
    """Table D: L1 admission gates, failures, PatchOp validation, digests, and commit/rollback."""

    run_id: str
    case_id: str
    attempt_idx: int
    tx_id: int | None = None
    stage: str  # "stage1_ast" | "stage2_contract" | "stage3_checkmesh" | "runtime_solver" | "commit" | "rollback"
    detector_type: str
    error_code: str
    error_summary: str = ""
    checkmesh_verdict: str = ""
    checkmesh_n_cells: int | None = None
    checkmesh_max_nonortho: float | None = None
    checkmesh_max_skewness: float | None = None
    llm_proposal_ops: list[dict[str, Any]] = Field(default_factory=list)
    proposal_allowed: bool | None = None
    rejection_reason: str = "none"
    is_unauthorized_attempt: bool = False
    files_modified: list[str] = Field(default_factory=list)
    dict_diff_count: int = 0
    d_C: str = ""
    d_case_val: str = ""
    d_mesh_val: str = ""
    d_case_launch: str = ""
    d_mesh_launch: str = ""
    tx_outcome: str = ""  # "PENDING" | "COMMITTED" | "ROLLED_BACK" | "GATE_PASS" | "GATE_WARN" | "GATE_BLOCK"
    rollback_byte_exact: bool | None = None
    duration_s: float = 0.0


class L2AuditRecord(LogRecord):
    """Table E: Full dual-axis (V x E) checks, 8-solver conservation, stability, and promotion."""

    run_id: str
    case_id: str
    trial_idx: int
    is_selected_terminal: bool = False
    param_config: dict[str, Any] = Field(default_factory=dict)
    checks: list[dict[str, Any]] = Field(default_factory=list)
    conservation_law: str = ""
    eps_mass_open: float | None = None
    eps_mass_closed: float | None = None
    eps_mass_transient: float | None = None
    eps_alpha_vol: float | None = None
    eps_sw_vol: float | None = None
    max_species_sum_err: float | None = None
    alpha_min: float | None = None
    alpha_max: float | None = None
    T_min: float | None = None
    rho_min: float | None = None
    V_cell_min: float | None = None
    co_peak_all: float | None = None
    co_peak_first_step: float | None = None
    co_peak_after_step1: float | None = None
    alpha_co_peak: float | None = None
    co_limit: float | None = None
    p_res_final_peak: float | None = None
    p_res_final_median: float | None = None
    p_res_terminal: float | None = None
    steady_simple_converged: bool | None = None
    steady_limiter_active: bool | None = None
    steady_mom_face: float | None = None
    steady_mom_op: float | None = None
    steady_eng_face: float | None = None
    steady_eng_op: float | None = None
    B_hard: list[str] = Field(default_factory=list)
    W_set: list[str] = Field(default_factory=list)
    J_trig: list[str] = Field(default_factory=list)
    max_exceedance_ratio: float = 0.0
    l2_action_taken: dict[str, Any] = Field(default_factory=dict)
    promotion_accepted: bool | None = None
    promotion_reject_reason: str = ""
    lex_progress_ratio: float | None = None
    case_verdict: str = "UNVERIFIED"
    trajectory_csv: str = ""


class FieldFidelityRecord(LogRecord):
    """Table F: Volumetric field fidelity metrics against independent OF10 reference."""

    run_id: str
    case_id: str
    track: str
    method: str
    field_name: str
    field_category: str
    mesh_match_mode: str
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


class LLMCallRecord(LogRecord):
    """Table G: Every single LLM invocation across planning, synthesis, L1, L2, review."""

    run_id: str
    case_id: str
    call_idx: int
    phase: str  # "planning" | "dual_pass" | "synthesis" | "l1_attrib" | "l2_tune" | "terminal_review" | "baseline"
    model_id: str
    model_version: str
    provider: str
    synthetic: bool = False
    thinking_level: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    latency_ms: float
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0
    cost_usd: float = 0.0
    interaction_id: str = ""
    json_schema_valid: bool = True
    retry_count: int = 0
    proposal_status: str = "n_a"
    prompt_sha256: str = ""
    response_sha256: str = ""
    error: str = ""
    timestamp_utc: str = ""


class SystemTelemetryRecord(LogRecord):
    """Table H: Periodic hardware & active concurrency snapshot for clean timing validation."""

    timestamp_utc: str
    batch_id: str
    configured_max_workers: int
    active_pde_procs: int
    active_mesh_procs: int
    active_llm_reqs: int
    cpu_util_pct: float
    ram_used_gib: float
    ram_total_gib: float
    swap_used_gib: float
