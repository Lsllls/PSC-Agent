"""Typed Pydantic configuration loader with environment variable overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import Field

from psc_agent._compat import CompatFrozenModel


class FrozenConfig(CompatFrozenModel):
    pass


class LLMConfig(FrozenConfig):
    display_name: str = "GPT-6 Sol"
    provider: Literal["openai_responses", "openai_compatible", "gemini_native", "mock"] = "openai_responses"
    model: str = "gpt-6-sol"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    # Optional path to a TOML config file (reads [model_providers.<active>].experimental_bearer_token
    # or sibling auth.json ONLY when `api_key_env` is unset; keeps secrets out of the repository).
    api_key_toml_fallback: Optional[str] = None
    # Set false for domestic/local relays when system HTTP proxy drops long-running POST requests.
    use_env_proxy: bool = True
    # Gemini 4 Interactions API (v1 GA): thinking_level ("low" | "medium" | "high" | "xhigh"; "minimal" unsupported).
    thinking_level: Optional[Literal["low", "medium", "high", "xhigh"]] = "high"
    # OpenAI Responses / Chat Completions reasoning effort ("none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max").
    reasoning_effort: Optional[str] = "high"
    store_interactions: bool = False
    stream_responses: bool = False
    strict_model_identity: bool = False
    seed: Optional[int] = None
    # Optional sampling params (sent only for openai_compatible when non-null; omitted on openai_responses & Gemini 4).
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    # Combined thinking + output token cap.
    max_output_tokens: int = Field(default=65536, ge=256)
    timeout_s: float = Field(default=900.0, gt=0.0)
    max_retries: int = Field(default=20, ge=0)
    retry_backoff_s: float = Field(default=3.0, ge=0.0)
    # Optional USD per 1M tokens for exact cost accounting (update to your provider/relay tier).
    price_input_per_1m_usd: float = Field(default=0.0, ge=0.0)
    price_cached_input_per_1m_usd: float = Field(default=0.0, ge=0.0)
    price_output_per_1m_usd: float = Field(default=0.0, ge=0.0)
    price_reasoning_per_1m_usd: float = Field(default=0.0, ge=0.0)
    strict_json_schema: bool = True
    enable_dual_pass_contract_check: bool = True
    enable_readonly_terminal_review: bool = True


class OpenFOAMConfig(FrozenConfig):
    runtime: Literal["wsl", "native"] = "wsl"
    wsl_distribution: str = "Ubuntu-22.04"
    bashrc: str = "/opt/openfoam10/etc/bashrc"
    distribution: str = "foundation"
    version: str = "10"
    steady_audit_binary: str = "steadyBudgetAudit"
    allow_real_execution: bool = True
    write_precision: int = Field(default=12, ge=6, le=17)
    command_prefix: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = (
        "blockMesh",
        "topoSet",
        "subsetMesh",
        "refineMesh",
        "renumberMesh",
        "setFields",
        "createPatch",
        "checkMesh",
    )


class ExecutionConfig(FrozenConfig):
    max_workers: int = Field(default=4, ge=1, le=64)
    pin_cpus: bool = False
    telemetry_interval_s: float = Field(default=5.0, gt=0.2)
    reuse_prebuilt_mesh: bool = False
    use_external_assets: bool = True
    seeds: tuple[int, ...] = (1,)


class BudgetConfig(FrozenConfig):
    # `None` disables wall-clock / subprocess timeout limits completely.
    max_wall_seconds_per_case: Optional[float] = Field(default=None, gt=0.0)
    max_subprocess_timeout_s: Optional[float] = Field(default=None, gt=0.0)
    max_pde_calls: int = Field(default=8, ge=1)
    max_mesh_runs: int = Field(default=10, ge=1)
    max_l1_transactions: int = Field(default=4, ge=0)
    max_l2_trials: int = Field(default=3, ge=0)
    max_cells: int = Field(default=2_000_000, ge=1)
    max_synthesis_attempts: int = Field(default=2, ge=1)


class ThresholdsConfig(FrozenConfig):
    max_non_orthogonality_block: float = 85.0
    max_non_orthogonality_warn: float = 70.0
    max_skewness_block: float = 20.0
    max_skewness_warn: float = 4.0
    mass_open_rel_tol: float = 1.0e-3
    mass_closed_rel_tol: float = 1.0e-3
    mass_transient_rel_tol: float = 1.0e-3
    volume_alpha_rel_tol: float = 1.0e-3
    volume_shallow_rel_tol: float = 1.0e-3
    species_sum_tol: float = 1.0e-5
    steady_momentum_rel_tol: float = 1.0e-2
    steady_energy_rel_tol: float = 1.0e-2
    boundedness_fp_tol: float = 1.0e-4
    boundedness_hard_tol: float = 1.0e-2
    courant_explicit_default: float = 1.0
    courant_implicit_default: float = 5.0
    courant_implicit_warn: float = 1.0
    adaptive_co_lag_factor: float = Field(default=1.25, ge=1.0, le=2.0)
    courant_safety_target: float = 0.8
    pressure_final_res_tol: float = 1.0e-6
    promotion_gamma: float = Field(default=0.85, gt=0.0, lt=1.0)
    nmse_pass_threshold: float = 0.1
    exact_mesh_vertex_tol_m: float = 1.0e-9
    dt_min_scale: float = Field(default=0.01, gt=0.0, lt=1.0)
    dt_max_scale: float = Field(default=2.0, ge=1.0)
    dt_shrink_factors: tuple[float, ...] = (0.5, 0.25, 0.125, 0.05, 0.02, 0.01)
    pfinal_tol_min: float = 1.0e-9
    pfinal_tol_max: float = 1.0e-4
    steady_endtime_max_factor: float = 4.0
    relax_min: float = 0.05
    relax_max: float = 1.0
    mesh_scale_min: float = 0.5
    mesh_scale_max: float = 3.0


class RAGConfig(FrozenConfig):
    enabled: bool = True
    corpus_dir: str = "data/rag_corpus"
    top_k: int = Field(default=4, ge=1, le=20)
    enforce_zero_leakage: bool = True


class AppConfig(FrozenConfig):
    project_root: str = "."
    data_dir: str = "data"
    runs_dir: str = "runs"
    prompt_language: Literal["en", "zh"] = "en"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    openfoam: OpenFOAMConfig = Field(default_factory=OpenFOAMConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (Path(self.project_root).resolve() / p).resolve()

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def runs_path(self) -> Path:
        return self.resolve_path(self.runs_dir)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> AppConfig:
    """Load YAML config and apply environment variable overrides."""
    raw: dict = {}
    base_dir = Path.cwd()
    if path is not None:
        cfg_path = Path(path).resolve()
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        # If config sits inside configs/, default project_root to its parent directory.
        base_dir = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent
    raw.setdefault("project_root", str(base_dir))
    if raw["project_root"] == ".":
        raw["project_root"] = str(base_dir)

    llm_raw = dict(raw.get("llm") or {})
    if os.environ.get("PSC_LLM_PROVIDER"):
        llm_raw["provider"] = os.environ["PSC_LLM_PROVIDER"].strip()
    if os.environ.get("PSC_LLM_MODEL"):
        llm_raw["model"] = os.environ["PSC_LLM_MODEL"].strip()
    if os.environ.get("PSC_LLM_BASE_URL"):
        llm_raw["base_url"] = os.environ["PSC_LLM_BASE_URL"].strip()
    if os.environ.get("PSC_LLM_API_KEY_ENV"):
        llm_raw["api_key_env"] = os.environ["PSC_LLM_API_KEY_ENV"].strip()
    if os.environ.get("PSC_LLM_THINKING_LEVEL"):
        llm_raw["thinking_level"] = os.environ["PSC_LLM_THINKING_LEVEL"].strip()
    if os.environ.get("PSC_LLM_REASONING_EFFORT"):
        llm_raw["reasoning_effort"] = os.environ["PSC_LLM_REASONING_EFFORT"].strip()
    if llm_raw:
        raw["llm"] = llm_raw

    if overrides:
        _deep_merge(raw, overrides)

    return AppConfig.model_validate(raw)


def _deep_merge(target: dict, patch: dict) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value
