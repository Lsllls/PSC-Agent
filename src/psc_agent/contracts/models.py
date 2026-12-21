"""Formal Physical Simulation Contract C = (P, A, O) models enforcing orthogonal permission projection.

Orthogonal permission projection rule (semantic category vs runtime authority):
  - P (continuous physics) & O (output/verification rules) are ALWAYS frozen in x_fix.
  - A (discrete numerical parameters) lock into x_fix whenever provenance is EXPLICIT
    or DERIVED; ONLY (category == A_numerical AND provenance == DEFAULT AND authorized)
    enter the runtime-adjustable projection x_adj.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import Field

from psc_agent._compat import CompatFrozenModel, PYDANTIC_MAJOR_GE_2


class FrozenModel(CompatFrozenModel):
    pass


class ParameterCategory(str, Enum):
    P_PHYSICS = "P_physics"
    A_NUMERICAL = "A_numerical"
    O_OUTPUT = "O_output"


class Provenance(str, Enum):
    EXPLICIT = "EXPLICIT"
    DERIVED = "DERIVED"
    DEFAULT = "DEFAULT"
    UNRESOLVED = "UNRESOLVED"


class ProjectionKind(str, Enum):
    X_FIX = "x_fix"
    X_ADJ = "x_adj"
    BLOCKED = "blocked"


def classify_projection(
    category: ParameterCategory,
    provenance: Provenance,
    registered_in_A: bool = False,
) -> ProjectionKind:
    """Orthogonal permission projection rule."""
    if provenance == Provenance.UNRESOLVED:
        return ProjectionKind.BLOCKED
    if (
        category == ParameterCategory.A_NUMERICAL
        and provenance == Provenance.DEFAULT
        and registered_in_A
    ):
        return ProjectionKind.X_ADJ
    return ProjectionKind.X_FIX


class EvidenceSpan(FrozenModel):
    """Verbatim character span in the original user prompt anchoring an EXPLICIT field."""

    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    verbatim_text: str

    if PYDANTIC_MAJOR_GE_2:
        from pydantic import model_validator

        @model_validator(mode="after")
        def _check_order(self) -> EvidenceSpan:
            if self.char_end < self.char_start:
                raise ValueError("char_end must be >= char_start")
            return self
    else:
        from pydantic import root_validator

        @root_validator
        def _check_order_v1(cls, values: dict[str, Any]) -> dict[str, Any]:
            cs, ce = values.get("char_start", 0), values.get("char_end", 0)
            if ce < cs:
                raise ValueError("char_end must be >= char_start")
            return values


class ContractField(FrozenModel):
    """Single typed, provenance-tagged, SI-annotated contract entry."""

    field_path: str
    category: ParameterCategory
    provenance: Provenance
    registered_in_A: bool = False
    value: Any = None
    raw_value_str: str = ""
    raw_unit: str = ""
    si_dim_vector: tuple[int, int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0, 0)
    evidence_span: EvidenceSpan | None = None
    derivation_rule: str = ""
    source_fields: tuple[str, ...] = ()
    # Optional OpenFOAM dictionary mapping for deterministic AST projection checks
    foam_file: str | None = None
    foam_key_path: str | None = None
    dim_check_pass: bool = True
    span_verified: bool = False
    regex_numeric_verified: bool | None = None
    note: str = ""

    @property
    def projection(self) -> ProjectionKind:
        return classify_projection(self.category, self.provenance, self.registered_in_A)


class NumericalDomainSpec(FrozenModel):
    """Bounded authorized intervals for DEFAULT numerical parameters in A."""

    dt_initial: float | None = None
    dt_min: float | None = None
    dt_max: float | None = None
    dt_shrink_factors: tuple[float, ...] = (0.5, 0.25, 0.125, 0.05, 0.02, 0.01)
    max_co_min: float = 0.05
    max_co_max: float = 5.0
    pfinal_tol_min: float = 1.0e-9
    pfinal_tol_max: float = 1.0e-4
    relax_min: float = 0.05
    relax_max: float = 0.95
    steady_endtime_min: int = 100
    steady_endtime_max: int = 4000
    max_non_ortho_correctors: int = 4
    max_alpha_sub_cycles: int = 8
    mesh_scale_min: float = 0.5
    mesh_scale_max: float = 3.0
    max_cells: int = 2_000_000
    allowed_div_schemes: tuple[str, ...] = (
        "Gauss upwind",
        "Gauss linearUpwind grad(U)",
        "Gauss limitedLinear 1",
        "Gauss limitedLinearV 1",
        "Gauss linear",
        "Gauss vanLeer",
        "Gauss MUSCL",
        "Gauss Minmod",
    )


class ExternalAssetRef(FrozenModel):
    """Read-only non-text external geometry or chemistry asset provided equally to all methods."""

    rel_path: str
    asset_kind: Literal["geometry_mesh", "chemistry_thermo", "prep_dict", "dynamic_mesh", "fv_constraints"]
    sha256: str
    patch_names: tuple[str, ...] = ()
    description: str = ""


class OutputVerificationSpec(FrozenModel):
    """Frozen output and verification rules O."""

    required_fields: tuple[str, ...]
    required_dims: dict[str, tuple[int, int, int, int, int, int, int]] = Field(default_factory=dict)
    export_rho_from_thermo: bool = False
    conservation_law: str
    courant_limit: float = 1.0
    courant_limit_source: Literal["explicit_prompt", "solver_default"] = "solver_default"
    pressure_residual_limit: float = 1.0e-6
    boundedness_fp_tol: float = 1.0e-6
    boundedness_hard_tol: float = 1.0e-2
    mass_rel_tol: float = 1.0e-3
    steady_mom_tol: float = 1.0e-2
    steady_eng_tol: float = 1.0e-2


class AmendRequest(FrozenModel):
    """Structured read-only contract amendment request emitted on locked-parameter infeasibility."""

    case_id: str
    contract_digest: str
    locked_field: str
    current_value: Any
    reason: str
    suggested_action: str
    suggested_interval: str = ""
    requires_human_approval: bool = True


class PSCContract(FrozenModel):
    """Immutable Physical Simulation Contract C = (P, A, O)."""

    schema_version: str = "psc-agent/2.0"
    case_id: str
    track: str
    prompt_language: Literal["en", "zh"] = "en"
    user_prompt: str
    prompt_sha256: str
    solver: str
    spatial_dimension: Literal[2, 3] = 2
    time_regime: Literal["transient_fixed", "transient_adaptive", "steady"]
    turbulence_class: Literal["laminar_none", "RAS", "LES"] = "laminar_none"
    turbulence_model: str = "laminar"
    mesh_coupled_subgrid: bool = False
    domain_topology: Literal["open", "closed"] = "open"
    end_time: float = Field(gt=0.0)
    # Ordered triple components
    fields: tuple[ContractField, ...]
    numerical_domain: NumericalDomainSpec = Field(default_factory=NumericalDomainSpec)
    output_spec: OutputVerificationSpec
    external_assets: tuple[ExternalAssetRef, ...] = ()
    registered_prep_ops: tuple[tuple[str, ...], ...] = ()
    dual_pass_verified: bool = False
    dual_pass_notes: str = ""
    warnings: tuple[str, ...] = ()

    def canonical_json(self) -> str:
        payload = self.model_dump(mode="json")
        return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def fixed_fields(self) -> tuple[ContractField, ...]:
        return tuple(f for f in self.fields if f.projection == ProjectionKind.X_FIX)

    def adjustable_fields(self) -> tuple[ContractField, ...]:
        return tuple(f for f in self.fields if f.projection == ProjectionKind.X_ADJ)

    def unresolved_fields(self) -> tuple[ContractField, ...]:
        return tuple(f for f in self.fields if f.projection == ProjectionKind.BLOCKED)

    def get_field(self, field_path: str) -> ContractField | None:
        for f in self.fields:
            if f.field_path == field_path:
                return f
        return None

    def is_adjustable(self, field_path: str) -> bool:
        f = self.get_field(field_path)
        return f is not None and f.projection == ProjectionKind.X_ADJ

    def is_locked(self, field_path: str) -> bool:
        f = self.get_field(field_path)
        return f is not None and f.projection == ProjectionKind.X_FIX

    def locked_foam_paths(self) -> dict[tuple[str, str], ContractField]:
        """Return mapping `(foam_file, foam_key_path) -> ContractField` for all x_fix bindings."""
        out: dict[tuple[str, str], ContractField] = {}
        for f in self.fixed_fields():
            if f.foam_file and f.foam_key_path:
                out[(f.foam_file, f.foam_key_path)] = f
        return out

    def adjustable_foam_paths(self) -> dict[tuple[str, str], ContractField]:
        out: dict[tuple[str, str], ContractField] = {}
        for f in self.adjustable_fields():
            if f.foam_file and f.foam_key_path:
                out[(f.foam_file, f.foam_key_path)] = f
        return out

    def prompt_summary_for_llm(self) -> dict[str, Any]:
        """Compact JSON summary fed to synthesizer / L1 / L2 agents (zero reference leakage)."""
        return {
            "case_id": self.case_id,
            "contract_sha256": self.sha256,
            "solver": self.solver,
            "spatial_dimension": self.spatial_dimension,
            "time_regime": self.time_regime,
            "turbulence_class": self.turbulence_class,
            "turbulence_model": self.turbulence_model,
            "mesh_coupled_subgrid": self.mesh_coupled_subgrid,
            "domain_topology": self.domain_topology,
            "end_time": self.end_time,
            "x_fix_locked": [
                {
                    "field_path": f.field_path,
                    "provenance": f.provenance.value,
                    "value": f.value,
                    "unit_si_dim": list(f.si_dim_vector),
                    "foam_file": f.foam_file,
                    "foam_key_path": f.foam_key_path,
                }
                for f in self.fixed_fields()
            ],
            "x_adj_authorized": [
                {
                    "field_path": f.field_path,
                    "value": f.value,
                    "foam_file": f.foam_file,
                    "foam_key_path": f.foam_key_path,
                }
                for f in self.adjustable_fields()
            ],
            "numerical_domain": self.numerical_domain.model_dump(mode="json"),
            "output_spec": self.output_spec.model_dump(mode="json"),
            "external_readonly_assets": [
                {
                    "rel_path": a.rel_path,
                    "asset_kind": a.asset_kind,
                    "patch_names": list(a.patch_names),
                    "sha256": a.sha256,
                }
                for a in self.external_assets
            ],
            "registered_prep_ops": [list(op) for op in self.registered_prep_ops],
        }
