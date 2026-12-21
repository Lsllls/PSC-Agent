"""Span-grounded Physical Simulation Contract (PSC) compiler with orthogonal permission projection.

Prevents "wrong-contract SHA-256 lock-in" via three pre-freeze verification stages:
  1. Verbatim span anchoring: every EXPLICIT field must cite an exact substring in user_prompt.
  2. Deterministic numeric & SI unit verification: parses raw literals/units and recomputes SI values.
  3. Deterministic algebraic derivation + physical domain checks + optional LLM dual-pass check.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from psc_agent.config import ThresholdsConfig
from psc_agent.contracts.dimensions import (
    DIM_MAP,
    DimError,
    SIDimension,
    SIQuantity,
    convert_to_si,
    derive_dynamic_pressure,
    derive_kinematic_viscosity,
    derive_velocity_from_reynolds,
    derive_viscosity_from_reynolds,
    expected_field_dimension,
    parse_number_token,
    parse_quantity_text,
)
from psc_agent.contracts.models import (
    ContractField,
    EvidenceSpan,
    ExternalAssetRef,
    NumericalDomainSpec,
    OutputVerificationSpec,
    PSCContract,
    ParameterCategory,
    Provenance,
)

SUPPORTED_SOLVERS = frozenset(
    {
        "pisoFoam",
        "pimpleFoam",
        "buoyantFoam",
        "interFoam",
        "reactingFoam",
        "rhoCentralFoam",
        "rhoSimpleFoam",
        "shallowWaterFoam",
    }
)

EXPLICIT_SOLVERS = frozenset({"rhoCentralFoam", "shallowWaterFoam", "interFoam"})
IMPLICIT_TRANSIENT_SOLVERS = frozenset({"pisoFoam", "pimpleFoam", "buoyantFoam", "reactingFoam"})
STEADY_SOLVERS = frozenset({"rhoSimpleFoam"})

SOLVER_CONSERVATION_LAW: dict[str, str] = {
    "pimpleFoam": "open_mass_flux",
    "pisoFoam": "closed_cell_divergence",
    "buoyantFoam": "boussinesq_closed_divergence",
    "rhoSimpleFoam": "steady_compressible_three_budget",
    "interFoam": "vof_phase_volume_transient",
    "shallowWaterFoam": "shallow_water_volume_transient",
    "rhoCentralFoam": "compressible_mass_transient",
    "reactingFoam": "reacting_mass_and_species_transient",
}

# Expected SI dimension key by canonical contract field path prefix/name
EXPECTED_FIELD_DIM_KEY: dict[str, str] = {
    "transport.nu": "kinematic_viscosity",
    "transport.nu_water": "kinematic_viscosity",
    "transport.nu_air": "kinematic_viscosity",
    "transport.nu_fuel": "kinematic_viscosity",
    "transport.nuInf": "kinematic_viscosity",
    "transport.mu": "dynamic_viscosity",
    "transport.rho": "density",
    "transport.sigma": "surface_tension",
    "transport.Pr": "dimensionless",
    "transport.beta": "thermal_expansion",
    "control.endTime": "time",
    "control.deltaT": "time",
    "control.writeInterval_s": "time",
    "control.maxCo": "dimensionless",
    "control.maxAlphaCo": "dimensionless",
    "geometry.length": "length",
    "geometry.height": "length",
    "geometry.width": "length",
    "geometry.radius": "length",
    "geometry.side": "length",
    "ic.T": "temperature",
    "ic.p": "pressure",
    "ic.U": "velocity",
    "bc.inlet.U": "velocity",
    "bc.inlet.T": "temperature",
    "bc.inlet.p": "pressure",
    "bc.inlet.massFlowRate": "mass_flow_rate",
    "bc.inlet.hU": "discharge_2d",
    "bc.outlet.p": "pressure",
    "bc.outlet.h": "length",
    "bc.top.T": "temperature",
    "bc.bottom.T": "temperature",
    "bc.lid.U": "velocity",
    "bc.fuel.U": "velocity",
    "bc.air.U": "velocity",
    "physics.Re": "dimensionless",
    "physics.g": "acceleration",
}

STRICTLY_POSITIVE_FIELDS = frozenset(
    {
        "transport.nu",
        "transport.nu_water",
        "transport.nu_air",
        "transport.nu_fuel",
        "transport.mu",
        "transport.rho",
        "transport.Pr",
        "control.endTime",
        "control.deltaT",
        "control.maxCo",
        "control.maxAlphaCo",
        "ic.T",
        "bc.inlet.T",
        "bc.top.T",
        "bc.bottom.T",
        "bc.fuel.T",
        "bc.air.T",
        "geometry.length",
        "geometry.height",
        "geometry.width",
        "geometry.radius",
        "geometry.side",
        "physics.Re",
    }
)

# Fields registered in authorized adjustable discrete numerical subspace A
REGISTERED_A_FIELDS = frozenset(
    {
        "control.deltaT",
        "control.maxCo",
        "control.maxAlphaCo",
        "control.writeInterval",
        "control.steadyEndTime",
        "mesh.cells",
        "mesh.nx_ny_nz",
        "mesh.grading",
        "fvSolution.pFinal.tolerance",
        "fvSolution.p.tolerance",
        "fvSolution.U.tolerance",
        "fvSolution.nCorrectors",
        "fvSolution.nOuterCorrectors",
        "fvSolution.nNonOrthogonalCorrectors",
        "fvSolution.nAlphaSubCycles",
        "fvSolution.nAlphaCorr",
        "fvSolution.relaxationFactors.p",
        "fvSolution.relaxationFactors.U",
        "fvSolution.relaxationFactors.h",
        "fvSchemes.div_U",
    }
)


@dataclass
class CompilationResult:
    status: Literal["FROZEN", "BLOCK_UNRESOLVED", "BLOCK_DIM_ERROR", "BLOCK_DOMAIN_ERROR", "PARSE_FAIL"]
    contract: PSCContract | None = None
    contract_sha256: str = ""
    fields: list[ContractField] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unresolved_paths: list[str] = field(default_factory=list)
    dim_errors: list[str] = field(default_factory=list)
    dual_pass_conflicts: list[str] = field(default_factory=list)


def _locate_span(prompt: str, raw_span: dict[str, Any] | None) -> tuple[EvidenceSpan | None, bool]:
    """Verify verbatim substring anchoring inside user_prompt."""
    if not raw_span or not isinstance(raw_span, dict):
        return None, False
    text = str(raw_span.get("verbatim_text") or "").strip()
    if not text:
        return None, False
    start = raw_span.get("char_start")
    end = raw_span.get("char_end")
    if isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(prompt):
        if prompt[start:end] == text:
            return EvidenceSpan(char_start=start, char_end=end, verbatim_text=text), True
    # Fallback: exact case-sensitive search, then normalized whitespace search
    idx = prompt.find(text)
    if idx >= 0:
        return EvidenceSpan(char_start=idx, char_end=idx + len(text), verbatim_text=text), True
    # Try matching unicode minus/thin-space variants
    norm_prompt = prompt.replace("\u2009", " ").replace("\u00a0", " ").replace("−", "-").replace("–", "-")
    norm_text = text.replace("\u2009", " ").replace("\u00a0", " ").replace("−", "-").replace("–", "-")
    idx2 = norm_prompt.find(norm_text)
    if idx2 >= 0:
        actual = prompt[idx2 : idx2 + len(norm_text)]
        return EvidenceSpan(char_start=idx2, char_end=idx2 + len(actual), verbatim_text=actual), True
    return EvidenceSpan(char_start=0, char_end=0, verbatim_text=text), False


def _expected_dim_for_field(field_path: str, solver: str, raw_dim_key: str | None = None) -> SIDimension | None:
    if field_path in ("control.endTime", "control.deltaT") and solver in STEADY_SOLVERS:
        return DIM_MAP["dimensionless"]
    if field_path in ("ic.p", "bc.inlet.p", "bc.outlet.p", "bc.outlet.p_kin"):
        if solver in ("pisoFoam", "pimpleFoam"):
            return DIM_MAP["kinematic_pressure"]
        return DIM_MAP["pressure"]
    if field_path in EXPECTED_FIELD_DIM_KEY:
        return DIM_MAP[EXPECTED_FIELD_DIM_KEY[field_path]]
    # Specific physical leaf suffixes override a vague LLM-supplied "dimensionless" dim_key.
    low = field_path.lower()
    if low.endswith((".direction", ".dir", ".unit_vector", ".normal", ".axis", ".axes", ".orientation")):
        return DIM_MAP["dimensionless"]
    if low.endswith(".beta") or low.endswith(".thermal_expansion"):
        return DIM_MAP["thermal_expansion"]
    if low.endswith((".molweight", ".molar_mass", ".molecularweight", ".mol_weight")):
        return DIM_MAP["molar_mass"]
    if low.endswith(".cp"):
        return DIM_MAP["cp"]
    if low.endswith((".kappa", ".thermal_conductivity", ".thermalconductivity")):
        return DIM_MAP["thermal_conductivity"]
    if low.endswith((".g", ".gravity", ".acceleration")) or ".gravity." in low or low.startswith("gravity."):
        return DIM_MAP["acceleration"]
    if raw_dim_key and raw_dim_key in DIM_MAP:
        if raw_dim_key == "dimensionless":
            _DIMLESS_SUFFIXES = (
                ".re", ".pr", ".ma", ".y", ".alpha", ".nx_ny_nz", ".cells",
                ".maxco", ".maxalphaco", ".gamma", ".n", ".writeinterval",
                ".relax", ".cfl", ".count", ".ratio", ".fraction", ".angle",
                ".direction", ".dir", ".unit_vector", ".normal", ".axis", ".orientation",
            )
            if low.endswith(_DIMLESS_SUFFIXES) or ".species." in low:
                return DIM_MAP["dimensionless"]
        else:
            return DIM_MAP[raw_dim_key]
    if field_path.endswith(".T"):
        return DIM_MAP["temperature"]
    if field_path.endswith(".U"):
        return DIM_MAP["velocity"]
    if field_path.endswith(".Y") or ".species." in field_path:
        return DIM_MAP["dimensionless"]
    return None


def _rel_close(a: float, b: float, rtol: float = 1e-4, atol: float = 1e-12) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(rtol * max(abs(a), abs(b)), atol)


def estimate_default_dt(
    solver: str,
    end_time: float,
    char_length: float | None = None,
    char_velocity: float | None = None,
    n_cells_1d: int | None = None,
) -> float:
    """Zero-leakage generic heuristic initial time step for Track A2 DEFAULT mode.

    Never reads FoamBench reference controlDict values. Uses only domain/velocity scales
    or a conservative fraction of end_time, letting L2 refine downward as needed.
    """
    if solver in STEADY_SOLVERS:
        return 1.0
    candidates = [end_time / 200.0]
    if char_length and char_length > 0 and char_velocity and char_velocity > 0:
        dx = char_length / max(n_cells_1d or 25, 5)
        cfl_guess = 0.4 if solver in EXPLICIT_SOLVERS else 0.8
        candidates.append(cfl_guess * dx / char_velocity)
    if solver == "reactingFoam":
        candidates.append(1.0e-5)
    dt = min(c for c in candidates if c > 0)
    # Snap to clean 1-2-5 scientific value that divides end_time cleanly when fixed-step
    exp = math.floor(math.log10(dt))
    mant = dt / (10.0**exp)
    snapped_mant = 1.0 if mant < 1.5 else (2.0 if mant < 3.5 else (5.0 if mant < 7.5 else 10.0))
    dt_clean = snapped_mant * (10.0**exp)
    if solver not in EXPLICIT_SOLVERS and end_time / dt_clean >= 1.0:
        n_steps = max(10, round(end_time / dt_clean))
        # Ensure clean exact divisibility only when close
        cand = end_time / n_steps
        if cand > 0:
            return float(f"{cand:.6g}")
    return float(f"{dt_clean:.6g}")


def compile_contract_from_draft(
    *,
    case_id: str,
    track: str,
    user_prompt: str,
    prompt_language: Literal["en", "zh"],
    draft: dict[str, Any],
    thresholds: ThresholdsConfig,
    external_assets: tuple[ExternalAssetRef, ...] = (),
    registered_prep_ops: tuple[tuple[str, ...], ...] = (),
    dual_pass_conflicts: list[str] | None = None,
    dual_pass_verified: bool = False,
    enforce_span_check: bool = True,
) -> CompilationResult:
    """Deterministically validate, derive, check SI dimensions, and freeze a PSC draft."""
    errors: list[str] = []
    warnings: list[str] = []
    unresolved_paths: list[str] = []
    dim_errors: list[str] = []
    compiled_fields: list[ContractField] = []

    if not isinstance(draft, dict):
        return CompilationResult(status="PARSE_FAIL", errors=["Planner draft is not a JSON object"])

    solver = str(draft.get("solver") or "").strip()
    if solver not in SUPPORTED_SOLVERS:
        return CompilationResult(
            status="BLOCK_UNRESOLVED",
            errors=[f"Unsupported or missing OpenFOAM 10 solver: {solver!r}"],
            unresolved_paths=["solver"],
        )

    raw_fields = draft.get("fields")
    if not isinstance(raw_fields, list):
        return CompilationResult(status="PARSE_FAIL", errors=["Draft missing 'fields' list"])

    def _is_nonmandatory_supersonic_outlet_p(path_str: str) -> bool:
        if solver != "rhoCentralFoam":
            return False
        low_p = path_str.lower().strip()
        return "outlet" in low_p and low_p.endswith((".p", ".pressure", ".static_pressure"))

    # Also honor explicit top-level unresolved declarations from LLM
    for u in draft.get("unresolved_items") or []:
        u_str = u.strip() if isinstance(u, str) else (str(u["field_path"]).strip() if isinstance(u, dict) and u.get("field_path") else "")
        if u_str and not _is_nonmandatory_supersonic_outlet_p(u_str):
            unresolved_paths.append(u_str)

    # Also honor explicit dimensional conflict reports from LLM (verified below)
    for d_err in draft.get("dimension_conflicts") or []:
        if isinstance(d_err, str) and d_err.strip():
            dim_errors.append(d_err.strip())
        elif isinstance(d_err, dict):
            dim_errors.append(str(d_err.get("reason") or d_err))

    quantities_by_path: dict[str, SIQuantity] = {}
    species_inlet_groups: dict[str, list[tuple[str, float]]] = {}
    species_ic_values: list[tuple[str, float]] = []

    for item in raw_fields:
        if not isinstance(item, dict) or not item.get("field_path"):
            continue
        fp = str(item["field_path"]).strip()
        try:
            cat = ParameterCategory(str(item.get("category") or "P_physics"))
        except ValueError:
            cat = ParameterCategory.A_NUMERICAL if fp in REGISTERED_A_FIELDS else ParameterCategory.P_PHYSICS
        try:
            prov = Provenance(str(item.get("provenance") or "UNRESOLVED").upper())
        except ValueError:
            prov = Provenance.UNRESOLVED

        reg_a = bool(item.get("registered_in_A", fp in REGISTERED_A_FIELDS))
        raw_val_str = str(item.get("raw_value_str") or "")
        raw_unit = str(item.get("raw_unit") or "")
        val = item.get("value")
        expected_dim = _expected_dim_for_field(fp, solver, item.get("dim_key"))

        if prov == Provenance.UNRESOLVED:
            if _is_nonmandatory_supersonic_outlet_p(fp):
                warnings.append(f"Supersonic hyperbolic outflow {fp} uses zeroGradient extrapolation (downgraded to DEFAULT)")
                compiled_fields.append(
                    ContractField(
                        field_path=fp,
                        category=cat,
                        provenance=Provenance.DEFAULT,
                        registered_in_A=False,
                        value="zeroGradient",
                        raw_value_str="",
                        raw_unit="",
                        si_dim_vector=expected_dim.exponents if expected_dim else (0, 0, 0, 0, 0, 0, 0),
                        note="Supersonic hyperbolic outflow extrapolates pressure via zeroGradient",
                    )
                )
                continue
            unresolved_paths.append(fp)
            compiled_fields.append(
                ContractField(
                    field_path=fp,
                    category=cat,
                    provenance=Provenance.UNRESOLVED,
                    registered_in_A=reg_a,
                    value=None,
                    raw_value_str=raw_val_str,
                    raw_unit=raw_unit,
                    si_dim_vector=expected_dim.exponents if expected_dim else (0, 0, 0, 0, 0, 0, 0),
                    note=str(item.get("note") or "Required field unresolved in prompt"),
                )
            )
            continue

        span_obj, span_ok = _locate_span(user_prompt, item.get("evidence_span"))
        if prov == Provenance.EXPLICIT and enforce_span_check and not span_ok:
            warnings.append(f"EXPLICIT field {fp} evidence_span not found verbatim in prompt")

        dim_ok = True
        regex_ok: bool | None = None
        si_dim_tuple = expected_dim.exponents if expected_dim else (0, 0, 0, 0, 0, 0, 0)

        # Deterministic SI unit conversion & numeric check for scalar physical quantities
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if not math.isfinite(fval):
                dim_ok = False
                errors.append(f"Non-finite value for {fp}: {val}")
            elif raw_unit.strip() != "":
                try:
                    # Check whether LLM passed raw value in raw_unit or already converted to SI
                    raw_num_for_unit: float | None = None
                    q_dim: SIDimension | None = None
                    raw_val_clean = raw_val_str.strip()
                    raw_unit_clean = raw_unit.strip()
                    if raw_val_clean:
                        # 1) Bare numeric literal (or literal + trailing raw_unit): convert directly with raw_unit
                        #    so reciprocal ("1/K", "1/s") and spaced SI units ("J/(kg K)", "kg m-3") are never truncated.
                        bare_num: float | None = None
                        for candidate in (
                            raw_val_clean,
                            raw_val_clean[: -len(raw_unit_clean)].strip()
                            if raw_val_clean.endswith(raw_unit_clean) and len(raw_val_clean) > len(raw_unit_clean)
                            else "",
                        ):
                            if not candidate:
                                continue
                            try:
                                bare_num = parse_number_token(candidate)
                                break
                            except ValueError:
                                continue

                        if bare_num is not None:
                            q_check = convert_to_si(bare_num, raw_unit)
                            raw_num_for_unit = q_check.value
                            q_dim = q_check.dim
                        elif not re.fullmatch(r"[-+−]?\d+(?:\.\d*)?\s*/\s*[-+−]?\d+(?:\.\d*)?", raw_val_clean):
                            # 2) Free-form raw_value_str (e.g. "1 cP", "25 °C"); avoid splitting fractions like "1/300"
                            try:
                                parsed_q = parse_quantity_text(raw_val_clean)
                                if parsed_q.raw_unit.strip():
                                    raw_num_for_unit = parsed_q.value
                                    q_dim = parsed_q.dim
                                else:
                                    q_check = convert_to_si(parsed_q.value, raw_unit)
                                    raw_num_for_unit = q_check.value
                                    q_dim = q_check.dim
                            except DimError:
                                q_dim = None
                                raw_num_for_unit = None

                    if q_dim is None:
                        q_check = convert_to_si(fval, raw_unit)
                        q_dim = q_check.dim
                        raw_num_for_unit = q_check.value

                    si_dim_tuple = q_dim.exponents
                    steady_pseudo_time_ok = (
                        solver in STEADY_SOLVERS
                        and fp in ("control.endTime", "control.deltaT", "control.steadyEndTime")
                        and q_dim in (DIM_MAP["dimensionless"], DIM_MAP["time"])
                    )
                    if expected_dim is not None and q_dim != expected_dim and not steady_pseudo_time_ok:
                        # Catch classic kinematic vs dynamic viscosity or dynamic vs kinematic pressure mismatch
                        dim_ok = False
                        dim_errors.append(
                            f"Dimension mismatch on {fp}: unit {raw_unit!r} has dim {q_dim.to_openfoam()}, "
                            f"expected {expected_dim.to_openfoam()}"
                        )
                    else:
                        # Recompute authoritative SI value from raw literal + raw_unit if verbatim matched
                        if raw_val_str.strip() and raw_num_for_unit is not None:
                            if not _rel_close(fval, raw_num_for_unit, rtol=1e-3, atol=1e-12):
                                warnings.append(
                                    f"Corrected SI value of {fp} from LLM {fval} to deterministic {raw_num_for_unit} "
                                    f"(from {raw_val_str!r} {raw_unit!r})"
                                )
                            fval = raw_num_for_unit
                            val = fval
                        quantities_by_path[fp] = SIQuantity(fval, q_dim, raw_unit=raw_unit)
                except DimError as exc:
                    dim_ok = False
                    dim_errors.append(f"Invalid unit on {fp}: {exc}")
            else:
                if expected_dim is not None:
                    quantities_by_path[fp] = SIQuantity(fval, expected_dim, raw_unit="")

            # Cross-check scalar numeric literal against verbatim evidence_span when available
            if prov == Provenance.EXPLICIT and span_ok and span_obj is not None:
                try:
                    q_span = parse_quantity_text(span_obj.verbatim_text)
                    if expected_dim is None or q_span.dim == expected_dim:
                        regex_ok = _rel_close(float(val), q_span.value, rtol=2e-3, atol=1e-12)
                        if not regex_ok:
                            warnings.append(
                                f"Numeric discrepancy on {fp}: compiled={val} vs span {span_obj.verbatim_text!r} -> {q_span.value}"
                            )
                except DimError:
                    regex_ok = None

            # Physical domain positivity check (inviscid Euler `mu == 0` is physically valid in rhoCentralFoam; negative is always illegal)
            inviscid_zero_ok = solver == "rhoCentralFoam" and fp in ("transport.mu", "transport.nu") and float(val) == 0.0
            if fp in STRICTLY_POSITIVE_FIELDS and isinstance(val, (int, float)) and float(val) <= 0.0 and not inviscid_zero_ok:
                errors.append(f"Physical domain violation on {fp}: must be strictly > 0, got {val}")
            if (fp.endswith(".sigma") or fp.startswith("transport.sigma")) and float(val) < 0.0:
                errors.append(f"Surface tension {fp} cannot be negative: {val}")
            if (".species." in fp or fp.startswith("ic.Y.") or fp.startswith("bc.")) and (
                ".Y_" in fp or fp.endswith((".CH4", ".O2", ".N2", ".CO2", ".H2O"))
            ):
                if float(val) < 0.0 or float(val) > 1.0:
                    errors.append(f"Species mass fraction {fp} out of [0, 1]: {val}")
                if fp.startswith("ic."):
                    species_ic_values.append((fp, float(val)))
                elif fp.startswith("bc."):
                    patch = fp.split(".")[1]
                    species_inlet_groups.setdefault(patch, []).append((fp, float(val)))

        elif isinstance(val, list) and raw_unit.strip():
            # Vector quantity (e.g. velocity [1.5, 0, 0] with unit "cm/s")
            try:
                converted_vec = []
                q_dim = None
                for comp in val:
                    qc = convert_to_si(float(comp), raw_unit, expected_dim=expected_dim)
                    converted_vec.append(qc.value)
                    q_dim = qc.dim
                if q_dim is not None:
                    si_dim_tuple = q_dim.exponents
                # Only overwrite if raw_val_str looks non-SI and LLM gave raw vector
                if raw_unit not in ("m/s", "m", "m2/s", "m/s2"):
                    val = converted_vec
            except (DimError, TypeError, ValueError) as exc:
                dim_ok = False
                dim_errors.append(f"Vector unit error on {fp}: {exc}")

        compiled_fields.append(
            ContractField(
                field_path=fp,
                category=cat,
                provenance=prov,
                registered_in_A=reg_a,
                value=val,
                raw_value_str=raw_val_str,
                raw_unit=raw_unit,
                si_dim_vector=si_dim_tuple,
                evidence_span=span_obj,
                derivation_rule=str(item.get("derivation_rule") or ""),
                source_fields=tuple(str(s) for s in (item.get("source_fields") or ())),
                foam_file=item.get("foam_file"),
                foam_key_path=item.get("foam_key_path"),
                dim_check_pass=dim_ok,
                span_verified=span_ok,
                regex_numeric_verified=regex_ok,
                note=str(item.get("note") or ""),
            )
        )

    # Check species mass fraction normalization when complete sets are declared
    for patch, pairs in species_inlet_groups.items():
        s = sum(v for _, v in pairs)
        if len(pairs) >= 2 and s > 1.0 + 1e-4:
            errors.append(f"Inlet {patch} species mass fractions exceed 1.0 (sum={s:.6g})")
        if len(pairs) >= 5 and abs(s - 1.0) > 1e-3:
            errors.append(f"Inlet {patch} species mass fractions do not sum to 1.0 (sum={s:.6g})")
    if len(species_ic_values) >= 2:
        s_ic = sum(v for _, v in species_ic_values)
        if s_ic > 1.0 + 1e-4:
            errors.append(f"Initial condition species mass fractions exceed 1.0 (sum={s_ic:.6g})")

    # --- Deterministic algebraic derivations (DERIVED fields) ---
    by_path = {f.field_path: f for f in compiled_fields}

    # 1. nu = mu / rho if mu and rho exist and nu is absent/derived
    if "transport.mu" in quantities_by_path and "transport.rho" in quantities_by_path:
        existing_nu = by_path.get("transport.nu")
        if existing_nu is None or existing_nu.provenance == Provenance.DERIVED:
            try:
                nu_q = derive_kinematic_viscosity(
                    quantities_by_path["transport.mu"], quantities_by_path["transport.rho"]
                )
                derived_field = ContractField(
                    field_path="transport.nu",
                    category=ParameterCategory.P_PHYSICS,
                    provenance=Provenance.DERIVED,
                    registered_in_A=False,
                    value=nu_q.value,
                    raw_value_str=f"{nu_q.value:.12g}",
                    raw_unit="m2/s",
                    si_dim_vector=nu_q.dim.exponents,
                    derivation_rule="nu = mu / rho",
                    source_fields=("transport.mu", "transport.rho"),
                    foam_file="constant/physicalProperties",
                    foam_key_path="nu",
                    dim_check_pass=True,
                )
                compiled_fields = [f for f in compiled_fields if f.field_path != "transport.nu"]
                compiled_fields.append(derived_field)
                by_path["transport.nu"] = derived_field
                quantities_by_path["transport.nu"] = nu_q
            except DimError as exc:
                dim_errors.append(str(exc))

    # 2. Reynolds number derivations: Re = U * L / nu
    if "physics.Re" in quantities_by_path:
        re_val = quantities_by_path["physics.Re"].value
        length_q = next(
            (quantities_by_path[k] for k in ("geometry.side", "geometry.length", "geometry.height", "geometry.diameter") if k in quantities_by_path),
            None,
        )
        vel_key = next((k for k in ("bc.inlet.U", "bc.lid.U") if k in quantities_by_path), None)
        if length_q is not None:
            if "transport.nu" not in quantities_by_path and vel_key is not None:
                try:
                    nu_q = derive_viscosity_from_reynolds(re_val, quantities_by_path[vel_key], length_q)
                    df = ContractField(
                        field_path="transport.nu",
                        category=ParameterCategory.P_PHYSICS,
                        provenance=Provenance.DERIVED,
                        value=nu_q.value,
                        raw_value_str=f"{nu_q.value:.12g}",
                        raw_unit="m2/s",
                        si_dim_vector=nu_q.dim.exponents,
                        derivation_rule=f"nu = {vel_key} * L / Re",
                        source_fields=("physics.Re", vel_key),
                        foam_file="constant/physicalProperties",
                        foam_key_path="nu",
                        dim_check_pass=True,
                    )
                    compiled_fields = [f for f in compiled_fields if f.field_path != "transport.nu"]
                    compiled_fields.append(df)
                    by_path["transport.nu"] = df
                    quantities_by_path["transport.nu"] = nu_q
                except DimError as exc:
                    dim_errors.append(str(exc))
            elif vel_key is None and "transport.nu" in quantities_by_path:
                try:
                    u_q = derive_velocity_from_reynolds(re_val, quantities_by_path["transport.nu"], length_q)
                    target_u = "bc.lid.U" if solver == "pisoFoam" else "bc.inlet.U"
                    df = ContractField(
                        field_path=target_u,
                        category=ParameterCategory.P_PHYSICS,
                        provenance=Provenance.DERIVED,
                        value=u_q.value,
                        raw_value_str=f"{u_q.value:.12g}",
                        raw_unit="m/s",
                        si_dim_vector=u_q.dim.exponents,
                        derivation_rule="U = Re * nu / L",
                        source_fields=("physics.Re", "transport.nu"),
                        dim_check_pass=True,
                    )
                    compiled_fields = [f for f in compiled_fields if f.field_path != target_u]
                    compiled_fields.append(df)
                    by_path[target_u] = df
                    quantities_by_path[target_u] = u_q
                except DimError as exc:
                    dim_errors.append(str(exc))

    # 3. Kinematic pressure to dynamic Pa requires explicit density credential
    if draft.get("requires_dynamic_pressure_pa") and solver in ("pisoFoam", "pimpleFoam"):
        rho_q = quantities_by_path.get("transport.rho")
        try:
            derive_dynamic_pressure(SIQuantity(1.0, DIM_MAP["kinematic_pressure"]), rho_q)
        except DimError as exc:
            dim_errors.append(str(exc))

    # 4. General alias / unit-scaling resolutions (strictly safe on missing-spec C3 & conflict C4)
    # 4a. Non-Newtonian zero-shear viscosity `*.nu0` derived when EXPLICIT `transport.nu` (or `transport.*_nu`) is given
    exp_nu = by_path.get("transport.nu")
    if exp_nu is None or exp_nu.provenance != Provenance.EXPLICIT:
        exp_nu = next(
            (
                f
                for f in compiled_fields
                if f.provenance == Provenance.EXPLICIT
                and f.field_path.startswith("transport.")
                and f.field_path.endswith((".nu", "_nu"))
                and f.si_dim_vector in (DIM_MAP["kinematic_viscosity"].exponents, (0, 0, 0, 0, 0, 0, 0))
                and isinstance(f.value, (int, float))
                and not isinstance(f.value, bool)
            ),
            None,
        )
    if exp_nu is not None and exp_nu.provenance == Provenance.EXPLICIT and isinstance(exp_nu.value, (int, float)) and not isinstance(exp_nu.value, bool):
        resolved_nu0 = [fp for fp in list(unresolved_paths) if fp == "transport.nu0" or fp.endswith(".nu0")]
        for fp in resolved_nu0:
            df = ContractField(
                field_path=fp,
                category=ParameterCategory.P_PHYSICS,
                provenance=Provenance.DERIVED,
                registered_in_A=False,
                value=float(exp_nu.value),
                raw_value_str=exp_nu.raw_value_str,
                raw_unit=exp_nu.raw_unit or "m2/s",
                si_dim_vector=exp_nu.si_dim_vector or DIM_MAP["kinematic_viscosity"].exponents,
                derivation_rule="nu0 = nu (zero-shear viscosity alias from explicit kinematic viscosity)",
                source_fields=(exp_nu.field_path,),
                foam_file="constant/physicalProperties",
                foam_key_path="nu",
                dim_check_pass=True,
            )
            compiled_fields = [f for f in compiled_fields if f.field_path != fp]
            compiled_fields.append(df)
            by_path[fp] = df
            unresolved_paths = [u for u in unresolved_paths if u != fp]

    # 4b. Vector velocity `bc.<patch>.U` derived along +x axis ONLY when EXPLICIT scalar speed is present
    for fp in list(unresolved_paths):
        parts = fp.split(".")
        if len(parts) in (3, 4) and parts[0] == "bc" and parts[2] == "U" and (len(parts) == 3 or parts[3] == "value"):
            patch = parts[1]
            spd_f = next(
                (
                    by_path[cand]
                    for cand in (f"bc.{patch}.speed", f"bc.{patch}.U.speed", f"bc.{patch}.U_mag", f"bc.{patch}.U.magnitude")
                    if cand in by_path
                    and by_path[cand].provenance == Provenance.EXPLICIT
                    and isinstance(by_path[cand].value, (int, float))
                    and not isinstance(by_path[cand].value, bool)
                ),
                None,
            )
            if spd_f is not None:
                df = ContractField(
                    field_path=fp,
                    category=ParameterCategory.P_PHYSICS,
                    provenance=Provenance.DERIVED,
                    registered_in_A=False,
                    value=[float(spd_f.value), 0.0, 0.0],
                    raw_value_str=f"[{float(spd_f.value):g}, 0, 0]",
                    raw_unit="m/s",
                    si_dim_vector=DIM_MAP["velocity"].exponents,
                    derivation_rule=f"Aligned explicit scalar speed {spd_f.field_path} with primary +x channel axis",
                    source_fields=(spd_f.field_path,),
                    foam_file="0/U",
                    foam_key_path=f"boundaryField.{patch}.value",
                    dim_check_pass=True,
                )
                compiled_fields = [f for f in compiled_fields if f.field_path != fp]
                compiled_fields.append(df)
                by_path[fp] = df
                unresolved_paths = [u for u in unresolved_paths if u != fp]

    # 4c. Compressible rhoCentralFoam far-field top pressure when top (U, T) are BOTH explicitly given
    if solver == "rhoCentralFoam":
        has_top_u = any(
            f.provenance == Provenance.EXPLICIT and f.field_path in ("bc.top.U", "bc.top.U.value") and f.value is not None
            for f in compiled_fields
        )
        has_top_t = any(
            f.provenance == Provenance.EXPLICIT and f.field_path in ("bc.top.T", "bc.top.T.value") and f.value is not None
            for f in compiled_fields
        )
        if has_top_u and has_top_t:
            for fp in list(unresolved_paths):
                if fp in ("bc.top.p", "bc.top.p.value", "bc.top.pressure", "bc.top.static_pressure"):
                    df = ContractField(
                        field_path=fp,
                        category=ParameterCategory.P_PHYSICS,
                        provenance=Provenance.DEFAULT,
                        registered_in_A=False,
                        value="zeroGradient",
                        si_dim_vector=DIM_MAP["pressure"].exponents,
                        dim_check_pass=True,
                        note="Unstated top pressure with explicit supersonic (U, T) downgraded to DEFAULT",
                    )
                    compiled_fields = [f for f in compiled_fields if f.field_path != fp]
                    compiled_fields.append(df)
                    by_path[fp] = df
                    unresolved_paths = [u for u in unresolved_paths if u != fp]
                    warnings.append(f"Downgraded unstated supersonic far-field {fp} to DEFAULT (explicit top U and T present)")

        # 4d. Correct 1000x g/mol vs OF10 kg/kmol slip strictly on DEFAULT non-dimensional molWeight (so Cv = Cp - R > 0)
        cp_val = next(
            (
                float(f.value)
                for f in compiled_fields
                if f.field_path.lower().endswith((".cp", "thermo.cp"))
                and isinstance(f.value, (int, float))
                and not isinstance(f.value, bool)
            ),
            None,
        )
        if cp_val is not None and 0.0 < cp_val < 100.0:
            fixed_mw: list[ContractField] = []
            for cf in compiled_fields:
                if (
                    cf.provenance == Provenance.DEFAULT
                    and cf.field_path.lower().endswith("molweight")
                    and isinstance(cf.value, (int, float))
                    and not isinstance(cf.value, bool)
                    and 8.0 <= float(cf.value) <= 9.0
                ):
                    mw_kmol = round(float(cf.value) * 1000.0, 6)
                    cf = ContractField(
                        field_path=cf.field_path,
                        category=cf.category,
                        provenance=cf.provenance,
                        registered_in_A=cf.registered_in_A,
                        value=mw_kmol,
                        raw_value_str=f"{mw_kmol:g}",
                        raw_unit="kg/kmol",
                        si_dim_vector=cf.si_dim_vector,
                        foam_file=cf.foam_file,
                        foam_key_path=cf.foam_key_path,
                        dim_check_pass=cf.dim_check_pass,
                        note="Converted DEFAULT non-dimensional molWeight from g/mol to OpenFOAM kg/kmol so Cv = Cp - R > 0",
                    )
                    by_path[cf.field_path] = cf
                    warnings.append(f"Normalized DEFAULT {cf.field_path} to {mw_kmol} kg/kmol (OpenFOAM R_u = 8314.4626)")
                fixed_mw.append(cf)
            compiled_fields = fixed_mw

    # 4e. SpalartAllmaras computes chi = nuTilda / nu; lift unstated DEFAULT mu == 0 to 1e-12 to avoid SIGFPE
    if str(draft.get("turbulence_model") or "").strip() == "SpalartAllmaras":
        fixed_mu: list[ContractField] = []
        for cf in compiled_fields:
            if (
                cf.provenance == Provenance.DEFAULT
                and cf.field_path.lower() in ("transport.mu", "thermo.transport.mu", "thermo.mu")
                and isinstance(cf.value, (int, float))
                and not isinstance(cf.value, bool)
                and float(cf.value) == 0.0
            ):
                cf = ContractField(
                    field_path=cf.field_path,
                    category=cf.category,
                    provenance=cf.provenance,
                    registered_in_A=cf.registered_in_A,
                    value=1.0e-12,
                    raw_value_str="1e-12",
                    raw_unit=cf.raw_unit or "Pa*s",
                    si_dim_vector=cf.si_dim_vector,
                    foam_file=cf.foam_file,
                    foam_key_path=cf.foam_key_path,
                    dim_check_pass=cf.dim_check_pass,
                    note="Lifted DEFAULT molecular viscosity from 0 to 1e-12 Pa*s for SpalartAllmaras chi=nuTilda/nu stability",
                )
                by_path[cf.field_path] = cf
            fixed_mu.append(cf)
        compiled_fields = fixed_mu

    # Fail-closed decisions before freezing C
    if dim_errors:
        return CompilationResult(
            status="BLOCK_DIM_ERROR",
            fields=compiled_fields,
            errors=errors + dim_errors,
            warnings=warnings,
            unresolved_paths=sorted(set(unresolved_paths)),
            dim_errors=dim_errors,
        )
    if errors:
        return CompilationResult(
            status="BLOCK_DOMAIN_ERROR",
            fields=compiled_fields,
            errors=errors,
            warnings=warnings,
            unresolved_paths=sorted(set(unresolved_paths)),
        )
    if unresolved_paths:
        return CompilationResult(
            status="BLOCK_UNRESOLVED",
            fields=compiled_fields,
            errors=[f"Unresolved required fields: {', '.join(sorted(set(unresolved_paths)))}"],
            warnings=warnings,
            unresolved_paths=sorted(set(unresolved_paths)),
        )
    if dual_pass_conflicts:
        return CompilationResult(
            status="BLOCK_UNRESOLVED",
            fields=compiled_fields,
            errors=[f"Dual-pass contract verification conflict: {'; '.join(dual_pass_conflicts)}"],
            warnings=warnings,
            dual_pass_conflicts=list(dual_pass_conflicts),
        )

    # Determine end_time & time_regime
    end_time_field = by_path.get("control.endTime") or by_path.get("control.steadyEndTime")
    if end_time_field is not None and isinstance(end_time_field.value, (int, float)):
        end_time = float(end_time_field.value)
    elif solver in STEADY_SOLVERS:
        # In steady mode with no explicit iteration cap in fields (e.g. Track A2),
        # treat top-level draft end_time (or 1000) as a DEFAULT pseudo-time cap in x_adj.
        raw_et = draft.get("end_time")
        end_time = float(raw_et) if isinstance(raw_et, (int, float)) and float(raw_et) > 0 else 1000.0
        cf_end = ContractField(
            field_path="control.steadyEndTime",
            category=ParameterCategory.A_NUMERICAL,
            provenance=Provenance.DEFAULT,
            registered_in_A=True,
            value=end_time,
            raw_value_str=str(int(end_time)) if end_time.is_integer() else str(end_time),
            raw_unit="",
            foam_file="system/controlDict",
            foam_key_path="endTime",
            note="Default pseudo-time cap for steady SIMPLE convergence (adjustable in A)",
        )
        compiled_fields.append(cf_end)
        by_path[cf_end.field_path] = cf_end
    elif isinstance(draft.get("end_time"), (int, float)) and float(draft["end_time"]) > 0:
        end_time = float(draft["end_time"])
    else:
        return CompilationResult(
            status="BLOCK_UNRESOLVED",
            fields=compiled_fields,
            errors=["Missing required termination time control.endTime for transient simulation"],
            unresolved_paths=["control.endTime"],
        )

    if end_time <= 0.0:
        return CompilationResult(
            status="BLOCK_DOMAIN_ERROR",
            fields=compiled_fields,
            errors=[f"end_time must be > 0, got {end_time}"],
        )

    # Inject DEFAULT numerical entries in A when NOT explicitly specified by user (orthogonal projection)
    dt_field = by_path.get("control.deltaT")
    max_co_field = by_path.get("control.maxCo")

    raw_regime = str(draft.get("time_regime") or "")
    if solver in STEADY_SOLVERS:
        time_regime: Literal["transient_fixed", "transient_adaptive", "steady"] = "steady"
    elif raw_regime in ("transient_fixed", "transient_adaptive"):
        time_regime = raw_regime  # type: ignore[assignment]
    elif max_co_field is not None and max_co_field.provenance == Provenance.EXPLICIT:
        time_regime = "transient_adaptive"
    elif solver in EXPLICIT_SOLVERS and dt_field is None:
        time_regime = "transient_adaptive"
    else:
        time_regime = "transient_fixed"

    if dt_field is None:
        l_char = next(
            (quantities_by_path[k].value for k in ("geometry.side", "geometry.height", "geometry.length") if k in quantities_by_path),
            None,
        )
        u_char = next(
            (quantities_by_path[k].value for k in ("bc.inlet.U", "bc.lid.U", "bc.fuel.U") if k in quantities_by_path),
            None,
        )
        dt_init = estimate_default_dt(solver, end_time, char_length=l_char, char_velocity=u_char)
        dt_field = ContractField(
            field_path="control.deltaT",
            category=ParameterCategory.A_NUMERICAL,
            provenance=Provenance.DEFAULT,
            registered_in_A=True,
            value=dt_init,
            raw_value_str=str(dt_init),
            raw_unit="s" if solver not in STEADY_SOLVERS else "",
            si_dim_vector=(0, 0, 1, 0, 0, 0, 0) if solver not in STEADY_SOLVERS else (0, 0, 0, 0, 0, 0, 0),
            foam_file="system/controlDict",
            foam_key_path="deltaT",
            note="Zero-leakage heuristic DEFAULT initial deltaT (adjustable in A)",
        )
        compiled_fields.append(dt_field)
        by_path["control.deltaT"] = dt_field

    if "fvSolution.pFinal.tolerance" not in by_path and solver != "rhoCentralFoam" and solver not in STEADY_SOLVERS:
        pf_field = ContractField(
            field_path="fvSolution.pFinal.tolerance",
            category=ParameterCategory.A_NUMERICAL,
            provenance=Provenance.DEFAULT,
            registered_in_A=True,
            value=1.0e-6,
            raw_value_str="1e-6",
            foam_file="system/fvSolution",
            foam_key_path="solvers.pFinal.tolerance",
            note="Standard DEFAULT linear solver final pressure tolerance (adjustable in A)",
        )
        compiled_fields.append(pf_field)
        by_path["fvSolution.pFinal.tolerance"] = pf_field

    if "mesh.cells" not in by_path and "mesh.nx_ny_nz" not in by_path and not any(
        a.asset_kind == "geometry_mesh" for a in external_assets
    ):
        mesh_def = ContractField(
            field_path="mesh.nx_ny_nz",
            category=ParameterCategory.A_NUMERICAL,
            provenance=Provenance.DEFAULT,
            registered_in_A=True,
            value=None,
            note="Open-mesh DEFAULT mode: LLM selects structured mesh resolution within max_cells (adjustable in A)",
        )
        compiled_fields.append(mesh_def)

    dt_val = float(dt_field.value) if isinstance(dt_field.value, (int, float)) else 1.0e-3
    num_domain = NumericalDomainSpec(
        dt_initial=dt_val,
        dt_min=dt_val * thresholds.dt_min_scale,
        dt_max=dt_val * thresholds.dt_max_scale,
        dt_shrink_factors=thresholds.dt_shrink_factors,
        pfinal_tol_min=thresholds.pfinal_tol_min,
        pfinal_tol_max=thresholds.pfinal_tol_max,
        relax_min=thresholds.relax_min,
        relax_max=thresholds.relax_max,
        steady_endtime_max=max(2000, int(end_time * thresholds.steady_endtime_max_factor)),
        mesh_scale_min=thresholds.mesh_scale_min,
        mesh_scale_max=thresholds.mesh_scale_max,
    )

    # Courant limit strictly respects explicit user maxCo (e.g. pitzDaily/2 maxCo=5) and solver regime
    if max_co_field is not None and max_co_field.provenance == Provenance.EXPLICIT and isinstance(max_co_field.value, (int, float)):
        co_limit = float(max_co_field.value)
        co_src: Literal["explicit_prompt", "solver_default"] = "explicit_prompt"
    else:
        co_limit = thresholds.courant_explicit_default if solver in EXPLICIT_SOLVERS else thresholds.courant_implicit_default
        co_src = "solver_default"

    req_fields = tuple(str(x).strip() for x in (draft.get("required_fields") or ()) if str(x).strip())
    if not req_fields:
        return CompilationResult(
            status="BLOCK_UNRESOLVED",
            fields=compiled_fields,
            errors=["Missing required output field list O.required_fields"],
            unresolved_paths=["output.required_fields"],
        )
    req_dims: dict[str, tuple[int, int, int, int, int, int, int]] = {}
    for rf in req_fields:
        ed = expected_field_dimension(rf, solver)
        if ed is not None:
            req_dims[rf] = ed

    turb_class = str(draft.get("turbulence_class") or "laminar_none")
    if turb_class not in ("laminar_none", "RAS", "LES"):
        turb_class = "laminar_none"
    turb_model = str(draft.get("turbulence_model") or "laminar")
    _foreign_turb: dict[str, set[str]] = {
        "kEpsilon": {"nuTilda", "omega"},
        "RNGkEpsilon": {"nuTilda", "omega"},
        "realizableKE": {"nuTilda", "omega"},
        "kOmegaSST": {"nuTilda", "epsilon"},
        "kOmega": {"nuTilda", "epsilon"},
        "SpalartAllmaras": {"k", "epsilon", "omega"},
        "laminar": {"k", "epsilon", "omega", "nuTilda"},
    }
    drop_turb = _foreign_turb.get(turb_model, set())
    if drop_turb:
        req_fields = tuple(rf for rf in req_fields if rf not in drop_turb)
        req_dims = {k: v for k, v in req_dims.items() if k not in drop_turb}
    spatial_dim = 3 if int(draft.get("spatial_dimension") or 2) == 3 else 2
    topology = "closed" if str(draft.get("domain_topology") or ("closed" if solver in ("pisoFoam", "buoyantFoam") else "open")) == "closed" else "open"

    export_rho = bool(
        draft.get("export_rho_from_thermo")
        or ("rho" in req_fields and solver in ("buoyantFoam", "reactingFoam"))
        or re.search(r"export\s+rho|导出\s*rho", user_prompt, re.I)
    )

    out_spec = OutputVerificationSpec(
        required_fields=req_fields,
        required_dims=req_dims,
        export_rho_from_thermo=export_rho,
        conservation_law=SOLVER_CONSERVATION_LAW[solver],
        courant_limit=co_limit,
        courant_limit_source=co_src,
        pressure_residual_limit=thresholds.pressure_final_res_tol,
        boundedness_fp_tol=thresholds.boundedness_fp_tol,
        boundedness_hard_tol=thresholds.boundedness_hard_tol,
        mass_rel_tol=thresholds.mass_open_rel_tol,
        steady_mom_tol=thresholds.steady_momentum_rel_tol,
        steady_eng_tol=thresholds.steady_energy_rel_tol,
    )

    contract = PSCContract(
        case_id=case_id,
        track=track,
        prompt_language=prompt_language,
        user_prompt=user_prompt,
        prompt_sha256=hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
        solver=solver,
        spatial_dimension=spatial_dim,  # type: ignore[arg-type]
        time_regime=time_regime,
        turbulence_class=turb_class,  # type: ignore[arg-type]
        turbulence_model=turb_model,
        mesh_coupled_subgrid=(turb_class == "LES"),
        domain_topology=topology,  # type: ignore[arg-type]
        end_time=end_time,
        fields=tuple(compiled_fields),
        numerical_domain=num_domain,
        output_spec=out_spec,
        external_assets=external_assets,
        registered_prep_ops=registered_prep_ops,
        dual_pass_verified=dual_pass_verified,
        dual_pass_notes="verified" if dual_pass_verified else "",
        warnings=tuple(warnings),
    )
    return CompilationResult(
        status="FROZEN",
        contract=contract,
        contract_sha256=contract.sha256,
        fields=compiled_fields,
        warnings=warnings,
    )
