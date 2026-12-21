"""Loop 1 (L1): Three-stage template-free pre-solve admission and bounded atomic transaction chain.

Fixes both Algorithm 2 bugs from v1:
  1. `V_pre != BLOCK` (so `WARN` e.g. inherent mesh skewness proceeds to native solve).
  2. Loop header checks `B_r > 0 and pde_quota > 0` (NOT `l1_quota > 0`), so using the final
     L1 transaction still allows running the verification PDE solve before committing.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from psc_agent.config import AppConfig
from psc_agent.contracts.dimensions import dimensions_match, expected_field_dimension
from psc_agent.contracts.models import PSCContract
from psc_agent.llm.client import GeminiClient, LLMCallError
from psc_agent.llm.prompts import L1_REPAIR_SYSTEM_PROMPT, build_l1_repair_user_prompt
from psc_agent.logging_io.schemas import L1EventRecord, RAGRetrievalRecord
from psc_agent.logging_io.store import ExperimentLogStore
from psc_agent.openfoam.ast_parser import (
    FoamParseError,
    check_fvschemes_operators,
    check_values_equal,
    extract_blockmesh_cell_counts,
    extract_dimensions_header,
    extract_polymesh_boundary_patches,
    extract_scalar,
    extract_string,
    extract_vector,
    get_key_path,
    parse_foam_dict,
)
from psc_agent.openfoam.digests import (
    archive_time_dirs,
    case_config_digest,
    contract_file_digest,
    list_time_dirs,
    mesh_topology_digest,
    restore_workspace,
    sha256_file,
    snapshot_workspace,
)
from psc_agent.openfoam.function_objects import inject_conservation_function_objects, strip_psc_functions
from psc_agent.openfoam.patch_dsl import (
    PatchProposal,
    apply_staged_files,
    is_default_geom_constraint_patch_override,
    validate_and_stage_patch,
)
from psc_agent.openfoam.runner import CheckMeshReport, OpenFOAMRunner
from psc_agent.rag.retriever import ZeroLeakageRAG


@dataclass
class BudgetState:
    start_monotonic: float
    max_wall_s: float | None
    max_subprocess_s: float | None
    pde_remaining: int
    mesh_remaining: int
    l1_tx_remaining: int
    l2_trials_remaining: int
    pde_used: int = 0
    mesh_used: int = 0
    l1_tx_used: int = 0
    l2_trials_used: int = 0

    @property
    def remaining_wall_s(self) -> float:
        if self.max_wall_s is None:
            return math.inf
        return max(0.0, self.max_wall_s - (time.monotonic() - self.start_monotonic))

    def subprocess_timeout(self) -> float | None:
        if self.max_subprocess_s is None and self.max_wall_s is None:
            return None
        rem = math.inf if self.max_wall_s is None else max(1.0, float(math.floor(self.remaining_wall_s)))
        sub = math.inf if self.max_subprocess_s is None else float(self.max_subprocess_s)
        val = min(sub, rem)
        return None if not math.isfinite(val) else val


@dataclass
class AdmissionResult:
    verdict: str  # "PASS" | "WARN" | "BLOCK"
    stage_failed: str = ""
    error_code: str = "NONE"
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checkmesh: CheckMeshReport | None = None
    d_case_val: str = ""
    d_mesh_val: str = ""
    mesh_time_s: float = 0.0
    checkmesh_time_s: float = 0.0


@dataclass
class L1Result:
    ok: bool
    status: str  # "L1_OK" | "BLOCK" | "TIMEOUT"
    terminal_time: float | None = None
    terminal_time_dir: str | None = None
    solver_returncode: int | None = None
    solver_log_path: str = ""
    checkmesh_report: CheckMeshReport | None = None
    admission_warnings: list[str] = field(default_factory=list)
    n_tx_opened: int = 0
    n_tx_committed: int = 0
    n_rollbacks: int = 0
    rollback_byte_exact: bool | None = None
    n_unauthorized_blocked: int = 0
    n_noop_blocked: int = 0
    n_llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0
    cost_usd: float = 0.0
    time_pde_s: float = 0.0
    time_mesh_s: float = 0.0
    time_checkmesh_s: float = 0.0
    time_llm_s: float = 0.0
    error_summary: str = ""


def stage1_ast_and_dimension_check(case_dir: Path, contract: PSCContract) -> tuple[list[str], str]:
    """Template-free Stage 1: OpenFOAM AST parse, directives, required files, fvSchemes, 7-D SI headers."""
    issues: list[str] = []
    req_core = ["system/controlDict", "system/fvSchemes", "system/fvSolution"]
    for rf in req_core:
        if not (case_dir / rf).is_file():
            issues.append(f"Missing required dictionary: {rf}")
    if issues:
        return issues, "MISSING_CORE_DICT"

    # SHA-256-verified immutable external assets (e.g. official chemistryProperties with `#include "reactions"`)
    # are trusted read-only benchmark inputs; still check them if missing or tampered (caught in Stage 2 too).
    readonly_sha = {a.rel_path.replace("\\", "/").strip(): a.sha256 for a in contract.external_assets}

    # Check every ASCII file in 0/, constant/ (excl. polyMesh), system/ parses cleanly without forbidden directives
    for top in ("system", "constant", "0"):
        sub = case_dir / top
        if not sub.is_dir():
            issues.append(f"Missing required directory: {top}/")
            continue
        for fp in sorted(sub.rglob("*")):
            if not fp.is_file() or fp.name.endswith((".psc_tmp", ".orig", ".dat", ".log")):
                continue
            rel = fp.relative_to(case_dir).as_posix()
            if rel.startswith("constant/polyMesh/") or rel.startswith("0/polyMesh/") or "/polyMesh/" in rel:
                continue
            if rel in readonly_sha and sha256_file(fp) == readonly_sha[rel]:
                continue
            try:
                text = fp.read_text(encoding="utf-8")
                if rel == "system/controlDict":
                    text = strip_psc_functions(text)
                ast = parse_foam_dict(text)
            except FoamParseError as exc:
                code = "FORBIDDEN_DIRECTIVE" if "Forbidden" in str(exc) else "DICT_SYNTAX_ERROR"
                issues.append(f"{rel}: {exc}")
                return issues, code
            except Exception as exc:
                issues.append(f"{rel}: read/parse failure: {exc}")
                return issues, "DICT_READ_ERROR"

            # Verify 7-D SI `dimensions [...]` header on `0/*` fields against solver physics!
            if top == "0" and fp.parent == sub:
                exp_dim = expected_field_dimension(fp.name, contract.solver)
                if exp_dim is not None:
                    got_dim = extract_dimensions_header(ast)
                    if got_dim is None:
                        issues.append(f"0/{fp.name}: missing `dimensions [M L T Theta N I J];` header")
                    elif not dimensions_match(got_dim, exp_dim):
                        issues.append(
                            f"0/{fp.name}: SI dimensions {list(got_dim)} incompatible with {contract.solver} expected {list(exp_dim)}"
                        )

    if issues:
        return issues, "DIMENSION_HEADER_MISMATCH"

    # Check OpenFOAM 10 file naming conventions (prevent OF8/v2406 hallucinations)
    if (case_dir / "constant" / "transportProperties").is_file() and not (case_dir / "constant" / "physicalProperties").is_file():
        issues.append("OpenFOAM 10 requires constant/physicalProperties (found legacy transportProperties)")
    if (case_dir / "constant" / "turbulenceProperties").is_file() and not (case_dir / "constant" / "momentumTransport").is_file():
        issues.append("OpenFOAM 10 requires constant/momentumTransport (found legacy turbulenceProperties)")

    # Check fvSchemes blocks and ambiguous shorthand operators
    fvs_text = (case_dir / "system" / "fvSchemes").read_text(encoding="utf-8")
    issues.extend(check_fvschemes_operators(fvs_text, contract.solver, contract.turbulence_model))
    if contract.turbulence_model in ("SpalartAllmaras", "kOmegaSST", "kOmegaSSTDDES", "kOmegaSSTIDDES", "kOmegaSSTLM"):
        fvs_ast_s1 = parse_foam_dict(fvs_text)
        if "wallDist" not in fvs_ast_s1:
            issues.append(
                f"system/fvSchemes: turbulence model {contract.turbulence_model} requires `wallDist {{ method meshWave; }}`"
            )

    # Check required mesh definition exists
    has_mesh = (case_dir / "constant" / "polyMesh" / "points").is_file()
    has_bm = (case_dir / "system" / "blockMeshDict").is_file()
    if not has_mesh and not has_bm:
        issues.append("Neither constant/polyMesh nor system/blockMeshDict exists")

    # Check required 0/ initial fields (excluding derived thermo exports like rho if exported post-solve)
    for rf in contract.output_spec.required_fields:
        if rf == "rho" and contract.solver in ("buoyantFoam", "reactingFoam", "rhoSimpleFoam"):
            continue
        if rf == "rho" and contract.solver == "rhoCentralFoam":
            # rhoCentralFoam computes rho from p and T if absent
            continue
        if rf in ("h0", "hTotal") and contract.solver == "shallowWaterFoam":
            continue
        if not (case_dir / "0" / rf).is_file():
            issues.append(f"Missing initial field file 0/{rf} required by O.required_fields")
    if (
        contract.solver in ("buoyantFoam", "reactingFoam", "rhoCentralFoam", "rhoSimpleFoam")
        and contract.turbulence_class in ("RAS", "LES")
        and not (case_dir / "0" / "alphat").is_file()
    ):
        issues.append(
            f"Missing initial field file 0/alphat required by compressible {contract.turbulence_class} {contract.solver}"
        )

    if issues:
        return issues, "STAGE1_CONSISTENCY_FAIL"
    return [], "NONE"


def _extract_setfields_default(entry: Any, field_path: str) -> Any:
    """Extract a scalar or vector value for a field from setFieldsDict `defaultFieldValues`."""
    if not isinstance(entry, list):
        return None
    parts = [p for p in field_path.replace("/", ".").split(".") if p]
    # Try matching common OpenFOAM field name tokens inside field_path (e.g. initial.h.flat -> 'h')
    candidates = {p for p in parts if p not in ("initial", "ic", "default", "flat", "bed", "field", "value", "uniform")}
    # Also support dotted phase fields like alpha.water
    for i in range(len(parts) - 1):
        candidates.add(f"{parts[i]}.{parts[i + 1]}")
    toks = [t for t in entry if t not in ("(", ")")]
    # Wait: preserve vector parens by scanning original entry list
    n = len(entry)
    i = 0
    while i < n:
        if entry[i] == "volScalarFieldValue" and i + 2 < n:
            fname = entry[i + 1]
            if fname in candidates:
                try:
                    return float(entry[i + 2])
                except ValueError:
                    return None
            i += 3
        elif entry[i] == "volVectorFieldValue" and i + 2 < n:
            fname = entry[i + 1]
            if fname in candidates and i + 6 < n and entry[i + 2] == "(" and entry[i + 6] == ")":
                try:
                    return [float(entry[i + 3]), float(entry[i + 4]), float(entry[i + 5])]
                except ValueError:
                    return None
            i += 3
        else:
            i += 1
    _ = toks
    return None


def stage2_contract_projection_check(case_dir: Path, contract: PSCContract) -> tuple[list[dict[str, Any]], list[str], str]:
    """Template-free Stage 2: AST projection verifying Pi_fix(W) == x_fix and Pi_adj(W) in Omega_num(C).

    Returns `(tampered_records, issues, error_code)`. Also reused offline to audit B1/B2/external baselines!
    """
    tampered: list[dict[str, Any]] = []
    issues: list[str] = []

    # 1. Verify read-only external assets SHA-256 untouched
    for asset in contract.external_assets:
        ap = case_dir / asset.rel_path
        if not ap.is_file():
            rec = {"field": asset.rel_path, "category": "external_asset", "expected": asset.sha256, "actual": "MISSING"}
            tampered.append(rec)
            issues.append(f"Missing read-only external asset: {asset.rel_path}")
        else:
            got_hash = sha256_file(ap)
            if got_hash != asset.sha256:
                rec = {"field": asset.rel_path, "category": "external_asset", "expected": asset.sha256, "actual": got_hash}
                tampered.append(rec)
                issues.append(f"External read-only asset tampered: {asset.rel_path}")

    # Cache parsed ASTs
    ast_cache: dict[str, dict[str, Any]] = {}

    def _load_ast(rel: str) -> dict[str, Any] | None:
        if rel in ast_cache:
            return ast_cache[rel]
        p = case_dir / rel
        if not p.is_file():
            return None
        try:
            txt = p.read_text(encoding="utf-8")
            if rel == "system/controlDict":
                txt = strip_psc_functions(txt)
            ast_cache[rel] = parse_foam_dict(txt)
            return ast_cache[rel]
        except FoamParseError:
            return None

    # 2. Check controlDict solver application and frozen endTime
    cd_ast = _load_ast("system/controlDict")
    if cd_ast is None:
        issues.append("Cannot parse system/controlDict")
        return tampered, issues, "CONTROL_DICT_INVALID"

    app = extract_string(cd_ast.get("application"))
    if app and app.strip() != contract.solver:
        tampered.append({"field": "solver", "category": "P_physics", "expected": contract.solver, "actual": app})
        issues.append(f"controlDict.application={app!r} != contract solver {contract.solver!r}")

    et_actual = extract_scalar(cd_ast.get("endTime"))
    if contract.time_regime != "steady" or not contract.is_adjustable("control.steadyEndTime"):
        if et_actual is None or not check_values_equal(et_actual, contract.end_time, rtol=1e-6):
            tampered.append({"field": "control.endTime", "category": "P_physics", "expected": contract.end_time, "actual": et_actual})
            issues.append(f"Frozen endTime mismatch: actual={et_actual}, contract={contract.end_time}")

    # 3. Check all mapped x_fix contract fields via AST key-path projection
    _COMPOUND_LIST_PREFIXES = (
        "system/blockMeshDict:blocks",       # Verified directly in Step 4 via extract_blockmesh_cell_counts
        "system/blockMeshDict:vertices",
        "system/blockMeshDict:edges",
        "system/blockMeshDict:boundary",
        "system/blockMeshDict:mergePatchPairs",
        "system/setFieldsDict:regions",
    )
    _LEGACY_OF8_FILES = {
        "constant/turbulenceProperties": "constant/momentumTransport",
        "constant/thermophysicalProperties": "constant/physicalProperties",
        "constant/transportProperties": "constant/physicalProperties",
    }
    for cf in contract.fixed_fields():
        if not cf.foam_file or not cf.foam_key_path or cf.value is None:
            continue
        rel_norm = cf.foam_file.replace("\\", "/").strip()
        kp_norm = cf.foam_key_path.strip()
        if (
            rel_norm in _LEGACY_OF8_FILES
            and not (case_dir / rel_norm).is_file()
            and (case_dir / _LEGACY_OF8_FILES[rel_norm]).is_file()
        ):
            rel_norm = _LEGACY_OF8_FILES[rel_norm]
        elif (
            contract.solver == "shallowWaterFoam"
            and rel_norm == "constant/g"
            and not (case_dir / "constant/g").is_file()
            and (case_dir / "constant/gravitationalProperties").is_file()
        ):
            rel_norm = "constant/gravitationalProperties"
            if kp_norm in ("value", "gravity", "acceleration"):
                kp_norm = "g"
        full_kp = f"{rel_norm}:{kp_norm}"
        if any(full_kp == pfx or full_kp.startswith(pfx + ".") for pfx in _COMPOUND_LIST_PREFIXES):
            continue
        if "<" in kp_norm and ">" in kp_norm:
            # Skip uninstantiated template placeholder paths (e.g. `boundaryField.<solidWallPatch>.type`)
            continue
        if rel_norm.startswith("0/") and kp_norm == "boundaryField":
            # Unanchored whole-boundaryField dict binding (no specific patch named)
            continue
        ast = _load_ast(rel_norm)
        if ast is None:
            issues.append(f"File {rel_norm} missing/unparseable for locked field {cf.field_path}")
            continue
        entry = get_key_path(ast, kp_norm)
        # OpenFOAM 10 places generalisedNewtonian rheology (e.g. CrossPowerLaw, nuInf, m, n) in
        # `constant/momentumTransport:laminar` while `constant/physicalProperties` holds baseline `nu`.
        if rel_norm == "constant/physicalProperties" and contract.solver in ("pisoFoam", "pimpleFoam"):
            mt_ast = _load_ast("constant/momentumTransport")
            lam = mt_ast.get("laminar") if isinstance(mt_ast, dict) else None
            if isinstance(lam, dict) and extract_string(lam.get("model")) == "generalisedNewtonian":
                leaf = kp_norm.split(".")[-1].strip('"')
                if leaf in ("transportModel", "viscosityModel") and "viscosityModel" in lam:
                    entry = lam["viscosityModel"]
                elif entry is None:
                    for sub_cand in (
                        lam.get(leaf),
                        get_key_path(lam, f"CrossPowerLawCoeffs.{leaf}"),
                        get_key_path(lam, f"coeffs.{leaf}"),
                        ast.get("nu") if leaf == "nu0" else None,
                    ):
                        if sub_cand is not None:
                            entry = sub_cand
                            break
        if entry is None and rel_norm == "constant/g" and kp_norm in ("g", "gravity", "acceleration"):
            # OpenFOAM 10 gravitational acceleration file stores the vector under key `value`
            entry = get_key_path(ast, "value")
        if entry is None and rel_norm.startswith("0/") and not kp_norm.startswith(("boundaryField.", "internalField", "dimensions")):
            entry = get_key_path(ast, f"boundaryField.{kp_norm}")
        if (
            entry is None
            and rel_norm == "constant/physicalProperties"
            and kp_norm == "nu"
            and "thermoType" in ast
            and cf.provenance.value != "EXPLICIT"
            and contract.solver in ("buoyantFoam", "rhoSimpleFoam", "rhoCentralFoam", "reactingFoam")
        ):
            # Thermophysical OF10 solvers specify `mixture.transport.mu` inside `thermoType` instead of top-level `nu`
            continue
        if entry is None:
            if is_default_geom_constraint_patch_override(
                case_dir, rel_norm, kp_norm, cf.provenance.value, None, deleting=True
            ):
                continue
            # Missing locked key (only report tampering if field file exists)
            issues.append(f"Locked x_fix key missing: {rel_norm}:{cf.foam_key_path} ({cf.field_path})")
            continue
        # If planner pointed at a `0/*` patch sub-dictionary (e.g. `boundaryField.inlet`), drill into `.value` or `.type`
        drilled_type = False
        if isinstance(entry, dict) and rel_norm.startswith("0/") and kp_norm != "internalField":
            if isinstance(cf.value, (int, float, list)) and not isinstance(cf.value, bool) and "value" in entry:
                entry = entry["value"]
            elif isinstance(cf.value, str) and "type" in entry:
                entry = entry["type"]
                drilled_type = True
        if (rel_norm, kp_norm) == ("system/setFieldsDict", "defaultFieldValues"):
            actual_val = _extract_setfields_default(entry, cf.field_path)
            if actual_val is None:
                continue
        elif isinstance(cf.value, bool):
            # Must come BEFORE `(int, float)` because `bool` subclasses `int` in Python!
            actual_val = extract_string(entry)
        elif isinstance(cf.value, list):
            actual_val = extract_vector(entry)
        elif isinstance(cf.value, (int, float)):
            actual_val = extract_scalar(entry)
            if actual_val is None:
                actual_val = extract_vector(entry)
                if (
                    isinstance(actual_val, list)
                    and len(actual_val) == 3
                    and cf.field_path.lower().endswith((".speed", ".magnitude", ".mag", ".umag"))
                ):
                    actual_val = float(sum(float(x) ** 2 for x in actual_val) ** 0.5)
        elif isinstance(entry, dict) and isinstance(cf.value, str):
            # Sub-dictionary presence lock (e.g. system/fvSolution:SIMPLE with expected="SIMPLE")
            leaf_key = kp_norm.split(".")[-1].strip('"')
            actual_val = leaf_key if leaf_key.lower() == cf.value.strip().lower() else None
        else:
            actual_val = extract_string(entry)
        if actual_val is None or not check_values_equal(actual_val, cf.value, rtol=1e-3, atol=1e-11):
            kp_for_gc = f"{kp_norm}.type" if (drilled_type and not kp_norm.endswith(".type")) else kp_norm
            if isinstance(actual_val, str) and is_default_geom_constraint_patch_override(
                case_dir, rel_norm, kp_for_gc, cf.provenance.value, actual_val
            ):
                continue
            # Planner alias for nonexistent OF10 BC name `massFlowRateInletVelocity` -> `flowRateInletVelocity`
            if (
                cf.provenance.value != "EXPLICIT"
                and isinstance(cf.value, str)
                and cf.value.strip() == "massFlowRateInletVelocity"
                and isinstance(actual_val, str)
                and actual_val.strip() == "flowRateInletVelocity"
            ):
                continue
            tampered.append(
                {
                    "field": cf.field_path,
                    "category": cf.category.value,
                    "provenance": cf.provenance.value,
                    "location": f"{cf.foam_file}:{cf.foam_key_path}",
                    "expected": cf.value,
                    "actual": actual_val,
                }
            )
            issues.append(
                f"x_fix violation on {cf.field_path} ({cf.foam_file}:{cf.foam_key_path}): expected={cf.value}, actual={actual_val}"
            )

    # 4. Check EXPLICIT mesh cell count lock (x_fix) when blockMeshDict is synthesized
    mesh_f = contract.get_field("mesh.nx_ny_nz")
    bm_path = case_dir / "system" / "blockMeshDict"
    if mesh_f is not None and contract.is_locked("mesh.nx_ny_nz") and bm_path.is_file() and isinstance(mesh_f.value, (list, tuple)) and len(mesh_f.value) == 3:
        blocks = extract_blockmesh_cell_counts(bm_path.read_text(encoding="utf-8"))
        if len(blocks) == 1:
            exp_t = tuple(int(x) for x in mesh_f.value)
            if blocks[0] != exp_t:
                tampered.append({"field": "mesh.nx_ny_nz", "category": "A_numerical", "provenance": "EXPLICIT", "expected": list(exp_t), "actual": list(blocks[0])})
                issues.append(f"Locked EXPLICIT mesh resolution mismatch: expected {exp_t}, got {blocks[0]}")

    # 5. Check x_adj bounds & fixed-step divisibility
    dt_actual = extract_scalar(cd_ast.get("deltaT"))
    adj_ts_str = (extract_string(cd_ast.get("adjustTimeStep")) or "no").lower()
    is_adaptive_file = adj_ts_str in ("yes", "true", "on")
    if dt_actual is None or dt_actual <= 0:
        issues.append(f"Invalid controlDict.deltaT: {dt_actual}")
    else:
        nd = contract.numerical_domain
        if contract.is_adjustable("control.deltaT"):
            if nd.dt_min is not None and dt_actual < nd.dt_min * (1.0 - 1e-9):
                issues.append(f"deltaT={dt_actual} below authorized lower bound {nd.dt_min}")
            if nd.dt_max is not None and dt_actual > nd.dt_max * (1.0 + 1e-9):
                issues.append(f"deltaT={dt_actual} above authorized upper bound {nd.dt_max}")
        # Divisibility check applies STRICTLY to fixed-step transient runs!
        if contract.time_regime == "transient_fixed" and not is_adaptive_file:
            ratio = contract.end_time / dt_actual
            if abs(ratio - round(ratio)) > 1e-3:
                issues.append(
                    f"Fixed-step divisibility violated: endTime={contract.end_time} / deltaT={dt_actual} = {ratio:.6f}"
                )

    fvs_ast = _load_ast("system/fvSolution")
    if fvs_ast is not None:
        for pk in ("solvers.pFinal.tolerance", "solvers.p_rghFinal.tolerance"):
            pv = extract_scalar(get_key_path(fvs_ast, pk))
            if pv is not None:
                nd = contract.numerical_domain
                if not (nd.pfinal_tol_min * 0.9 <= pv <= nd.pfinal_tol_max * 1.1):
                    issues.append(f"{pk}={pv} outside authorized [{nd.pfinal_tol_min}, {nd.pfinal_tol_max}]")

    if tampered:
        return tampered, issues, "X_FIX_CONTRACT_VIOLATION"
    if issues:
        return tampered, issues, "OMEGA_NUM_BOUND_VIOLATION"
    return [], [], "NONE"


def stage3_mesh_and_patch_audit(
    case_dir: Path,
    contract: PSCContract,
    config: AppConfig,
    runner: OpenFOAMRunner,
    budget: BudgetState,
    *,
    prep_commands: tuple[tuple[str, ...], ...] = (),
    force_remesh: bool = False,
    log_dir: Path | None = None,
) -> AdmissionResult:
    """Stage 3: Build mesh (if absent or forced), run prep ops, verify patch alignment, and run checkMesh."""
    mesh_t = 0.0
    pm_points = case_dir / "constant" / "polyMesh" / "points"
    need_mesh = force_remesh or not pm_points.is_file() or not config.execution.reuse_prebuilt_mesh

    if need_mesh and (case_dir / "system" / "blockMeshDict").is_file():
        if budget.mesh_remaining <= 0:
            return AdmissionResult("BLOCK", "stage3_checkmesh", "MESH_QUOTA_EXCEEDED", ["Mesh quota exhausted"])
        budget.mesh_remaining -= 1
        budget.mesh_used += 1
        bm_res = runner.run(
            "blockMesh",
            case_dir,
            timeout_s=budget.subprocess_timeout(),
            log_dir=log_dir,
            category="mesh",
        )
        mesh_t += bm_res.duration_s
        if not bm_res.ok:
            return AdmissionResult(
                "BLOCK",
                "stage3_checkmesh",
                f"BLOCKMESH_{bm_res.error_code}",
                [f"blockMesh failed (rc={bm_res.returncode}):\n{bm_res.tail}"],
                mesh_time_s=mesh_t,
            )

        # Execute registered preprocessing ops (topoSet, subsetMesh, refineMesh, setFields, renumberMesh).
        # Avoid re-running asset-registered geometry prep tools if LLM echoes them with variant flags.
        reg_geom_tools = {r[0] for r in contract.registered_prep_ops if r and r[0] in ("topoSet", "subsetMesh", "refineMesh")}
        all_prep = list(contract.registered_prep_ops) + [
            tuple(cmd)
            for cmd in prep_commands
            if cmd
            and tuple(cmd) not in contract.registered_prep_ops
            and cmd[0] not in reg_geom_tools
        ]
        for cmd in all_prep:
            if not cmd:
                continue
            tool, *extra = cmd
            if tool == "blockMesh":
                continue
            if tool not in config.openfoam.allowed_tools:
                return AdmissionResult(
                    "BLOCK",
                    "stage3_checkmesh",
                    "DISALLOWED_PREP_TOOL",
                    [f"Prep tool {tool!r} not in allowlist"],
                    mesh_time_s=mesh_t,
                )
            pr = runner.run(
                tool,
                case_dir,
                extra_args=tuple(extra),
                timeout_s=budget.subprocess_timeout(),
                log_dir=log_dir,
                category="mesh",
            )
            mesh_t += pr.duration_s
            if not pr.ok:
                return AdmissionResult(
                    "BLOCK",
                    "stage3_checkmesh",
                    f"PREP_{tool.upper()}_{pr.error_code}",
                    [f"Prep command {' '.join(cmd)} failed:\n{pr.tail}"],
                    mesh_time_s=mesh_t,
                )

    boundary_file = case_dir / "constant" / "polyMesh" / "boundary"
    if not boundary_file.is_file():
        return AdmissionResult("BLOCK", "stage3_checkmesh", "MISSING_POLYMESH", ["constant/polyMesh/boundary missing"], mesh_time_s=mesh_t)

    # Cross-check patch names between polyMesh/boundary and every 0/* field boundaryField!
    try:
        mesh_patches = extract_polymesh_boundary_patches(boundary_file)
    except FoamParseError as exc:
        return AdmissionResult("BLOCK", "stage3_checkmesh", "BOUNDARY_PARSE_ERR", [str(exc)], mesh_time_s=mesh_t)

    patch_issues: list[str] = []
    zero_dir = case_dir / "0"
    if zero_dir.is_dir():
        for fp in sorted(zero_dir.iterdir()):
            if not fp.is_file() or fp.name.endswith((".orig", ".psc_tmp")):
                continue
            try:
                ast = parse_foam_dict(fp.read_text(encoding="utf-8"))
            except FoamParseError:
                continue
            bf = ast.get("boundaryField")
            if not isinstance(bf, dict):
                patch_issues.append(f"0/{fp.name}: missing boundaryField block")
                continue
            bf_keys = {k.strip('"') for k in bf.keys()}
            has_regex = any("*" in k or "|" in k or "(" in k for k in bf_keys)
            if not has_regex:
                missing = sorted(set(mesh_patches.keys()) - bf_keys)
                if missing:
                    patch_issues.append(f"0/{fp.name}: missing boundary patch(es) {missing} (mesh has {sorted(mesh_patches.keys())})")
            # Report geometric constraint patch-type mismatches across ALL 0/* files in a single L1 pass
            for raw_k, entry in bf.items():
                pname = raw_k.strip('"')
                mtype = mesh_patches.get(pname)
                if mtype in ("empty", "symmetryPlane", "symmetry", "wedge") and isinstance(entry, dict):
                    ftype = (extract_string(entry.get("type")) or "").strip()
                    if ftype and ftype != mtype:
                        patch_issues.append(
                            f"0/{fp.name}: boundaryField.{pname}.type is {ftype!r} but mesh patch {pname!r} has constraint type {mtype!r} (set type {mtype}; in all 0/* files)"
                        )
    if patch_issues:
        return AdmissionResult(
            "BLOCK",
            "stage3_checkmesh",
            "PATCH_MISMATCH",
            patch_issues,
            mesh_time_s=mesh_t,
        )

    th = config.thresholds
    cm = runner.run_check_mesh(
        case_dir,
        timeout_s=budget.subprocess_timeout(),
        log_dir=log_dir,
        max_cells=config.budget.max_cells,
        non_ortho_warn=th.max_non_orthogonality_warn,
        non_ortho_block=th.max_non_orthogonality_block,
        skew_warn=th.max_skewness_warn,
        skew_block=th.max_skewness_block,
    )

    # Check explicit total cell count lock (e.g. "Use a mesh of 1800 cells") if no external geometry asset
    if cm.ok_to_run and not any(a.asset_kind == "geometry_mesh" for a in contract.external_assets):
        mc_field = contract.get_field("mesh.cells")
        if mc_field is not None and contract.is_locked("mesh.cells") and isinstance(mc_field.value, (int, float)) and cm.n_cells:
            if int(cm.n_cells) != int(round(float(mc_field.value))):
                return AdmissionResult(
                    "BLOCK",
                    "stage3_checkmesh",
                    "EXPLICIT_CELL_COUNT_MISMATCH",
                    [f"Locked EXPLICIT mesh cell count={int(mc_field.value)}, actual checkMesh cells={cm.n_cells}"],
                    checkmesh=cm,
                    mesh_time_s=mesh_t,
                    checkmesh_time_s=cm.duration_s,
                )

    d_case = case_config_digest(case_dir)
    d_mesh = mesh_topology_digest(case_dir)
    return AdmissionResult(
        verdict=cm.verdict,
        stage_failed="stage3_checkmesh" if cm.verdict == "BLOCK" else "",
        error_code="CHECKMESH_FAIL" if cm.verdict == "BLOCK" else "NONE",
        issues=list(cm.issues) if cm.verdict == "BLOCK" else [],
        warnings=list(cm.issues) if cm.verdict == "WARN" else [],
        checkmesh=cm,
        d_case_val=d_case,
        d_mesh_val=d_mesh,
        mesh_time_s=mesh_t,
        checkmesh_time_s=cm.duration_s,
    )


def run_three_stage_admission(
    case_dir: Path,
    contract: PSCContract,
    config: AppConfig,
    runner: OpenFOAMRunner,
    budget: BudgetState,
    *,
    prep_commands: tuple[tuple[str, ...], ...] = (),
    force_remesh: bool = False,
    log_dir: Path | None = None,
) -> AdmissionResult:
    s1_issues, s1_code = stage1_ast_and_dimension_check(case_dir, contract)
    if s1_issues:
        return AdmissionResult("BLOCK", "stage1_ast", s1_code, s1_issues)

    _tamp, s2_issues, s2_code = stage2_contract_projection_check(case_dir, contract)
    if s2_issues:
        return AdmissionResult("BLOCK", "stage2_contract", s2_code, s2_issues)

    return stage3_mesh_and_patch_audit(
        case_dir,
        contract,
        config,
        runner,
        budget,
        prep_commands=prep_commands,
        force_remesh=force_remesh,
        log_dir=log_dir,
    )


def _check_terminal_reached(case_dir: Path, contract: PSCContract, log_path: Path) -> tuple[bool, float | None, str | None]:
    tdirs = list_time_dirs(case_dir)
    nonzero = [(t, name) for t, name in tdirs if t > 0.0]
    if not nonzero:
        return False, None, None
    last_t, last_name = nonzero[-1]
    if contract.time_regime == "steady":
        # Converged before pseudo-time cap OR reached pseudo-time cap
        log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        converged = "SIMPLE solution converged" in log_txt
        cd_ast = parse_foam_dict(strip_psc_functions((case_dir / "system" / "controlDict").read_text(encoding="utf-8")))
        cap = extract_scalar(cd_ast.get("endTime")) or contract.end_time
        reached = converged or abs(last_t - cap) <= max(1e-6 * cap, 1e-9) or last_t >= cap - 1e-6
        return reached, last_t, last_name
    if contract.time_regime == "transient_adaptive":
        # Adaptive time-stepping write times may stop within 0.1% of endTime (or step marginally past it)
        tol = max(1e-3 * contract.end_time, 1e-9)
        reached = last_t >= contract.end_time - tol
    else:
        tol = max(1e-4 * contract.end_time, 1e-9)
        reached = abs(last_t - contract.end_time) <= tol
    return reached, last_t, last_name


def run_l1_loop(
    *,
    run_id: str,
    case_dir: Path,
    contract_json_path: Path,
    contract: PSCContract,
    config: AppConfig,
    runner: OpenFOAMRunner,
    llm: GeminiClient | None,
    rag: ZeroLeakageRAG | None,
    store: ExperimentLogStore,
    budget: BudgetState,
    prep_commands: tuple[tuple[str, ...], ...] = (),
    enable_pre_solve_gates: bool = True,
    pre_launch_hook: Callable[[Path], None] | None = None,
) -> L1Result:
    """Execute Loop 1 (fixed Algorithm 2) with snapshot W_0, TOCTOU digest guard, and atomic rollback."""
    out = L1Result(ok=False, status="BLOCK")
    work_meta = case_dir.parent / f".meta_{case_dir.name}"
    snap_dir = work_meta / "snapshot_W0"
    archive_dir = work_meta / "archived_attempts"
    log_dir = case_dir / "logs"

    w0_digest = snapshot_workspace(case_dir, snap_dir)
    d_C_0 = contract_file_digest(contract_json_path)
    tx_chain: list[int] = []
    previous_rejections: list[str] = []
    attempt = 0
    force_remesh = not config.execution.reuse_prebuilt_mesh

    # Fixed Algorithm 2 header: check remaining budget and PDE quota (NOT l1_tx_remaining!)
    while budget.remaining_wall_s > 0 and budget.pde_remaining > 0:
        attempt += 1
        t_stage = time.perf_counter()

        if enable_pre_solve_gates:
            adm = run_three_stage_admission(
                case_dir,
                contract,
                config,
                runner,
                budget,
                prep_commands=prep_commands,
                force_remesh=force_remesh,
                log_dir=log_dir,
            )
            force_remesh = False
            out.time_mesh_s += adm.mesh_time_s
            out.time_checkmesh_s += adm.checkmesh_time_s
            if adm.checkmesh is not None:
                out.checkmesh_report = adm.checkmesh
            out.admission_warnings = list(adm.warnings)
        else:
            # Optional ablation mode (skip Stage 1/2/3 checks)
            adm = AdmissionResult(
                verdict="PASS",
                d_case_val=case_config_digest(case_dir),
                d_mesh_val=mesh_topology_digest(case_dir),
            )

        # Fixed Algorithm 2 line 4: proceed whenever verdict != BLOCK (allows WARN!)
        if adm.verdict != "BLOCK":
            store.append(
                "l1_events",
                L1EventRecord(
                    run_id=run_id,
                    case_id=contract.case_id,
                    attempt_idx=attempt,
                    stage="stage3_checkmesh",
                    detector_type="deterministic_gate",
                    error_code="NONE",
                    error_summary="; ".join(adm.warnings),
                    checkmesh_verdict=adm.verdict,
                    checkmesh_n_cells=adm.checkmesh.n_cells if adm.checkmesh else None,
                    checkmesh_max_nonortho=adm.checkmesh.max_non_ortho if adm.checkmesh else None,
                    checkmesh_max_skewness=adm.checkmesh.max_skewness if adm.checkmesh else None,
                    d_C=d_C_0,
                    d_case_val=adm.d_case_val,
                    d_mesh_val=adm.d_mesh_val,
                    tx_outcome="GATE_WARN" if adm.verdict == "WARN" else "GATE_PASS",
                    duration_s=round(time.perf_counter() - t_stage, 4),
                ),
            )

            # Optional test hook for simulating adversarial TOCTOU tampering before solver launch
            if pre_launch_hook is not None:
                pre_launch_hook(case_dir)

            # Verify TOCTOU 3-part SHA-256 digest chain immediately before PDE launch
            d_C_now = contract_file_digest(contract_json_path)
            d_case_launch = case_config_digest(case_dir)
            d_mesh_launch = mesh_topology_digest(case_dir)
            if d_C_now != d_C_0 or d_case_launch != adm.d_case_val or d_mesh_launch != adm.d_mesh_val:
                out.error_summary = (
                    f"TOCTOU SHA-256 mismatch before solver launch: "
                    f"d_C_ok={d_C_now == d_C_0}, d_case_ok={d_case_launch == adm.d_case_val}, d_mesh_ok={d_mesh_launch == adm.d_mesh_val}"
                )
                store.append(
                    "l1_events",
                    L1EventRecord(
                        run_id=run_id,
                        case_id=contract.case_id,
                        attempt_idx=attempt,
                        stage="runtime_solver",
                        detector_type="sha256_digest_guard",
                        error_code="TOCTOU_DIGEST_MISMATCH",
                        error_summary=out.error_summary,
                        d_C=d_C_now,
                        d_case_val=adm.d_case_val,
                        d_mesh_val=adm.d_mesh_val,
                        d_case_launch=d_case_launch,
                        d_mesh_launch=d_mesh_launch,
                        tx_outcome="ROLLED_BACK",
                    ),
                )
                break

            # Isolate any residual non-zero time directories
            archive_time_dirs(case_dir, archive_dir, f"pre_attempt_{attempt}")

            # Temporarily attach read-only conservation functionObjects (restored bit-exact after run)
            cd_path = case_dir / "system" / "controlDict"
            cd_backup_bytes = cd_path.read_bytes()
            try:
                need_rho_export = (
                    "rho" in contract.output_spec.required_fields
                    or contract.output_spec.export_rho_from_thermo
                )
                inject_conservation_function_objects(
                    case_dir,
                    solver=contract.solver,
                    write_precision=config.openfoam.write_precision,
                    export_rho=need_rho_export,
                )
                budget.pde_remaining -= 1
                budget.pde_used += 1
                solve_res = runner.run(
                    contract.solver,
                    case_dir,
                    timeout_s=budget.subprocess_timeout(),
                    log_dir=log_dir,
                    tag=f"a{attempt}",
                    category="pde",
                )
            finally:
                # Restore exact pre-injection controlDict bytes so SHA-256 digest stays bit-identical
                cd_path.write_bytes(cd_backup_bytes)

            out.time_pde_s += solve_res.duration_s
            out.solver_returncode = solve_res.returncode
            out.solver_log_path = solve_res.log_path

            # If rho is required/requested and terminal rho is still absent, invoke solver `-postProcess -func writeObjects(rho)`
            reached, t_val, t_name = _check_terminal_reached(case_dir, contract, Path(solve_res.log_path))
            need_rho_export = (
                "rho" in contract.output_spec.required_fields
                or contract.output_spec.export_rho_from_thermo
            )
            if solve_res.ok and reached and t_name and need_rho_export:
                if not (case_dir / t_name / "rho").is_file():
                    runner.run(
                        contract.solver,
                        case_dir,
                        extra_args=("-postProcess", "-func", "writeObjects(rho)", "-time", t_name),
                        timeout_s=budget.subprocess_timeout(),
                        log_dir=log_dir,
                        tag="rho",
                        category="other",
                    )

            # Five-part conjunctive atomic commit criterion (Eq. 3)
            d_C_post = contract_file_digest(contract_json_path)
            five_part_ok = (
                d_C_post == d_C_0
                and adm.verdict != "BLOCK"
                and d_case_launch == adm.d_case_val
                and d_mesh_launch == adm.d_mesh_val
                and solve_res.ok
                and reached
            )
            if five_part_ok:
                out.ok = True
                out.status = "L1_OK"
                out.terminal_time = t_val
                out.terminal_time_dir = t_name
                out.n_tx_committed = len(tx_chain)
                store.append(
                    "l1_events",
                    L1EventRecord(
                        run_id=run_id,
                        case_id=contract.case_id,
                        attempt_idx=attempt,
                        tx_id=tx_chain[-1] if tx_chain else None,
                        stage="commit",
                        detector_type="five_part_commit",
                        error_code="NONE",
                        error_summary=f"Committed {len(tx_chain)} tx at t={t_name}",
                        d_C=d_C_post,
                        d_case_val=adm.d_case_val,
                        d_mesh_val=adm.d_mesh_val,
                        d_case_launch=d_case_launch,
                        d_mesh_launch=d_mesh_launch,
                        tx_outcome="COMMITTED",
                        duration_s=round(solve_res.duration_s, 4),
                    ),
                )
                return out

            # Runtime solver failed or stopped short of endTime
            fail_stage = "runtime_solver"
            fail_code = solve_res.error_code if solve_res.error_code != "NONE" else "INCOMPLETE_END_TIME"
            fail_detail = (
                f"returncode={solve_res.returncode}, timed_out={solve_res.timed_out}, "
                f"reached_end={reached} (last_t={t_val}, target={contract.end_time})\n{solve_res.tail}"
            )
            archive_time_dirs(case_dir, archive_dir, f"failed_attempt_{attempt}")
            if solve_res.timed_out and budget.remaining_wall_s <= 5.0:
                out.status = "TIMEOUT"
                out.error_summary = fail_detail
                break
        else:
            fail_stage = adm.stage_failed
            fail_code = adm.error_code
            fail_detail = "\n".join(adm.issues)

        out.error_summary = f"[{fail_stage}:{fail_code}] {fail_detail[:800]}"

        # Check whether L1 repair quota & LLM are available
        if llm is None or budget.l1_tx_remaining <= 0 or budget.remaining_wall_s <= 5.0:
            store.append(
                "l1_events",
                L1EventRecord(
                    run_id=run_id,
                    case_id=contract.case_id,
                    attempt_idx=attempt,
                    stage=fail_stage,
                    detector_type="deterministic_gate" if fail_stage != "runtime_solver" else "os_signal",
                    error_code=fail_code,
                    error_summary=fail_detail[:1000],
                    rejection_reason="quota_exceeded" if budget.l1_tx_remaining <= 0 else "none",
                    d_C=d_C_0,
                    tx_outcome="GATE_BLOCK",
                ),
            )
            break

        # Query zero-leakage generic OpenFOAM 10 RAG for error context
        rag_ctx = ""
        if rag is not None and config.rag.enabled:
            hits = rag.retrieve(f"{contract.solver} {fail_code} {fail_detail[:300]}", solver=contract.solver, top_k=config.rag.top_k)
            rag_ctx = rag.format_context(hits)
            store.append(
                "rag_retrieval",
                RAGRetrievalRecord(
                    run_id=run_id,
                    case_id=contract.case_id,
                    phase="l1_attrib",
                    query=f"{contract.solver} {fail_code}",
                    retrieved_doc_ids=[h.doc.doc_id for h in hits],
                    scores=[h.score for h in hits],
                    zero_leakage_verified=rag.leakage_audit_ok,
                ),
            )

        # Up to 2 proposal attempts per transaction slot if first is no-op / unauthorized
        applied_tx = False
        snippets = _collect_relevant_snippets(case_dir, contract, fail_stage, fail_detail)
        for _sub in range(2):
            try:
                resp = llm.generate_json(
                    run_id=run_id,
                    case_id=contract.case_id,
                    phase="l1_attrib",
                    system_prompt=L1_REPAIR_SYSTEM_PROMPT,
                    user_prompt=build_l1_repair_user_prompt(
                        contract.prompt_summary_for_llm(),
                        fail_stage,
                        fail_code,
                        fail_detail,
                        snippets,
                        rag_ctx,
                        previous_rejections,
                    ),
                )
            except LLMCallError as exc:
                previous_rejections.append(f"LLM transport error: {exc}")
                break

            out.n_llm_calls += 1
            out.tokens_in += resp.tokens_in
            out.tokens_out += resp.tokens_out
            out.tokens_reasoning += resp.tokens_reasoning
            out.cost_usd += resp.cost_usd
            out.time_llm_s += resp.latency_ms / 1000.0

            rec_to_log = resp.record
            if not resp.json_schema_valid or not isinstance(resp.parsed_json, dict):
                rec_to_log.proposal_status = "invalid_json"
                store.append("llm_calls", rec_to_log)
                previous_rejections.append("Malformed JSON PatchProposal")
                continue

            try:
                proposal = PatchProposal.model_validate(resp.parsed_json)
            except Exception as exc:
                rec_to_log.proposal_status = "invalid_schema"
                store.append("llm_calls", rec_to_log)
                previous_rejections.append(f"PatchProposal schema validation failed: {exc}")
                continue

            check, staged_files, staged_tools = validate_and_stage_patch(
                case_dir=case_dir,
                proposal=proposal,
                contract=contract,
                allowed_tools=config.openfoam.allowed_tools,
                phase="l1",
            )
            if not check.allowed:
                if check.rejection_reason == "no_op":
                    out.n_noop_blocked += 1
                    rec_to_log.proposal_status = "no_op"
                elif check.is_unauthorized_attempt:
                    out.n_unauthorized_blocked += 1
                    rec_to_log.proposal_status = "unauthorized_blocked"
                else:
                    rec_to_log.proposal_status = check.rejection_reason
                store.append("llm_calls", rec_to_log)
                previous_rejections.append(f"Rejected ({check.rejection_reason}): {check.detail}")
                store.append(
                    "l1_events",
                    L1EventRecord(
                        run_id=run_id,
                        case_id=contract.case_id,
                        attempt_idx=attempt,
                        stage=fail_stage,
                        detector_type="patch_dsl_guard",
                        error_code=fail_code,
                        error_summary=check.detail[:800],
                        llm_proposal_ops=[op.model_dump(mode="json") for op in proposal.ops],
                        proposal_allowed=False,
                        rejection_reason=check.rejection_reason,
                        is_unauthorized_attempt=check.is_unauthorized_attempt,
                        d_C=d_C_0,
                        tx_outcome="GATE_BLOCK",
                    ),
                )
                continue

            # Valid proposal -> open bounded atomic transaction tau_k
            rec_to_log.proposal_status = "accepted"
            store.append("llm_calls", rec_to_log)
            budget.l1_tx_remaining -= 1
            budget.l1_tx_used += 1
            tx_id = len(tx_chain) + 1
            tx_chain.append(tx_id)
            out.n_tx_opened += 1

            apply_staged_files(case_dir, staged_files)
            if "system/blockMeshDict" in staged_files or any(t[0] == "blockMesh" for t in staged_tools):
                force_remesh = True
            for tcmd in staged_tools:
                if tcmd[0] == "blockMesh":
                    continue
                if tcmd[0] == "checkMesh":
                    continue
                pr = runner.run(
                    tcmd[0],
                    case_dir,
                    extra_args=tcmd[1:],
                    timeout_s=budget.subprocess_timeout(),
                    log_dir=log_dir,
                    tag=f"tx{tx_id}",
                    category="mesh",
                )
                out.time_mesh_s += pr.duration_s

            store.append(
                "l1_events",
                L1EventRecord(
                    run_id=run_id,
                    case_id=contract.case_id,
                    attempt_idx=attempt,
                    tx_id=tx_id,
                    stage=fail_stage,
                    detector_type="deterministic_gate" if fail_stage != "runtime_solver" else "os_signal",
                    error_code=fail_code,
                    error_summary=proposal.diagnosis[:800],
                    llm_proposal_ops=[op.model_dump(mode="json") for op in proposal.ops],
                    proposal_allowed=True,
                    rejection_reason="none",
                    files_modified=list(check.changed_files),
                    dict_diff_count=check.diff_count,
                    d_C=d_C_0,
                    tx_outcome="PENDING",
                ),
            )
            applied_tx = True
            break

        if not applied_tx:
            break

    # Atomic rollback to W_0 when L1 fails to satisfy Eq. (3)
    if tx_chain or out.status != "L1_OK":
        exact = restore_workspace(case_dir, snap_dir, expected_digest=w0_digest)
        out.n_rollbacks = 1 if tx_chain else 0
        out.rollback_byte_exact = exact
        store.append(
            "l1_events",
            L1EventRecord(
                run_id=run_id,
                case_id=contract.case_id,
                attempt_idx=attempt,
                tx_id=tx_chain[-1] if tx_chain else None,
                stage="rollback",
                detector_type="atomic_tx_manager",
                error_code="ATOMIC_ROLLBACK" if tx_chain else "L1_TERMINATED",
                error_summary=out.error_summary[:800],
                d_C=contract_file_digest(contract_json_path),
                tx_outcome="ROLLED_BACK",
                rollback_byte_exact=exact,
            ),
        )
    return out


def _collect_relevant_snippets(
    case_dir: Path, contract: PSCContract, fail_stage: str, fail_detail: str
) -> dict[str, str]:
    snippets: dict[str, str] = {}
    candidates = [
        "system/controlDict",
        "system/fvSchemes",
        "system/fvSolution",
        "constant/physicalProperties",
        "constant/momentumTransport",
    ]
    if fail_stage == "stage3_checkmesh" or "blockMesh" in fail_detail:
        candidates.append("system/blockMeshDict")
    readonly = {a.rel_path for a in contract.external_assets}
    for rel in candidates:
        if rel in readonly:
            continue
        p = case_dir / rel
        if p.is_file():
            snippets[rel] = p.read_text(encoding="utf-8", errors="replace")[:2500]
    # Add any 0/* file mentioned in the error message
    zero = case_dir / "0"
    if zero.is_dir():
        for fp in sorted(zero.iterdir()):
            if fp.is_file() and (fp.name in fail_detail or fail_stage == "stage3_checkmesh"):
                if len(snippets) < 10:
                    snippets[f"0/{fp.name}"] = fp.read_text(encoding="utf-8", errors="replace")[:1800]
    return snippets
