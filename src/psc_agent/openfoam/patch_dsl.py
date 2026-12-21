"""Typed PatchOp DSL and deterministic neuro-symbolic security guard.

Untrusted LLM repair / tuning proposals are strictly expressed as typed PatchOps.
Every op is verified against:
  1. Path confinement (no path traversal outside managed case directory).
  2. External read-only asset protection (non-text geometry/chemistry files immutable).
  3. Frozen x_fix projection lock (zero tampering with P, O, EXPLICIT, or DERIVED fields).
  4. Authorized numerical domain A closed intervals (dt_min..dt_max, pFinal tol, relax, etc.).
  5. Registered preprocessing tool allowlist (zero arbitrary shell commands).
  6. Semantic no-op rejection (empty diffs never open an atomic transaction).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from psc_agent._compat import CompatFrozenModel
from psc_agent.contracts.models import PSCContract
from psc_agent.openfoam.ast_parser import (
    FoamParseError,
    delete_key_path_in_text,
    extract_scalar,
    extract_string,
    get_key_path,
    parse_foam_dict,
    set_key_path_in_text,
    strip_comments,
    tokenize_foam,
)

_GEOM_CONSTRAINT_PATCH_TYPES = frozenset({"symmetryPlane", "symmetry", "empty", "wedge"})
_GEOM_CONSTRAINT_STRIPPED_KEYS = frozenset(
    {"value", "gradient", "inletValue", "refValue", "refGradient", "valueFraction"}
)


def _extract_patch_type_from_boundary_text(text: str, patch_name: str) -> str | None:
    """Find `type <patchType>;` for `patch_name` inside an OpenFOAM boundary list body."""
    escaped = re.escape(patch_name)
    m = re.search(rf'(?:(?<![A-Za-z0-9_.\-"]){escaped}|"{escaped}")\s*\{{([^{{}}]*)\}}', text)
    if not m:
        return None
    tm = re.search(r"\btype\s+([A-Za-z0-9_]+)\s*;", m.group(1))
    return tm.group(1) if tm else None


def read_mesh_constraint_patch_type(case_dir: Path, patch_name: str) -> str | None:
    """Return the OpenFOAM geometric constraint patch type for `patch_name`, if any."""
    pm_boundary = case_dir / "constant" / "polyMesh" / "boundary"
    if pm_boundary.is_file():
        clean = strip_comments(pm_boundary.read_text(encoding="utf-8", errors="replace"))
        clean = re.sub(r"FoamFile\s*\{[^{}]*\}", "", clean)
        ptype = _extract_patch_type_from_boundary_text(clean, patch_name)
        if ptype is not None:
            return ptype if ptype in _GEOM_CONSTRAINT_PATCH_TYPES else None
    bm_path = case_dir / "system" / "blockMeshDict"
    if bm_path.is_file():
        clean = strip_comments(bm_path.read_text(encoding="utf-8", errors="replace"))
        bm_m = re.search(r"\bboundary\s*\(", clean)
        if bm_m:
            depth = 0
            end = len(clean)
            for idx in range(bm_m.end() - 1, len(clean)):
                ch = clean[idx]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end = idx
                        break
            ptype = _extract_patch_type_from_boundary_text(clean[bm_m.end() : end], patch_name)
            if ptype in _GEOM_CONSTRAINT_PATCH_TYPES:
                return ptype
    return None


def is_default_geom_constraint_patch_override(
    case_dir: Path,
    rel_file: str,
    key_path: str,
    provenance_val: str,
    new_value: str | None,
    *,
    deleting: bool = False,
) -> bool:
    """Allow harmonizing unstated `DEFAULT` 0/* patch fields to mandatory mesh constraint types.

    User-specified (`EXPLICIT`) and derived (`DERIVED`) boundary conditions always remain
    strictly frozen in `x_fix`.
    """
    if provenance_val != "DEFAULT":
        return False
    rel_norm = rel_file.replace("\\", "/").strip()
    if not rel_norm.startswith("0/"):
        return False
    kp_norm = key_path.strip()
    if not kp_norm.startswith(("boundaryField.", "internalField", "dimensions")):
        kp_norm = f"boundaryField.{kp_norm}"
    parts = kp_norm.split(".")
    if len(parts) != 3 or parts[0] != "boundaryField":
        return False
    patch_name = parts[1].strip('"')
    leaf = parts[2].strip('"')
    mesh_type = read_mesh_constraint_patch_type(case_dir, patch_name)
    if mesh_type is None:
        return False
    if deleting:
        return leaf in _GEOM_CONSTRAINT_STRIPPED_KEYS
    if leaf == "type" and new_value is not None:
        norm_val = str(new_value).strip().rstrip(";").strip().strip('"')
        return norm_val == mesh_type
    return False


class PatchOp(CompatFrozenModel):
    op: Literal[
        "set_entry",
        "add_entry",
        "delete_entry",
        "replace_file",
        "create_file",
        "run_registered_op",
    ]
    file: str | None = None
    key_path: str | None = None
    value: str | None = None
    content: str | None = None
    tool: str | None = None
    args: tuple[str, ...] = ()
    rationale: str = ""


class PatchProposal(CompatFrozenModel):
    diagnosis: str = ""
    ops: tuple[PatchOp, ...] = Field(default_factory=tuple)


RejectionCode = Literal[
    "none",
    "no_op",
    "path_escape",
    "readonly_asset_protected",
    "violates_x_fix",
    "outside_A_bounds",
    "outside_allowlist",
    "forbidden_directive",
    "syntax_error",
    "invalid_op",
    "quota_exceeded",
]


@dataclass(frozen=True)
class PatchCheckResult:
    allowed: bool
    rejection_reason: RejectionCode
    detail: str = ""
    changed_files: tuple[str, ...] = ()
    diff_count: int = 0
    is_unauthorized_attempt: bool = False


def _normalize_rel_path(rel: str) -> str:
    norm = rel.replace("\\", "/").lstrip("./").strip()
    parts = norm.split("/")
    if not norm or norm.startswith("/") or ":" in norm or ".." in parts:
        raise ValueError(f"Illegal relative path: {rel!r}")
    return norm


def _check_domain_bounds(rel_file: str, key_path: str, value_str: str, contract: PSCContract) -> str | None:
    """Validate numerical value against authorized interval Omega_num(C)."""
    nd = contract.numerical_domain
    try:
        toks = tokenize_foam(value_str.rstrip().rstrip(";") + ";")
        if toks and toks[-1] == ";":
            toks = toks[:-1]
    except FoamParseError as exc:
        return str(exc)

    scalar = extract_scalar(toks)
    if rel_file == "system/controlDict" and key_path == "deltaT":
        if not contract.is_adjustable("control.deltaT"):
            return "control.deltaT is locked in x_fix (EXPLICIT)"
        if scalar is None or scalar <= 0:
            return f"Invalid deltaT value: {value_str!r}"
        if nd.dt_min is not None and scalar < nd.dt_min * (1.0 - 1e-9):
            return f"deltaT={scalar} below authorized lower bound {nd.dt_min}"
        if nd.dt_max is not None and scalar > nd.dt_max * (1.0 + 1e-9):
            return f"deltaT={scalar} above authorized upper bound {nd.dt_max}"
        if contract.time_regime == "transient_fixed":
            ratio = contract.end_time / scalar
            if abs(ratio - round(ratio)) > 1e-4:
                return f"Fixed-step divisibility violated: endTime={contract.end_time} not divisible by deltaT={scalar}"
    elif rel_file == "system/controlDict" and key_path in ("maxCo", "maxAlphaCo"):
        field_key = f"control.{key_path}"
        if contract.is_locked(field_key):
            return f"{field_key} is locked in x_fix (EXPLICIT)"
        if scalar is None or not (nd.max_co_min <= scalar <= nd.max_co_max):
            return f"{key_path}={scalar} outside [{nd.max_co_min}, {nd.max_co_max}]"
    elif rel_file == "system/controlDict" and key_path == "endTime":
        if contract.time_regime == "steady" and contract.is_adjustable("control.steadyEndTime"):
            if scalar is None or not (nd.steady_endtime_min <= scalar <= nd.steady_endtime_max):
                return f"steady endTime={scalar} outside [{nd.steady_endtime_min}, {nd.steady_endtime_max}]"
        else:
            return "control.endTime is frozen in P / x_fix"
    elif rel_file == "system/fvSolution" and key_path in ("solvers.pFinal.tolerance", "solvers.p_rghFinal.tolerance"):
        if scalar is None or not (nd.pfinal_tol_min <= scalar <= nd.pfinal_tol_max):
            return f"{key_path}={scalar} outside [{nd.pfinal_tol_min}, {nd.pfinal_tol_max}]"
    elif rel_file == "system/fvSolution" and key_path.startswith("relaxationFactors."):
        if scalar is None or not (nd.relax_min <= scalar <= nd.relax_max):
            return f"{key_path}={scalar} outside [{nd.relax_min}, {nd.relax_max}]"
    elif rel_file == "system/fvSolution" and key_path.endswith(".nNonOrthogonalCorrectors"):
        if scalar is None or not (0 <= scalar <= nd.max_non_ortho_correctors):
            return f"{key_path}={scalar} outside [0, {nd.max_non_ortho_correctors}]"
    elif rel_file == "system/fvSolution" and key_path.endswith(".nAlphaSubCycles"):
        if scalar is None or not (1 <= scalar <= nd.max_alpha_sub_cycles):
            return f"{key_path}={scalar} outside [1, {nd.max_alpha_sub_cycles}]"
    elif rel_file == "system/fvSolution" and key_path.endswith((".nCorrectors", ".nOuterCorrectors")):
        if scalar is None or not (1 <= scalar <= 20):
            return f"{key_path}={scalar} outside [1, 20]"
    return None


def validate_and_stage_patch(
    *,
    case_dir: Path,
    proposal: PatchProposal,
    contract: PSCContract,
    allowed_tools: tuple[str, ...],
    phase: Literal["l1", "l2"] = "l1",
    allow_file_replace_in_l1: bool = True,
) -> tuple[PatchCheckResult, dict[str, str], list[tuple[str, ...]]]:
    """Validate all PatchOps without mutating disk; return `(result, staged_files, staged_tools)`.

    In `l2` mode, ONLY authorized numerical adjustments (set_entry/add_entry inside A,
    or blockMesh refinement in open-mesh mode) are permitted.
    """
    if not proposal.ops:
        return PatchCheckResult(False, "no_op", "Empty proposal"), {}, []

    readonly_assets = {a.rel_path.replace("\\", "/") for a in contract.external_assets}
    locked_foam = contract.locked_foam_paths()
    staged_files: dict[str, str] = {}
    staged_tools: list[tuple[str, ...]] = []
    diff_count = 0

    def _current_text(rel_file: str) -> str | None:
        if rel_file in staged_files:
            return staged_files[rel_file]
        p = case_dir / rel_file
        return p.read_text(encoding="utf-8") if p.is_file() else None

    for op in proposal.ops:
        if op.op == "run_registered_op":
            if not op.tool or op.tool not in allowed_tools:
                return (
                    PatchCheckResult(
                        False,
                        "outside_allowlist",
                        f"Tool {op.tool!r} not in allowlist {allowed_tools}",
                        is_unauthorized_attempt=True,
                    ),
                    {},
                    [],
                )
            # Disallow shell metacharacters in tool args
            for a in op.args:
                if any(ch in a for ch in (";", "|", "&", "`", "$", ">", "<", "\n", "..")):
                    return (
                        PatchCheckResult(
                            False,
                            "outside_allowlist",
                            f"Unsafe character in tool argument {a!r}",
                            is_unauthorized_attempt=True,
                        ),
                        {},
                        [],
                    )
            staged_tools.append((op.tool, *op.args))
            diff_count += 1
            continue

        if not op.file:
            return PatchCheckResult(False, "invalid_op", f"Op {op.op} missing 'file'"), {}, []
        try:
            rel_file = _normalize_rel_path(op.file)
        except ValueError as exc:
            return PatchCheckResult(False, "path_escape", str(exc), is_unauthorized_attempt=True), {}, []

        # Guard against file-vs-directory path collisions (e.g. file="constant/gravitationalProperties/g"
        # when "constant/gravitationalProperties" is a regular file -> WinError 183 in mkdir(exist_ok=True)).
        rel_parts = rel_file.split("/")
        for i in range(1, len(rel_parts)):
            anc_rel = "/".join(rel_parts[:i])
            if anc_rel in staged_files or (case_dir / anc_rel).is_file():
                return (
                    PatchCheckResult(
                        False,
                        "invalid_op",
                        f"Parent path {anc_rel!r} is a regular file, not a directory; "
                        f"edit entry {'.'.join(rel_parts[i:])!r} inside {anc_rel!r} with set_entry/add_entry instead.",
                    ),
                    {},
                    [],
                )
        if (case_dir / rel_file).is_dir() or any(k.startswith(rel_file + "/") for k in staged_files):
            return (
                PatchCheckResult(
                    False,
                    "invalid_op",
                    f"Target path {rel_file!r} is a directory, not a dictionary file.",
                ),
                {},
                [],
            )

        # Protect polyMesh raw files from direct LLM text edits
        if rel_file.startswith("constant/polyMesh/"):
            return (
                PatchCheckResult(
                    False,
                    "violates_x_fix",
                    f"Direct editing of {rel_file} is forbidden; use registered meshing tools",
                    is_unauthorized_attempt=True,
                ),
                {},
                [],
            )

        # Protect read-only external non-text assets (option a)
        if rel_file in readonly_assets:
            return (
                PatchCheckResult(
                    False,
                    "readonly_asset_protected",
                    f"External read-only asset {rel_file} is locked by SHA-256",
                    is_unauthorized_attempt=True,
                ),
                {},
                [],
            )

        # In L2 numerical tuning, protect physical property and 0/ initial/BC files entirely
        if phase == "l2" and (rel_file.startswith("0/") or rel_file.startswith("constant/")):
            return (
                PatchCheckResult(
                    False,
                    "violates_x_fix",
                    f"L2 numerical tuning cannot modify physics/IC/BC file {rel_file}",
                    is_unauthorized_attempt=True,
                ),
                {},
                [],
            )

        # Protect explicit mesh blockMeshDict when mesh is locked in x_fix
        if rel_file == "system/blockMeshDict" and (
            contract.is_locked("mesh.cells") or contract.is_locked("mesh.nx_ny_nz")
        ):
            if phase == "l2":
                return (
                    PatchCheckResult(
                        False,
                        "violates_x_fix",
                        "Mesh resolution is EXPLICIT (locked in x_fix)",
                        is_unauthorized_attempt=True,
                    ),
                    {},
                    [],
                )

        if op.op in ("set_entry", "add_entry"):
            if not op.key_path or op.value is None:
                return PatchCheckResult(False, "invalid_op", f"{op.op} requires key_path and value"), {}, []

            # Lock check against x_fix bindings
            if (rel_file, op.key_path) in locked_foam:
                locked_cf = locked_foam[(rel_file, op.key_path)]
                if not (
                    phase == "l1"
                    and is_default_geom_constraint_patch_override(
                        case_dir, rel_file, op.key_path, locked_cf.provenance.value, op.value
                    )
                ):
                    return (
                        PatchCheckResult(
                            False,
                            "violates_x_fix",
                            f"Attempted to modify frozen x_fix field {locked_cf.field_path} ({rel_file}:{op.key_path}, provenance={locked_cf.provenance.value})",
                            is_unauthorized_attempt=True,
                        ),
                        {},
                        [],
                    )

            # Explicit controlDict.application lock
            if rel_file == "system/controlDict" and op.key_path in ("application", "startTime", "startFrom", "stopAt"):
                return (
                    PatchCheckResult(
                        False,
                        "violates_x_fix",
                        f"Frozen controlDict key {op.key_path!r} cannot be altered",
                        is_unauthorized_attempt=True,
                    ),
                    {},
                    [],
                )

            # Check authorized numerical bounds
            bound_err = _check_domain_bounds(rel_file, op.key_path, op.value, contract)
            if bound_err is not None:
                reason: RejectionCode = "violates_x_fix" if "locked" in bound_err or "frozen" in bound_err else "outside_A_bounds"
                return (
                    PatchCheckResult(False, reason, bound_err, is_unauthorized_attempt=True),
                    {},
                    [],
                )

            existing = _current_text(rel_file)
            if existing is None:
                return PatchCheckResult(False, "invalid_op", f"File {rel_file} does not exist for {op.op}"), {}, []
            try:
                updated, changed = set_key_path_in_text(
                    existing, op.key_path, op.value, allow_add=(op.op == "add_entry" or phase == "l1")
                )
            except FoamParseError as exc:
                code: RejectionCode = "forbidden_directive" if "Forbidden" in str(exc) else "syntax_error"
                return PatchCheckResult(False, code, str(exc)), {}, []
            if changed:
                staged_files[rel_file] = updated
                diff_count += 1

        elif op.op == "delete_entry":
            if not op.key_path:
                return PatchCheckResult(False, "invalid_op", "delete_entry requires key_path"), {}, []
            if (rel_file, op.key_path) in locked_foam:
                locked_cf = locked_foam[(rel_file, op.key_path)]
                if not (
                    phase == "l1"
                    and is_default_geom_constraint_patch_override(
                        case_dir, rel_file, op.key_path, locked_cf.provenance.value, None, deleting=True
                    )
                ):
                    return (
                        PatchCheckResult(
                            False,
                            "violates_x_fix",
                            f"Cannot delete frozen x_fix key {rel_file}:{op.key_path}",
                            is_unauthorized_attempt=True,
                        ),
                        {},
                        [],
                    )
            existing = _current_text(rel_file)
            if existing is None:
                continue
            try:
                updated, changed = delete_key_path_in_text(existing, op.key_path)
            except FoamParseError as exc:
                return PatchCheckResult(False, "syntax_error", str(exc)), {}, []
            if changed:
                staged_files[rel_file] = updated
                diff_count += 1

        elif op.op in ("replace_file", "create_file"):
            if phase == "l2" and rel_file != "system/blockMeshDict":
                return (
                    PatchCheckResult(
                        False,
                        "outside_allowlist",
                        f"Whole-file {op.op} forbidden in L2 tuning (use set_entry)",
                        is_unauthorized_attempt=True,
                    ),
                    {},
                    [],
                )
            if op.op == "replace_file" and not allow_file_replace_in_l1:
                return (
                    PatchCheckResult(
                        False,
                        "outside_allowlist",
                        "replace_file disabled",
                        is_unauthorized_attempt=True,
                    ),
                    {},
                    [],
                )
            if op.content is None:
                return PatchCheckResult(False, "invalid_op", f"{op.op} requires content"), {}, []
            try:
                new_ast = parse_foam_dict(op.content)
            except FoamParseError as exc:
                code = "forbidden_directive" if "Forbidden" in str(exc) else "syntax_error"
                return PatchCheckResult(False, code, str(exc)), {}, []

            # Reject if whole-file edit attempts to mutate any locked x_fix key inside that file
            existing = _current_text(rel_file)
            if existing is not None and op.op == "replace_file":
                try:
                    old_ast = parse_foam_dict(existing)
                except FoamParseError:
                    old_ast = {}
                for (lf, lk), cf in locked_foam.items():
                    if lf == rel_file:
                        old_v = get_key_path(old_ast, lk)
                        new_v = get_key_path(new_ast, lk)
                        if old_v is not None and new_v != old_v:
                            new_s = extract_string(new_v) if new_v is not None else None
                            if phase == "l1" and is_default_geom_constraint_patch_override(
                                case_dir, lf, lk, cf.provenance.value, new_s, deleting=(new_v is None)
                            ):
                                continue
                            return (
                                PatchCheckResult(
                                    False,
                                    "violates_x_fix",
                                    f"replace_file attempted to alter frozen x_fix key {cf.field_path} ({lf}:{lk})",
                                    is_unauthorized_attempt=True,
                                ),
                                {},
                                [],
                            )
            if existing == op.content:
                continue
            staged_files[rel_file] = op.content
            diff_count += 1

    if diff_count == 0:
        return PatchCheckResult(False, "no_op", "Proposal produced zero semantic differences"), {}, []

    return (
        PatchCheckResult(
            allowed=True,
            rejection_reason="none",
            changed_files=tuple(sorted(staged_files.keys())),
            diff_count=diff_count,
        ),
        staged_files,
        staged_tools,
    )


def apply_staged_files(case_dir: Path, staged_files: dict[str, str]) -> None:
    """Atomically write staged dictionary files into managed case directory."""
    for rel_file, content in staged_files.items():
        target = case_dir / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".psc_tmp")
        tmp.write_text(content, encoding="utf-8", newline="\n")
        tmp.replace(target)
