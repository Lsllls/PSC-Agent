"""Non-intrusive OpenFOAM Foundation 10 runtime functionObjects for exact conservation integration.

Injects read-only `functions { ... }` entries into `system/controlDict` immediately before launch
(without altering PDE discretization, BCs, or solution variables) so transient solvers accumulate
per-time-step boundary flux integrals and domain volume/mass histories with zero sampling gap.
"""

from __future__ import annotations

import re
from pathlib import Path

from psc_agent.openfoam.ast_parser import extract_polymesh_boundary_patches, strip_comments

_MARKER_BEGIN = "// === PSC_AGENT_AUDIT_FUNCTIONS_BEGIN ==="
_MARKER_END = "// === PSC_AGENT_AUDIT_FUNCTIONS_END ==="


def strip_psc_functions(control_dict_text: str) -> str:
    """Remove previously injected PSC audit functionObjects block (idempotent)."""
    pattern = re.compile(
        re.escape(_MARKER_BEGIN) + r".*?" + re.escape(_MARKER_END) + r"\s*",
        flags=re.S,
    )
    return pattern.sub("", control_dict_text)


def inject_conservation_function_objects(
    case_dir: Path,
    *,
    solver: str,
    phase_field: str | None = None,
    write_precision: int = 12,
    export_rho: bool = False,
) -> Path:
    """Attach solver-appropriate read-only OpenFOAM 10 functionObjects for 100% conservation coverage."""
    cd_path = case_dir / "system" / "controlDict"
    text = strip_psc_functions(cd_path.read_text(encoding="utf-8"))

    # Enforce high ASCII writePrecision so fidelity metrics avoid 6-digit truncation noise
    if re.search(r"\bwritePrecision\s+\d+\s*;", text):
        text = re.sub(r"\bwritePrecision\s+\d+\s*;", f"writePrecision {write_precision};", text)
    else:
        text += f"\nwritePrecision {write_precision};\n"

    boundary_path = case_dir / "constant" / "polyMesh" / "boundary"
    patches: dict[str, str] = {}
    if boundary_path.is_file():
        patches = extract_polymesh_boundary_patches(boundary_path)
    active_patches = [
        name for name, ptype in patches.items()
        if ptype not in ("empty", "wedge", "symmetry", "symmetryPlane")
    ]

    blocks: list[str] = []

    if solver in ("rhoCentralFoam", "reactingFoam"):
        blocks.append(_vol_integrate_block("psc_mass_vol", "rho"))
        for pname in active_patches:
            blocks.append(_patch_flux_block(f"psc_phi_{pname}", pname, "phi"))
    elif solver == "interFoam":
        af = phase_field or _detect_alpha_field(case_dir)
        if af:
            blocks.append(_vol_integrate_block("psc_alpha_vol", af))
            blocks.append(_vol_op_block("psc_alpha_min", af, "min"))
            blocks.append(_vol_op_block("psc_alpha_max", af, "max"))
            for pname in active_patches:
                blocks.append(_patch_flux_block(f"psc_phi_{pname}", pname, "phi"))
                blocks.append(_patch_weighted_flux_block(f"psc_alphaPhi_{pname}", pname, af))
    elif solver == "shallowWaterFoam":
        blocks.append(_vol_integrate_block("psc_h_vol", "h"))
        for pname in active_patches:
            blocks.append(_patch_flux_block(f"psc_phiv_{pname}", pname, "phi"))
    elif solver == "pimpleFoam":
        for pname in active_patches:
            blocks.append(_patch_flux_block(f"psc_phi_{pname}", pname, "phi"))
    elif solver in ("buoyantFoam", "pisoFoam"):
        for pname in active_patches:
            blocks.append(_patch_flux_block(f"psc_phi_{pname}", pname, "phi"))

    if export_rho and solver in ("buoyantFoam", "reactingFoam", "rhoCentralFoam", "rhoSimpleFoam"):
        blocks.append(
            "    psc_write_rho\n"
            "    {\n"
            "        type            writeObjects;\n"
            '        libs            ("libutilityFunctionObjects.so");\n'
            "        objects         (rho);\n"
            "        writeControl    writeTime;\n"
            "    }"
        )

    if not blocks:
        cd_path.write_text(text, encoding="utf-8", newline="\n")
        return cd_path

    # Avoid colliding with any existing `functions { ... }` block by merging if absent
    clean = strip_comments(text)
    if re.search(r"\bfunctions\s*\{", clean):
        # Insert right after first `functions {`
        inner = "\n".join(blocks)
        injected = f"\n{_MARKER_BEGIN}\n{inner}\n{_MARKER_END}\n"
        text = re.sub(r"(\bfunctions\s*\{)", r"\1" + injected, text, count=1)
    else:
        inner = "\n".join(blocks)
        text = (
            text.rstrip()
            + f"\n\n{_MARKER_BEGIN}\nfunctions\n{{\n{inner}\n}}\n{_MARKER_END}\n"
        )
    cd_path.write_text(text, encoding="utf-8", newline="\n")
    return cd_path


def _detect_alpha_field(case_dir: Path) -> str | None:
    zero = case_dir / "0"
    if not zero.is_dir():
        return None
    for p in sorted(zero.iterdir()):
        if p.is_file() and p.name.startswith("alpha.") and not p.name.endswith(".orig"):
            return p.name
    return None


def _vol_integrate_block(name: str, field: str) -> str:
    return (
        f"    {name}\n"
        f"    {{\n"
        f"        type            volFieldValue;\n"
        f"        libs            (\"libfieldFunctionObjects.so\");\n"
        f"        log             false;\n"
        f"        writeFields     false;\n"
        f"        writeControl    timeStep;\n"
        f"        writeInterval   1;\n"
        f"        regionType      all;\n"
        f"        operation       volIntegrate;\n"
        f"        fields          ({field});\n"
        f"    }}"
    )


def _vol_op_block(name: str, field: str, operation: str) -> str:
    return (
        f"    {name}\n"
        f"    {{\n"
        f"        type            volFieldValue;\n"
        f"        libs            (\"libfieldFunctionObjects.so\");\n"
        f"        log             false;\n"
        f"        writeFields     false;\n"
        f"        writeControl    timeStep;\n"
        f"        writeInterval   1;\n"
        f"        regionType      all;\n"
        f"        operation       {operation};\n"
        f"        fields          ({field});\n"
        f"    }}"
    )


def _patch_flux_block(name: str, patch: str, field: str) -> str:
    return (
        f"    {name}\n"
        f"    {{\n"
        f"        type            surfaceFieldValue;\n"
        f"        libs            (\"libfieldFunctionObjects.so\");\n"
        f"        log             false;\n"
        f"        writeFields     false;\n"
        f"        writeControl    timeStep;\n"
        f"        writeInterval   1;\n"
        f"        regionType      patch;\n"
        f"        name            {patch};\n"
        f"        operation       sum;\n"
        f"        fields          ({field});\n"
        f"    }}"
    )


def _patch_weighted_flux_block(name: str, patch: str, alpha_field: str) -> str:
    return (
        f"    {name}\n"
        f"    {{\n"
        f"        type            surfaceFieldValue;\n"
        f"        libs            (\"libfieldFunctionObjects.so\");\n"
        f"        log             false;\n"
        f"        writeFields     false;\n"
        f"        writeControl    timeStep;\n"
        f"        writeInterval   1;\n"
        f"        regionType      patch;\n"
        f"        name            {patch};\n"
        f"        weightField     phi;\n"
        f"        operation       sum;\n"
        f"        fields          ({alpha_field});\n"
        f"    }}"
    )
