"""OpenFOAM ASCII dictionary AST parser, dotted key-path query/mutation, and cross-dict consistency checks.

Fail-closed on unbalanced braces, unterminated entries, `#include`/`#codeStream` directives,
and binary dictionaries so untrusted LLM text cannot smuggle arbitrary C++ execution.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any


class FoamParseError(ValueError):
    """Raised when an OpenFOAM ASCII dictionary is malformed or uses forbidden directives."""


_TOKEN_RE = re.compile(
    r'"[^"\n]*"'
    r"|[A-Za-z_][A-Za-z0-9_]*\([^;\s{}]*\)"
    r"|[{}();\[\]]"
    r"|[^\s{}();\[\]]+"
)

# Forbidden OpenFOAM preprocessing directives that could execute arbitrary code or escape workspace
_FORBIDDEN_DIRECTIVE_RE = re.compile(r"#(?:codeStream|calc|eval|includeEtc|includeIfPresent|include|sinclude)\b")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def tokenize_foam(text: str, allow_directives: bool = False) -> list[str]:
    clean = strip_comments(text)
    if not allow_directives:
        m = _FORBIDDEN_DIRECTIVE_RE.search(clean)
        if m:
            raise FoamParseError(f"Forbidden OpenFOAM directive {m.group(0)!r} rejected by TCB")
    if re.search(r"\bformat\s+binary\s*;", clean):
        raise FoamParseError("Binary format dictionary rejected; ASCII required for AST governance")
    return _TOKEN_RE.findall(clean)


def parse_foam_dict(text: str, allow_directives: bool = False) -> dict[str, Any]:
    """Parse an OpenFOAM dictionary into nested `dict` (subdicts) and `list[str]` (entries)."""
    vals = tokenize_foam(text, allow_directives=allow_directives)
    idx = 0
    n = len(vals)

    def _parse_block(close_tok: str | None = None) -> dict[str, Any]:
        nonlocal idx
        out: dict[str, Any] = {}
        while idx < n:
            tok = vals[idx]
            if tok == ";":
                idx += 1
                continue
            if close_tok is not None and tok == close_tok:
                idx += 1
                return out
            key = tok
            idx += 1
            if key in "{}();[]":
                raise FoamParseError(f"Unexpected delimiter {key!r} where dictionary key expected")
            if key in out:
                raise FoamParseError(f"Duplicate dictionary key {key!r}")
            if idx < n and vals[idx] == "{":
                idx += 1
                out[key] = _parse_block("}")
                continue
            entry: list[str] = []
            stack: list[str] = []
            while idx < n:
                t = vals[idx]
                idx += 1
                if t == ";" and not stack:
                    break
                if t in ("(", "[", "{"):
                    stack.append({"(": ")", "[": "]", "{": "}"}[t])
                elif t in (")", "]", "}"):
                    if not stack or stack.pop() != t:
                        raise FoamParseError(f"Unbalanced delimiter {t!r} in entry {key!r}")
                entry.append(t)
            else:
                raise FoamParseError(f"Unterminated dictionary entry {key!r} (missing ';')")
            out[key] = entry
        if close_tok is not None:
            raise FoamParseError(f"Missing closing delimiter {close_tok!r}")
        return out

    return _parse_block(None)


def _split_key_path(key_path: str) -> list[str]:
    """Split a dotted OpenFOAM key path while preserving dots inside double-quoted keys (e.g. `solvers."alpha.fuel.*".nAlphaSubCycles`)."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    for ch in key_path:
        if ch == '"':
            in_quotes = not in_quotes
            buf.append(ch)
        elif ch == "." and not in_quotes:
            if buf:
                parts.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def get_key_path(ast: dict[str, Any], key_path: str) -> Any:
    """Resolve dotted path like `solvers.pFinal.tolerance` or `solvers."alpha.fuel.*".nAlphaSubCycles`."""
    cur: Any = ast
    for part in _split_key_path(key_path):
        if not isinstance(cur, dict):
            return None
        if part in cur:
            cur = cur[part]
        elif f'"{part}"' in cur:
            cur = cur[f'"{part}"']
        elif part.strip('"') in cur:
            cur = cur[part.strip('"')]
        else:
            return None
    return cur


def extract_scalar(entry: Any) -> float | None:
    """Extract scalar float from an OpenFOAM entry token list like `['1e-05']`, `['[0','2',...']','1e-05']`, or `['uniform','300']`."""
    if not isinstance(entry, list) or not entry:
        return None
    # Scan from the end skipping closing brackets
    tok = entry[-1]
    try:
        v = float(tok)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def extract_vector(entry: Any) -> list[float] | None:
    """Extract 3-component vector from `['uniform', '(', '1', '0', '0', ')']` or `['(', '1', '0', '0', ')']`."""
    if not isinstance(entry, list):
        return None
    try:
        i0 = entry.index("(")
        i1 = entry.index(")", i0 + 1)
    except ValueError:
        return None
    inner = entry[i0 + 1 : i1]
    if len(inner) != 3:
        return None
    try:
        vec = [float(x) for x in inner]
        return vec if all(math.isfinite(x) for x in vec) else None
    except ValueError:
        return None


def extract_string(entry: Any) -> str | None:
    if isinstance(entry, list) and entry:
        return " ".join(entry).strip()
    return None


def extract_dimensions_header(ast: dict[str, Any]) -> tuple[int, int, int, int, int, int, int] | None:
    """Extract `[M L T Theta N I J]` from top-level `dimensions` entry of a `0/*` field file."""
    entry = ast.get("dimensions")
    if not isinstance(entry, list):
        return None
    return _extract_bracket_dims(entry)


def extract_entry_dimensions(entry: Any) -> tuple[int, int, int, int, int, int, int] | None:
    """Extract inline `[M L T Theta N I J]` from e.g. `nu [0 2 -1 0 0 0 0] 1e-05;`."""
    if not isinstance(entry, list):
        return None
    return _extract_bracket_dims(entry)


def _extract_bracket_dims(entry: list[str]) -> tuple[int, int, int, int, int, int, int] | None:
    try:
        i0 = entry.index("[")
        i1 = entry.index("]", i0 + 1)
    except ValueError:
        return None
    nums = entry[i0 + 1 : i1]
    if len(nums) != 7:
        return None
    try:
        return tuple(int(float(x)) for x in nums)  # type: ignore[return-value]
    except ValueError:
        return None


def extract_blockmesh_patches(text: str) -> dict[str, str]:
    """Extract `{patch_name: patch_type}` from `system/blockMeshDict`."""
    ast = parse_foam_dict(text)
    boundary = ast.get("boundary")
    if not isinstance(boundary, list):
        return {}
    patches: dict[str, str] = {}
    # Walk flat token list inside `boundary ( name { type wall; ... } ... )`
    i = 0
    n = len(boundary)
    while i < n:
        if boundary[i] in ("(", ")"):
            i += 1
            continue
        name = boundary[i].strip('"')
        if i + 1 < n and boundary[i + 1] == "{":
            depth = 1
            j = i + 2
            ptype = "patch"
            while j < n and depth > 0:
                if boundary[j] == "{":
                    depth += 1
                elif boundary[j] == "}":
                    depth -= 1
                elif depth == 1 and boundary[j] == "type" and j + 1 < n:
                    ptype = boundary[j + 1].rstrip(";")
                j += 1
            patches[name] = ptype
            i = j
        else:
            i += 1
    return patches


def extract_blockmesh_cell_counts(text: str) -> list[tuple[int, int, int]]:
    """Extract `(nx, ny, nz)` cell counts for every `hex (...) (nx ny nz)` block."""
    clean = strip_comments(text)
    matches = re.findall(
        r"\bhex\s*\([^)]+\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)",
        clean,
    )
    return [(int(a), int(b), int(c)) for a, b, c in matches]


def extract_polymesh_boundary_patches(boundary_file: Path) -> dict[str, str]:
    """Parse `constant/polyMesh/boundary` and return `{patch_name: patch_type}`."""
    text = strip_comments(boundary_file.read_text(encoding="utf-8", errors="replace"))
    text = re.sub(r"FoamFile\s*\{[^{}]*\}", "", text)
    m = re.search(r"(\d+)\s*\((.*)\)\s*$", text, re.S)
    if not m:
        raise FoamParseError(f"Cannot parse polyMesh/boundary: {boundary_file}")
    body = m.group(2)
    patches: dict[str, str] = {}
    for pm in re.finditer(r"([A-Za-z0-9_.\-]+)\s*\{([^{}]*)\}", body):
        pname = pm.group(1)
        tm = re.search(r"\btype\s+([A-Za-z0-9_]+)\s*;", pm.group(2))
        patches[pname] = tm.group(1) if tm else "patch"
    return patches


def render_foam_dict(ast: dict[str, Any], indent: int = 0) -> str:
    """Serialize a parsed OpenFOAM AST back into deterministic clean ASCII syntax."""
    lines: list[str] = []
    pad = "    " * indent
    for key, val in ast.items():
        if isinstance(val, dict):
            lines.append(f"{pad}{key}")
            lines.append(f"{pad}{{")
            lines.append(render_foam_dict(val, indent + 1))
            lines.append(f"{pad}}}")
            if indent == 0:
                lines.append("")
        elif isinstance(val, list):
            formatted = _format_token_list(val)
            lines.append(f"{pad}{key} {formatted};")
        else:
            lines.append(f"{pad}{key} {val};")
    return "\n".join(lines)


def _format_token_list(toks: list[str]) -> str:
    out: list[str] = []
    for t in toks:
        if not out:
            out.append(t)
        elif t in (")", "]", ";"):
            out[-1] = out[-1] + t
        elif out[-1] in ("(", "["):
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out)


def set_key_path_in_text(text: str, key_path: str, new_value_str: str, *, allow_add: bool = True) -> tuple[str, bool]:
    """Mutate a dotted key path inside an OpenFOAM dictionary text via AST round-trip.

    Returns `(updated_text, changed)` where `changed` compares semantic normalized tokens.
    """
    ast = parse_foam_dict(text)
    parts = _split_key_path(key_path)
    cur = ast
    for p in parts[:-1]:
        if p in cur and isinstance(cur[p], dict):
            cur = cur[p]
        elif f'"{p}"' in cur and isinstance(cur[f'"{p}"'], dict):
            cur = cur[f'"{p}"']
        elif p.strip('"') in cur and isinstance(cur[p.strip('"')], dict):
            cur = cur[p.strip('"')]
        elif allow_add:
            cur[p] = {}
            cur = cur[p]
        else:
            raise FoamParseError(f"Parent subdictionary {p!r} missing for {key_path!r}")
    leaf = parts[-1]
    actual_leaf = (
        leaf
        if leaf in cur
        else (f'"{leaf}"' if f'"{leaf}"' in cur else (leaf.strip('"') if leaf.strip('"') in cur else leaf))
    )
    if actual_leaf not in cur and not allow_add:
        raise FoamParseError(f"Key {key_path!r} does not exist and allow_add=False")

    new_tokens = tokenize_foam(new_value_str.rstrip().rstrip(";") + ";")
    if new_tokens and new_tokens[-1] == ";":
        new_tokens = new_tokens[:-1]

    old_val = cur.get(actual_leaf)
    if isinstance(old_val, list) and _tokens_semantically_equal(old_val, new_tokens):
        return text, False
    cur[actual_leaf] = new_tokens
    return render_foam_dict(ast) + "\n", True


def delete_key_path_in_text(text: str, key_path: str) -> tuple[str, bool]:
    """Delete a dotted key path from an OpenFOAM dictionary text."""
    ast = parse_foam_dict(text)
    parts = _split_key_path(key_path)
    cur = ast
    for p in parts[:-1]:
        if isinstance(cur.get(p), dict):
            cur = cur[p]
        elif isinstance(cur.get(f'"{p}"'), dict):
            cur = cur[f'"{p}"']
        elif isinstance(cur.get(p.strip('"')), dict):
            cur = cur[p.strip('"')]
        else:
            return text, False
    leaf = parts[-1]
    target = leaf if leaf in cur else (f'"{leaf}"' if f'"{leaf}"' in cur else (leaf.strip('"') if leaf.strip('"') in cur else None))
    if target is None:
        return text, False
    del cur[target]
    return render_foam_dict(ast) + "\n", True


def _tokens_semantically_equal(a: list[str], b: list[str], rtol: float = 1e-12) -> bool:
    if len(a) != len(b):
        return False
    for ta, tb in zip(a, b, strict=True):
        if ta == tb:
            continue
        try:
            fa, fb = float(ta), float(tb)
            if math.isfinite(fa) and math.isfinite(fb):
                if abs(fa - fb) <= max(rtol * max(abs(fa), abs(fb)), 1e-15):
                    continue
        except ValueError:
            pass
        return False
    return True


def check_fvschemes_operators(text: str, solver: str, turb_model: str) -> list[str]:
    """Check for incomplete/ambiguous shorthand operators (e.g. `Gauss LUST un;`) and required blocks."""
    issues: list[str] = []
    try:
        ast = parse_foam_dict(text)
    except FoamParseError as exc:
        return [f"system/fvSchemes parse error: {exc}"]

    for block in ("ddtSchemes", "gradSchemes", "divSchemes", "laplacianSchemes", "interpolationSchemes", "snGradSchemes"):
        if block not in ast or not isinstance(ast[block], dict):
            issues.append(f"system/fvSchemes missing required block '{block}'")

    div_block = ast.get("divSchemes")
    if isinstance(div_block, dict):
        for k, v in div_block.items():
            if not isinstance(v, list):
                continue
            s = " ".join(v)
            # Detect LUST/linearUpwind missing explicit grad(...) scheme identifier
            if re.search(r"\bLUST\s+[A-Za-z_][A-Za-z0-9_]*$", s) and "grad(" not in s:
                issues.append(f"Ambiguous LUST operator specification in divSchemes.{k}: '{s}' (missing explicit grad(...))")
            if re.search(r"\blinearUpwind\s+[A-Za-z_][A-Za-z0-9_]*$", s) and "grad(" not in s and "default" not in s:
                issues.append(f"Ambiguous linearUpwind specification in divSchemes.{k}: '{s}'")
    return issues


def check_values_equal(actual: Any, expected: Any, rtol: float = 1e-4, atol: float = 1e-11) -> bool:
    """Compare AST-extracted scalar/vector/string value against frozen contract value."""
    if isinstance(expected, bool):
        if isinstance(actual, str):
            return (actual.lower() in ("yes", "true", "on", "1")) == expected
        return bool(actual) == expected
    if isinstance(expected, (int, float)):
        if isinstance(actual, (int, float)):
            return abs(float(actual) - float(expected)) <= max(rtol * max(abs(float(actual)), abs(float(expected))), atol)
        if isinstance(actual, list) and len(actual) == 3:
            # Speed magnitude comparison if user gave scalar speed for a 1D-aligned vector
            mag = math.sqrt(sum(float(x) ** 2 for x in actual))
            return abs(mag - abs(float(expected))) <= max(rtol * max(mag, abs(float(expected))), atol)
        return False
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        return all(check_values_equal(a, b, rtol=rtol, atol=atol) for a, b in zip(actual, expected, strict=True))
    sa = str(actual).strip().strip('"').lower()
    se = str(expected).strip().strip('"').lower()
    _bool_true = {"yes", "true", "on"}
    _bool_false = {"no", "false", "off"}
    if (sa in _bool_true and se in _bool_true) or (sa in _bool_false and se in _bool_false):
        return True
    return sa == se
