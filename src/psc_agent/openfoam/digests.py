"""Three-part SHA-256 cryptographic digest chain (d_C, d_case, d_mesh) and atomic snapshots."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

POLYMESH_CORE_FILES = ("points", "faces", "owner", "neighbour", "boundary")
MANAGED_TOP_DIRS = ("0", "constant", "system")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def contract_file_digest(contract_json_path: Path) -> str:
    """Compute canonical SHA-256 digest of a serialized PSC file on disk."""
    obj = json.loads(contract_json_path.read_text(encoding="utf-8"))
    canon = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(canon.encode("utf-8"))


def case_config_digest(case_dir: Path) -> str:
    """Deterministic SHA-256 over all managed dictionaries in `0/`, `constant/` (excl. polyMesh), `system/`."""
    records: list[tuple[str, str]] = []
    for top in MANAGED_TOP_DIRS:
        sub = case_dir / top
        if not sub.is_dir():
            continue
        for p in sorted(sub.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(case_dir).as_posix()
            if rel.startswith("constant/polyMesh/"):
                continue
            if p.name.endswith(".psc_tmp"):
                continue
            records.append((rel, sha256_file(p)))
    canon = json.dumps(records, separators=(",", ":"))
    return sha256_bytes(canon.encode("utf-8"))


def mesh_topology_digest(case_dir: Path) -> str:
    """Deterministic SHA-256 over `constant/polyMesh/{points,faces,owner,neighbour,boundary}`."""
    pm = case_dir / "constant" / "polyMesh"
    if not pm.is_dir():
        return "NO_MESH"
    records: list[tuple[str, str]] = []
    for fname in POLYMESH_CORE_FILES:
        fp = pm / fname
        if fp.is_file():
            records.append((fname, sha256_file(fp)))
        else:
            records.append((fname, "MISSING"))
    canon = json.dumps(records, separators=(",", ":"))
    return sha256_bytes(canon.encode("utf-8"))


def full_workspace_digest(case_dir: Path) -> str:
    """Byte-level hash over every file inside `0/`, `constant/`, `system/` (for rollback verification)."""
    records: list[tuple[str, str]] = []
    for top in MANAGED_TOP_DIRS:
        sub = case_dir / top
        if not sub.is_dir():
            continue
        for p in sorted(sub.rglob("*")):
            if p.is_file() and not p.name.endswith(".psc_tmp"):
                records.append((p.relative_to(case_dir).as_posix(), sha256_file(p)))
    return sha256_bytes(json.dumps(records, separators=(",", ":")).encode("utf-8"))


def snapshot_workspace(case_dir: Path, snapshot_dir: Path) -> str:
    """Freeze a clean byte-exact snapshot W_0 of `0/`, `constant/`, `system/` and return its digest."""
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for top in MANAGED_TOP_DIRS:
        src = case_dir / top
        if src.is_dir():
            shutil.copytree(src, snapshot_dir / top)
    return full_workspace_digest(snapshot_dir)


def restore_workspace(case_dir: Path, snapshot_dir: Path, expected_digest: str | None = None) -> bool:
    """Atomically roll back `case_dir` (`0/`, `constant/`, `system/` and stray time dirs) to W_0."""
    # Remove any generated time directories (positive floats) and managed dirs
    for child in list(case_dir.iterdir()):
        if child.name in MANAGED_TOP_DIRS:
            shutil.rmtree(child)
        elif child.is_dir() and _is_nonzero_time_dir(child.name):
            shutil.rmtree(child)
    for top in MANAGED_TOP_DIRS:
        src = snapshot_dir / top
        if src.is_dir():
            shutil.copytree(src, case_dir / top)
    restored = full_workspace_digest(case_dir)
    target = expected_digest if expected_digest is not None else full_workspace_digest(snapshot_dir)
    return restored == target


def archive_time_dirs(case_dir: Path, archive_root: Path, label: str) -> list[str]:
    """Isolate residual non-zero time directories before a fresh solver attempt."""
    moved: list[str] = []
    dest = archive_root / label
    for child in sorted(case_dir.iterdir()):
        if child.is_dir() and _is_nonzero_time_dir(child.name):
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(child), str(dest / child.name))
            moved.append(child.name)
    return moved


def list_time_dirs(case_dir: Path) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    if not case_dir.is_dir():
        return out
    for child in case_dir.iterdir():
        if child.is_dir():
            try:
                t = float(child.name)
                if t >= 0.0:
                    out.append((t, child.name))
            except ValueError:
                pass
    out.sort(key=lambda pair: pair[0])
    return out


def _is_nonzero_time_dir(name: str) -> bool:
    try:
        return float(name) > 0.0
    except ValueError:
        return False
