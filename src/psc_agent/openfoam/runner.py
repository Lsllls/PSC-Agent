"""Sandboxed OpenFOAM Foundation 10 subprocess runner (WSL2 or native Linux)."""

from __future__ import annotations

import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Callable

from psc_agent.config import OpenFOAMConfig

_FATAL_RE = re.compile(
    r"FOAM FATAL(?: IO)? ERROR"
    r"|Floating point exception(?! trapping)"
    r"|Segmentation fault"
    r"|(?<!FOAM_)\bSIGFPE\b(?!\s*:)"
    r"|(?<!FOAM_)\bSIGSEGV\b(?!\s*:)"
    r"|\b(?:nan|-nan|inf|-inf)\b",
    re.I,
)


@dataclass(frozen=True)
class ExecResult:
    command: tuple[str, ...]
    executable: str
    returncode: int
    duration_s: float
    timed_out: bool
    numerical_or_fatal: bool
    error_code: str
    log_path: str
    tail: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.numerical_or_fatal


@dataclass(frozen=True)
class CheckMeshReport:
    ok_to_run: bool
    verdict: str  # "PASS" | "WARN" | "BLOCK"
    n_cells: int | None
    max_non_ortho: float | None
    avg_non_ortho: float | None
    max_skewness: float | None
    zero_or_neg_vol: bool
    failed_checks: int
    issues: tuple[str, ...]
    log_path: str
    duration_s: float


def windows_to_wsl_path(value: str | Path) -> str:
    p = PureWindowsPath(str(Path(value).resolve()))
    if not p.is_absolute() or not p.drive or p.drive.startswith("\\"):
        raise ValueError(f"WSL runner requires an absolute local drive path, got {value!r}")
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])


def classify_solver_error(returncode: int, timed_out: bool, log_text: str) -> str:
    if timed_out or returncode == 124:
        return "TIMEOUT"
    if returncode in (-8, 136) or re.search(
        r"floating point exception(?! trapping)|(?<!FOAM_)\bSIGFPE\b(?!\s*:)", log_text, re.I
    ):
        return "SIGFPE"
    if returncode in (-11, 139) or re.search(
        r"segmentation fault|(?<!FOAM_)\bSIGSEGV\b(?!\s*:)", log_text, re.I
    ):
        return "SIGSEGV"
    if re.search(r"FOAM FATAL IO ERROR", log_text, re.I):
        return "FOAM_FATAL_IO"
    if re.search(r"FOAM FATAL ERROR", log_text, re.I):
        if re.search(r"cannot find patch|patch.*not found|size.*not equal", log_text, re.I):
            return "PATCH_MISMATCH"
        if re.search(r"incompatible dimensions", log_text, re.I):
            return "DIMENSION_MISMATCH_RUNTIME"
        return "FOAM_FATAL"
    if re.search(r"\b(?:nan|-nan|inf|-inf)\b", log_text, re.I):
        return "NAN_OR_INF"
    if returncode != 0:
        return f"EXIT_{returncode}"
    return "NONE"


class OpenFOAMRunner:
    """Runs OpenFOAM 10 utilities and solvers inside an isolated process group."""

    def __init__(
        self,
        config: OpenFOAMConfig,
        on_start: Callable[[str], None] | None = None,
        on_end: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self._on_start = on_start
        self._on_end = on_end

    def _build_argv(
        self,
        executable: str,
        args: tuple[str, ...],
        case_dir: Path,
        timeout_s: float | None,
        pid_file: Path,
    ) -> tuple[str, ...]:
        if self.config.runtime == "native":
            return (*self.config.command_prefix, executable, *args)
        supervisor = windows_to_wsl_path(Path(__file__).with_name("wsl_supervisor.py"))
        linux_case = windows_to_wsl_path(case_dir)
        linux_pid = windows_to_wsl_path(pid_file)
        linux_args = tuple(
            windows_to_wsl_path(a) if (len(a) >= 3 and a[1] == ":" and a[2] in ("\\", "/")) else a
            for a in args
        )
        return (
            "wsl.exe",
            "-d",
            self.config.wsl_distribution,
            "--exec",
            "bash",
            "-c",
            'source "$1" >/dev/null 2>&1 || exit 127; shift; exec python3 "$@"',
            "psc-agent",
            self.config.bashrc,
            supervisor,
            linux_pid,
            "none" if timeout_s is None else f"{max(1.0, float(timeout_s)):.3f}",
            linux_case,
            executable,
            *linux_args,
        )

    def run(
        self,
        executable: str,
        case_dir: Path,
        *,
        extra_args: tuple[str, ...] = (),
        timeout_s: float | None = None,
        log_dir: Path | None = None,
        tag: str = "",
        category: str = "other",
        pass_case_flag: bool = True,
    ) -> ExecResult:
        if not self.config.allow_real_execution:
            raise RuntimeError("OpenFOAM real execution is disabled in config (openfoam.allow_real_execution=false)")
        case_dir = case_dir.resolve()
        logs = (log_dir or (case_dir / "logs")).resolve()
        logs.mkdir(parents=True, exist_ok=True)
        stamp = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        label = f"{executable}_{tag}_{stamp}" if tag else f"{executable}_{stamp}"
        log_path = logs / f"{label}.log"
        pid_file = logs / f".{label}.pid"

        args = ("-case", str(case_dir), *extra_args) if pass_case_flag else extra_args
        argv = self._build_argv(executable, args, case_dir, timeout_s, pid_file)

        if self._on_start:
            self._on_start(category)
        t0 = time.perf_counter()
        timed_out = False
        rc = -1
        try:
            with log_path.open("wb") as fh:
                proc = subprocess.run(
                    argv,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    timeout=None if timeout_s is None else (timeout_s + 15.0),
                    check=False,
                )
                rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
        finally:
            duration = time.perf_counter() - t0
            pid_file.unlink(missing_ok=True)
            if self._on_end:
                self._on_end(category)

        if rc == 124:
            timed_out = True

        log_size = log_path.stat().st_size if log_path.is_file() else 0
        if log_size > 8_388_608:
            # Cap memory when a diverging adaptive-step run emitted a multi-hundred-MB log.
            with log_path.open("rb") as fh:
                head_b = fh.read(65_536)
                fh.seek(max(0, log_size - 2_097_152))
                tail_b = fh.read()
            raw_bytes = head_b + b"\n... [truncated large solver log] ...\n" + tail_b
        else:
            raw_bytes = log_path.read_bytes()
        # Strip benign UTF-16LE `wsl: ... localhost ...` proxy warning lines printed by wsl.exe on Windows
        text = raw_bytes.replace(b"\x00", b"").decode("utf-8", errors="replace")
        cleaned_lines = [
            ln for ln in text.splitlines()
            if not (ln.lstrip().startswith("wsl:") and ("localhost" in ln or "WSL" in ln or "NAT" in ln))
        ]
        # Ignore benign OpenFOAM startup banner lines when scanning for fatal numerical tokens
        scan_lines = [
            ln for ln in cleaned_lines
            if not ln.lstrip().startswith((
                "Exec   :", "Case   :", "Host   :", "Date   :", "Time   :",
                "sigFpe :", "sigSegv:", "fileModificationChecking :",
            ))
        ]
        scan_body = "\n".join(scan_lines)
        has_fatal = bool(_FATAL_RE.search(scan_body))
        err_code = classify_solver_error(rc, timed_out, scan_body)
        # Prefer slicing from the last `FOAM FATAL` marker when present so LLM/logs see the exact error first
        fatal_idx = next(
            (i for i in range(len(cleaned_lines) - 1, -1, -1) if "FOAM FATAL" in cleaned_lines[i]),
            None,
        )
        if fatal_idx is not None:
            tail_lines = cleaned_lines[max(0, fatal_idx - 2) : fatal_idx + 40]
        else:
            tail_lines = cleaned_lines[-60:]
        return ExecResult(
            command=(executable, *extra_args),
            executable=executable,
            returncode=rc,
            duration_s=duration,
            timed_out=timed_out,
            numerical_or_fatal=has_fatal,
            error_code=err_code,
            log_path=str(log_path),
            tail="\n".join(tail_lines),
        )

    def run_check_mesh(
        self,
        case_dir: Path,
        *,
        timeout_s: float | None = None,
        log_dir: Path | None = None,
        max_cells: int = 2_000_000,
        non_ortho_warn: float = 70.0,
        non_ortho_block: float = 85.0,
        skew_warn: float = 4.0,
        skew_block: float = 20.0,
    ) -> CheckMeshReport:
        res = self.run(
            "checkMesh",
            case_dir,
            timeout_s=timeout_s,
            log_dir=log_dir,
            category="mesh",
        )
        text = Path(res.log_path).read_text(encoding="utf-8", errors="replace")
        return parse_checkmesh_log(
            text,
            returncode=res.returncode,
            timed_out=res.timed_out,
            log_path=res.log_path,
            duration_s=res.duration_s,
            max_cells=max_cells,
            non_ortho_warn=non_ortho_warn,
            non_ortho_block=non_ortho_block,
            skew_warn=skew_warn,
            skew_block=skew_block,
        )

    def check_environment(self) -> dict[str, str | bool]:
        """Verify OpenFOAM 10 installation and list key binary versions."""
        if self.config.runtime == "wsl":
            cmd = (
                "wsl.exe",
                "-d",
                self.config.wsl_distribution,
                "--exec",
                "bash",
                "-c",
                f'source "{self.config.bashrc}" >/dev/null 2>&1 && '
                'echo "WM_PROJECT_VERSION=$WM_PROJECT_VERSION" && '
                'which blockMesh checkMesh pisoFoam pimpleFoam buoyantFoam interFoam '
                'reactingFoam rhoCentralFoam rhoSimpleFoam shallowWaterFoam postProcess '
                f'{self.config.steady_audit_binary} 2>&1 || true',
            )
        else:
            cmd = (
                "bash",
                "-lc",
                f'source "{self.config.bashrc}" >/dev/null 2>&1 && echo "WM_PROJECT_VERSION=$WM_PROJECT_VERSION" && which blockMesh pisoFoam',
            )
        p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=30, check=False)
        out = (p.stdout or "").strip()
        ok = "WM_PROJECT_VERSION=10" in out and "pisoFoam" in out
        return {
            "ok": ok,
            "returncode": str(p.returncode),
            "steady_audit_installed": self.config.steady_audit_binary in out and "/steadyBudgetAudit" in out,
            "output": out,
        }


def parse_checkmesh_log(
    text: str,
    *,
    returncode: int = 0,
    timed_out: bool = False,
    log_path: str = "",
    duration_s: float = 0.0,
    max_cells: int = 2_000_000,
    non_ortho_warn: float = 70.0,
    non_ortho_block: float = 85.0,
    skew_warn: float = 4.0,
    skew_block: float = 20.0,
) -> CheckMeshReport:
    """Parse OpenFOAM 10 `checkMesh` output distinguishing PASS / WARN / BLOCK."""
    issues: list[str] = []
    block = False
    warn = False

    if timed_out or returncode != 0 or re.search(r"FOAM FATAL", text, re.I):
        block = True
        issues.append(f"checkMesh failed (rc={returncode}, timed_out={timed_out})")

    m_cells = re.search(r"^\s*cells:\s+(\d+)", text, re.M)
    n_cells = int(m_cells.group(1)) if m_cells else None
    if n_cells is None or n_cells <= 0:
        block = True
        issues.append("No valid mesh cells reported by checkMesh")
    elif n_cells > max_cells:
        block = True
        issues.append(f"Cell count {n_cells} exceeds budget limit {max_cells}")

    m_no = re.search(
        r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)\s+average:\s*([0-9.eE+-]+)",
        text,
    )
    max_no = float(m_no.group(1)) if m_no else None
    avg_no = float(m_no.group(2)) if m_no else None
    if max_no is not None:
        if max_no > non_ortho_block:
            block = True
            issues.append(f"Max non-orthogonality {max_no:.3f} > block limit {non_ortho_block}")
        elif max_no > non_ortho_warn:
            warn = True
            issues.append(f"Max non-orthogonality {max_no:.3f} > warn limit {non_ortho_warn}")

    m_sk = re.search(r"Max skewness\s*=\s*([0-9.eE+-]+)", text)
    max_sk = float(m_sk.group(1)) if m_sk else None
    if max_sk is not None:
        if max_sk > skew_block:
            block = True
            issues.append(f"Max skewness {max_sk:.4f} > block limit {skew_block}")
        elif max_sk > skew_warn:
            warn = True
            issues.append(f"Max skewness {max_sk:.4f} > warn limit {skew_warn}")

    zero_neg_vol = bool(re.search(r"\*\*\*Zero or negative (?:cell volume|face area)", text, re.I))
    if zero_neg_vol:
        block = True
        issues.append("Zero or negative cell volume or face area detected")

    if re.search(
        r"\*\*\*Severe non-orthogonality|\*\*\*.*(?:not closed|open cells|multiply connected)|Mesh is not closed|^\s*<<Writing \d+ .*non-closed",
        text,
        re.I | re.M,
    ):
        block = True
        issues.append("Severe topological / closure failure reported by checkMesh")

    m_fail = re.search(r"Failed\s+(\d+)\s+mesh checks", text)
    failed_checks = int(m_fail.group(1)) if m_fail else 0
    # Note: OpenFOAM counts high-skewness (>4) as a "failed mesh check" even when non-fatal
    # (e.g., Diamond_Obstacle_* with 6 faces of max skewness 4.13726). Block only on severe checks above.
    if failed_checks > 0 and not block and not warn:
        warn = True
        issues.append(f"checkMesh reported {failed_checks} non-fatal mesh check warning(s)")

    verdict = "BLOCK" if block else ("WARN" if warn else "PASS")
    return CheckMeshReport(
        ok_to_run=(verdict != "BLOCK"),
        verdict=verdict,
        n_cells=n_cells,
        max_non_ortho=max_no,
        avg_non_ortho=avg_no,
        max_skewness=max_sk,
        zero_or_neg_vol=zero_neg_vol,
        failed_checks=failed_checks,
        issues=tuple(issues),
        log_path=log_path,
        duration_s=duration_s,
    )
