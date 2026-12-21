"""Stdlib-only Linux process-group supervisor executed inside WSL Python 3.10.

Enforces optional wall-clock timeout AND a pure numerical adaptive-timestep
underflow guard (`deltaT < 1e-15` s, where IEEE-754 float64 simulation time
stalls identically and solver logs grow without bound).
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_DT_RE = re.compile(rb"(?:^|\n)deltaT\s*=\s*([0-9.eE+-]+)")
_DT_UNDERFLOW_LIMIT = 1.0e-15
_POLL_INTERVAL_S = 5.0


def _detect_dt_underflow(log_path: Path) -> float | None:
    """Return collapsed `deltaT` if trailing solver output fell below `_DT_UNDERFLOW_LIMIT`."""
    try:
        sz = log_path.stat().st_size
        if sz < 64:
            return None
        with log_path.open("rb") as fh:
            fh.seek(max(0, sz - 8192))
            chunk = fh.read()
    except OSError:
        return None
    matches = _DT_RE.findall(chunk)
    if len(matches) < 3:
        return None
    try:
        vals = [float(x) for x in matches[-3:]]
    except ValueError:
        return None
    if all(0.0 <= v < _DT_UNDERFLOW_LIMIT for v in vals):
        return vals[-1]
    return None


def main() -> int:
    pid_file, timeout_str, cwd, executable, *arguments = sys.argv[1:]
    pid_path = Path(pid_file)
    label = pid_path.stem.lstrip(".")
    log_path = pid_path.parent / f"{label}.log"

    with tempfile.TemporaryDirectory(prefix="psc-agent-") as runtime_dir:
        alias = Path(runtime_dir) / "case"
        alias.symlink_to(cwd, target_is_directory=True)
        mapped_args = [str(alias) if a == cwd else a for a in arguments]
        proc = subprocess.Popen(
            [executable, *mapped_args],
            cwd=runtime_dir,
            start_new_session=True,
        )
        pid_path.write_text(str(proc.pid), encoding="ascii")

        def _kill_group(*_args):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        signal.signal(signal.SIGTERM, _kill_group)
        signal.signal(signal.SIGHUP, _kill_group)
        timeout_val = None if timeout_str.strip().lower() in ("none", "inf", "unlimited", "0", "") else float(timeout_str)
        deadline = None if timeout_val is None else (time.monotonic() + timeout_val)
        try:
            while True:
                wait_slice = _POLL_INTERVAL_S
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        _kill_group()
                        proc.wait()
                        code = 124
                        break
                    wait_slice = min(wait_slice, rem)
                try:
                    code = proc.wait(timeout=wait_slice)
                    break
                except subprocess.TimeoutExpired:
                    collapsed_dt = _detect_dt_underflow(log_path)
                    if collapsed_dt is not None:
                        _kill_group()
                        proc.wait()
                        msg = (
                            f"\n--> FOAM FATAL ERROR: Adaptive deltaT collapsed to {collapsed_dt:.3e} s "
                            f"(< {_DT_UNDERFLOW_LIMIT:.0e} s, IEEE-754 float64 time stall due to numerical divergence); "
                            "terminated with SIGFPE.\n"
                        )
                        try:
                            os.write(1, msg.encode("utf-8"))
                        except OSError:
                            pass
                        code = -signal.SIGFPE
                        break
        finally:
            pid_path.unlink(missing_ok=True)
    # Preserve POSIX signal convention: negative code -> 128 + abs(code)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
