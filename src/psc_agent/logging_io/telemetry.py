"""Background system telemetry sampler (CPU, RAM, swap, active PDE/mesh/LLM counts)."""

from __future__ import annotations

import threading
from datetime import datetime, timezone

import psutil

from psc_agent.logging_io.schemas import SystemTelemetryRecord
from psc_agent.logging_io.store import ExperimentLogStore


class ConcurrencyTracker:
    """Thread-safe active operation counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counts = {"pde": 0, "mesh": 0, "llm": 0}

    def inc(self, kind: str) -> None:
        if kind in self.counts:
            with self._lock:
                self.counts[kind] += 1

    def dec(self, kind: str) -> None:
        if kind in self.counts:
            with self._lock:
                self.counts[kind] = max(0, self.counts[kind] - 1)

    def snapshot(self) -> tuple[int, int, int]:
        with self._lock:
            return self.counts["pde"], self.counts["mesh"], self.counts["llm"]


class TelemetrySampler:
    """Logs Table H snapshots at a fixed interval while an experiment batch executes."""

    def __init__(
        self,
        store: ExperimentLogStore,
        *,
        batch_id: str,
        max_workers: int,
        tracker: ConcurrencyTracker,
        interval_s: float = 5.0,
    ) -> None:
        self.store = store
        self.batch_id = batch_id
        self.max_workers = max_workers
        self.tracker = tracker
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._loop, name="psc-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 2.0)

    def sample_once(self) -> SystemTelemetryRecord:
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        pde, mesh, llm = self.tracker.snapshot()
        rec = SystemTelemetryRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            batch_id=self.batch_id,
            configured_max_workers=self.max_workers,
            active_pde_procs=pde,
            active_mesh_procs=mesh,
            active_llm_reqs=llm,
            cpu_util_pct=round(float(psutil.cpu_percent(interval=None)), 2),
            ram_used_gib=round(vm.used / (1024**3), 3),
            ram_total_gib=round(vm.total / (1024**3), 3),
            swap_used_gib=round(sw.used / (1024**3), 3),
        )
        self.store.append("system_telemetry", rec)
        return rec

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            self._stop.wait(self.interval_s)
