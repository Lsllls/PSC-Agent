"""Thread-safe append-only JSONL log store and lightweight per-run artifact archiver."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel

TABLE_FILES = {
    "run_summary": "run_summary.jsonl",
    "planning_provenance": "planning_provenance.jsonl",
    "rag_retrieval": "rag_retrieval_audit.jsonl",
    "l1_events": "l1_events_transactions.jsonl",
    "l2_audits": "l2_audits_trajectories.jsonl",
    "field_fidelity": "field_fidelity.jsonl",
    "llm_calls": "llm_calls.jsonl",
    "system_telemetry": "system_telemetry.jsonl",
}


class ExperimentLogStore:
    """Writes validated records into normalized JSONL tables inside a batch output directory."""

    def __init__(self, batch_dir: Path) -> None:
        self.batch_dir = batch_dir.resolve()
        self.logs_dir = self.batch_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._locks = {k: threading.Lock() for k in TABLE_FILES}

    def table_path(self, table: str) -> Path:
        return self.logs_dir / TABLE_FILES[table]

    def append(self, table: str, record: BaseModel | dict[str, Any]) -> None:
        if table not in TABLE_FILES:
            raise KeyError(f"Unknown log table: {table!r}")
        payload = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        path = self.table_path(table)
        with self._locks[table]:
            with path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)

    def read_table(self, table: str) -> list[dict[str, Any]]:
        path = self.table_path(table)
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
        return rows

    def completed_run_ids(self) -> set[str]:
        """Return already-completed `run_id`s for safe resume support."""
        done: set[str] = set()
        for row in self.read_table("run_summary"):
            rid = row.get("run_id")
            if rid and row.get("final_verdict") != "ERROR":
                done.add(str(rid))
        return done
