"""SQLite + FTS5 frame-by-frame index and patrol run storage."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from app.models import AnalyzedFrame, PatrolSummary, SecurityAlert, Telemetry


OBJECT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "truck": ("truck", "ford", "f150", "pickup", "van"),
    "vehicle": ("vehicle", "truck", "van", "sedan", "car", "ford", "f150"),
    "person": ("person", "intruder", "driver", "loiter"),
    "thermal": ("thermal", "smoke", "fire", "hotspot"),
}


class FrameIndexStore:
    """Persistent frame-by-frame searchable index backed by SQLite FTS5."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS patrol_runs (
                    run_id TEXT PRIMARY KEY,
                    scenario_id TEXT NOT NULL,
                    scenario_title TEXT NOT NULL,
                    one_sentence_summary TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    triage_decision TEXT NOT NULL,
                    raw_description TEXT NOT NULL,
                    agent_caption TEXT NOT NULL,
                    objects_json TEXT NOT NULL,
                    objects_text TEXT NOT NULL,
                    entity_label TEXT,
                    visit_count INTEGER NOT NULL DEFAULT 0,
                    alert_severity TEXT NOT NULL,
                    log_entry TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    image_url TEXT,
                    used_llm INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    UNIQUE(run_id, frame_id)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    frame_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_triggered TEXT NOT NULL,
                    message TEXT NOT NULL,
                    recommendation TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    run_id UNINDEXED,
                    frame_id UNINDEXED,
                    timestamp,
                    zone,
                    objects_text,
                    entity_label,
                    agent_caption,
                    log_entry
                );
                """
            )

    def save_run(self, summary: PatrolSummary) -> None:
        """Persist a full patrol summary, its frames, FTS entries, and alerts."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO patrol_runs
                (run_id, scenario_id, scenario_title, one_sentence_summary, summary_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    summary.run_id,
                    summary.scenario_id,
                    summary.scenario_title,
                    summary.one_sentence_summary,
                    summary.model_dump_json(),
                ),
            )
            conn.execute("DELETE FROM frames WHERE run_id = ?", (summary.run_id,))
            conn.execute("DELETE FROM frames_fts WHERE run_id = ?", (summary.run_id,))
            conn.execute("DELETE FROM alerts WHERE run_id = ?", (summary.run_id,))

            for frame in summary.frames:
                self._insert_frame(conn, summary.run_id, frame)
            for alert in summary.alerts:
                self._insert_alert(conn, summary.run_id, alert)

    def append_frame(self, run_id: str, frame: AnalyzedFrame, summary: PatrolSummary) -> None:
        """Insert or update a dynamically injected frame inside an existing run."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE patrol_runs
                SET one_sentence_summary = ?, summary_json = ?
                WHERE run_id = ?
                """,
                (summary.one_sentence_summary, summary.model_dump_json(), run_id),
            )
            conn.execute(
                "DELETE FROM frames WHERE run_id = ? AND frame_id = ?",
                (run_id, frame.frame_id),
            )
            conn.execute(
                "DELETE FROM frames_fts WHERE run_id = ? AND frame_id = ?",
                (run_id, frame.frame_id),
            )
            self._insert_frame(conn, run_id, frame)
            for alert in frame.alerts:
                self._insert_alert(conn, run_id, alert)

    def _insert_frame(self, conn: sqlite3.Connection, run_id: str, frame: AnalyzedFrame) -> None:
        objects_text = " ".join(frame.detected_objects)
        conn.execute(
            """
            INSERT INTO frames (
                run_id, frame_id, timestamp, zone, triage_decision,
                raw_description, agent_caption, objects_json, objects_text,
                entity_label, visit_count, alert_severity, log_entry,
                telemetry_json, image_url, used_llm, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                frame.frame_id,
                frame.timestamp,
                frame.zone,
                frame.triage_decision,
                frame.raw_description,
                frame.agent_caption,
                json.dumps(frame.detected_objects),
                objects_text,
                frame.entity_label,
                frame.visit_count,
                frame.alert_severity,
                frame.log_entry,
                frame.telemetry.model_dump_json(),
                frame.image_url,
                1 if frame.used_llm else 0,
                frame.latency_ms,
            ),
        )
        conn.execute(
            """
            INSERT INTO frames_fts (
                run_id, frame_id, timestamp, zone, objects_text,
                entity_label, agent_caption, log_entry
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                frame.frame_id,
                frame.timestamp,
                frame.zone,
                objects_text,
                frame.entity_label or "",
                frame.agent_caption,
                frame.log_entry,
            ),
        )

    def _insert_alert(self, conn: sqlite3.Connection, run_id: str, alert: SecurityAlert) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO alerts (
                alert_id, run_id, frame_id, timestamp, zone,
                severity, rule_triggered, message, recommendation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.alert_id,
                run_id,
                alert.frame_id,
                alert.timestamp,
                alert.zone,
                alert.severity,
                alert.rule_triggered,
                alert.message,
                alert.recommendation,
            ),
        )

    def get_run(self, run_id: str) -> PatrolSummary | None:
        """Load a complete PatrolSummary by run_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT summary_json FROM patrol_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not row:
                return None
            return PatrolSummary.model_validate_json(row["summary_json"])

    def search_frames(
        self,
        run_id: str | None = None,
        q: str | None = None,
        object_filter: str | None = None,
        zone: str | None = None,
        time_from: str | None = None,
        time_to: str | None = None,
        severity: str | None = None,
    ) -> list[AnalyzedFrame]:
        """Query the frame-by-frame index by FTS text, object, zone, time range, or severity."""
        clauses: list[str] = []
        params: list[str | int] = []

        if run_id:
            clauses.append("f.run_id = ?")
            params.append(run_id)
        if zone:
            clauses.append("LOWER(f.zone) LIKE ?")
            params.append(f"%{zone.strip().lower()}%")
        if time_from:
            clauses.append("f.timestamp >= ?")
            params.append(time_from.strip())
        if time_to:
            clauses.append("f.timestamp <= ?")
            params.append(time_to.strip())
        if severity and severity != "ALL":
            clauses.append("f.alert_severity = ?")
            params.append(severity)

        if object_filter:
            obj_key = object_filter.strip().lower()
            terms = OBJECT_SYNONYMS.get(obj_key, (obj_key,))
            sub_clauses = []
            for term in terms:
                like = f"%{term}%"
                sub_clauses.append(
                    "(LOWER(f.objects_text) LIKE ? OR LOWER(f.agent_caption) LIKE ? OR LOWER(COALESCE(f.entity_label, '')) LIKE ?)"
                )
                params.extend([like, like, like])
            clauses.append("(" + " OR ".join(sub_clauses) + ")")

        if q and q.strip():
            # Support both natural multi-word queries and exact substrings gracefully
            tokens = [t.strip().lower() for t in q.strip().split() if len(t.strip()) >= 2]
            if tokens:
                token_clauses = []
                for tok in tokens:
                    expanded = OBJECT_SYNONYMS.get(tok, (tok,))
                    exp_clauses = []
                    for term in expanded:
                        like = f"%{term}%"
                        exp_clauses.append(
                            "(LOWER(f.objects_text) LIKE ? OR LOWER(f.agent_caption) LIKE ? "
                            "OR LOWER(f.zone) LIKE ? OR LOWER(COALESCE(f.entity_label, '')) LIKE ? "
                            "OR LOWER(f.log_entry) LIKE ?)"
                        )
                        params.extend([like, like, like, like, like])
                    token_clauses.append("(" + " OR ".join(exp_clauses) + ")")
                clauses.append("(" + " AND ".join(token_clauses) + ")")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT f.*, r.run_id
            FROM frames f
            JOIN patrol_runs r ON r.run_id = f.run_id
            {where_sql}
            ORDER BY f.timestamp ASC, f.frame_id ASC
        """

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            alert_rows = conn.execute(
                "SELECT * FROM alerts" + (" WHERE run_id = ?" if run_id else ""),
                (run_id,) if run_id else (),
            ).fetchall()

        alerts_by_key: dict[tuple[str, int], list[SecurityAlert]] = {}
        for ar in alert_rows:
            key = (ar["run_id"], ar["frame_id"])
            alerts_by_key.setdefault(key, []).append(
                SecurityAlert(
                    alert_id=ar["alert_id"],
                    frame_id=ar["frame_id"],
                    timestamp=ar["timestamp"],
                    zone=ar["zone"],
                    severity=ar["severity"],
                    rule_triggered=ar["rule_triggered"],
                    message=ar["message"],
                    recommendation=ar["recommendation"],
                )
            )

        results: list[AnalyzedFrame] = []
        for row in rows:
            results.append(
                AnalyzedFrame(
                    frame_id=row["frame_id"],
                    timestamp=row["timestamp"],
                    zone=row["zone"],
                    telemetry=Telemetry.model_validate_json(row["telemetry_json"]),
                    triage_decision=row["triage_decision"],
                    raw_description=row["raw_description"],
                    agent_caption=row["agent_caption"],
                    detected_objects=json.loads(row["objects_json"]),
                    entity_label=row["entity_label"],
                    visit_count=row["visit_count"],
                    alert_severity=row["alert_severity"],
                    alerts=alerts_by_key.get((row["run_id"], row["frame_id"]), []),
                    log_entry=row["log_entry"],
                    image_url=row["image_url"],
                    used_llm=bool(row["used_llm"]),
                    latency_ms=row["latency_ms"],
                )
            )
        return results
