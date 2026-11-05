import datetime
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from weightforge.config import get_settings
from weightforge.core.singletons import singleton
from weightforge.orchestrator.db_models import (
    EvaluationTableRecord,
    ExperimentRecord,
    LineageStepRecord,
    PatchTableRecord,
    RunRecord,
    SessionRecord,
    init_db,
    new_session,
    run_migrations_sync,
)


class LineageStepNode(BaseModel):
    step_id: str
    parent_step_id: str | None = None
    phase: str
    action: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    state_id: str | None = None
    content_digest: str | None = None
    state_id_before: str | None = None
    state_id_after: str | None = None
    content_digest_before: str | None = None
    content_digest_after: str | None = None
    status: str = "completed"
    timestamp: str


class ExperimentBranch(BaseModel):
    tip_run_id: str
    path_run_ids: list[str]
    state_id: str | None = None
    content_digest: str | None = None


class ExperimentLineageResponse(BaseModel):
    session_id: str
    hypothesis: str
    head_run_id: str | None = None
    steps: list[LineageStepNode]
    branches: list[ExperimentBranch] = Field(default_factory=list)


class LineageTracker:
    """Alembic-backed experiment DAG and session log with atomic SQLite updates and branching."""

    def __init__(self):
        self._initialized = False
        self._lock = threading.RLock()

    def _sqlite_path(self) -> Path:
        settings = get_settings()
        settings.ensure_dirs()
        url = settings.resolved_database_url()
        for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
            if url.startswith(prefix):
                return Path(url.removeprefix(prefix))
        return settings.data_dir / "weightforge.db"

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    def ensure_db_sync(self) -> None:
        if not self._initialized:
            with self._lock:
                if not self._initialized:
                    run_migrations_sync()
                    self._initialized = True

    async def create_session(
        self,
        session_id: str,
        hypothesis: str,
        model_id: str,
        max_tool_calls: int = 20,
        max_token_budget: int = 16000,
        max_forward_passes: int = 512,
        max_sequences: int = 1024,
        max_input_tokens: int = 32768,
        spec_json: dict[str, Any] | None = None,
        spec_digest: str | None = None,
    ) -> SessionRecord:
        await self.ensure_db()
        now = datetime.datetime.now(datetime.UTC)
        async with new_session() as db:
            session = SessionRecord(
                session_id=session_id,
                hypothesis=hypothesis,
                model_id=model_id,
                status="active",
                max_tool_calls=max_tool_calls,
                tool_calls_used=0,
                max_token_budget=max_token_budget,
                tokens_consumed=0,
                max_forward_passes=max_forward_passes,
                forward_passes_used=0,
                max_sequences=max_sequences,
                sequences_processed=0,
                max_input_tokens=max_input_tokens,
                input_tokens_processed=0,
                head_run_id=None,
                spec_json=spec_json or {},
                created_at=now,
                updated_at=now,
            )
            experiment = ExperimentRecord(
                experiment_id=session_id,
                hypothesis=hypothesis,
                model_id=model_id,
                status="active",
                head_run_id=None,
                spec_digest=spec_digest,
                spec_json=spec_json or {},
                created_at=now,
                updated_at=now,
            )
            db.add(session)
            await db.merge(experiment)
            await db.commit()
            await db.refresh(session)
            return session

    async def get_session(self, session_id: str) -> SessionRecord | None:
        await self.ensure_db()
        async with new_session() as db:
            result = await db.execute(select(SessionRecord).where(SessionRecord.session_id == session_id))
            return result.scalar_one_or_none()

    async def append_step(
        self,
        session_id: str,
        step_id: str,
        phase: str,
        action: str,
        metrics: dict[str, Any],
        tool_arguments: dict[str, Any],
        output_summary: dict[str, Any],
        tokens_used: int = 0,
        tool_calls_delta: int = 1,
        tool_calls_used: int | None = None,
        tokens_consumed: int | None = None,
        forward_passes_delta: int = 0,
        sequences_delta: int = 0,
        input_tokens_delta: int = 0,
        parent_run_id: str | None = None,
        next_head_run_id: str | None = "__auto__",
        state_id_before: str | None = None,
        state_id_after: str | None = None,
        content_digest_before: str | None = None,
        content_digest_after: str | None = None,
        status: str = "completed",
    ) -> LineageStepRecord:
        await self.ensure_db()
        db_path = self._sqlite_path()
        now = datetime.datetime.now(datetime.UTC)
        now_iso = now.isoformat()
        with self._lock:
            conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    sess_row = conn.execute(
                        "SELECT head_run_id FROM agent_sessions WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                    current_head = sess_row[0] if sess_row else None
                    resolved_parent = parent_run_id if parent_run_id is not None else current_head
                    resolved_head = step_id if next_head_run_id == "__auto__" else next_head_run_id

                    conn.execute(
                        """
                        INSERT INTO experiment_lineage_steps (
                            step_id, session_id, parent_step_id, phase, action, metrics,
                            tool_arguments, output_summary, state_id_before, state_id_after,
                            content_digest_before, content_digest_after, tokens_used, timestamp
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            step_id,
                            session_id,
                            resolved_parent,
                            phase,
                            action,
                            json.dumps(metrics),
                            json.dumps(tool_arguments),
                            json.dumps(output_summary),
                            state_id_before,
                            state_id_after,
                            content_digest_before,
                            content_digest_after,
                            tokens_used,
                            now_iso,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO runs (
                            run_id, experiment_id, parent_run_id, kind, action, inputs,
                            outputs, metrics, state_id_before, state_id_after,
                            content_digest_before, content_digest_after, started_at, finished_at, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            step_id,
                            session_id,
                            resolved_parent,
                            phase,
                            action,
                            json.dumps(tool_arguments),
                            json.dumps(output_summary),
                            json.dumps(metrics),
                            state_id_before,
                            state_id_after,
                            content_digest_before,
                            content_digest_after,
                            now_iso,
                            now_iso,
                            status,
                        ),
                    )
                    if sess_row is not None:
                        conn.execute(
                            """
                            UPDATE agent_sessions SET
                                tool_calls_used = COALESCE(tool_calls_used, 0) + ?,
                                tokens_consumed = COALESCE(tokens_consumed, 0) + ?,
                                forward_passes_used = COALESCE(forward_passes_used, 0) + ?,
                                sequences_processed = COALESCE(sequences_processed, 0) + ?,
                                input_tokens_processed = COALESCE(input_tokens_processed, 0) + ?,
                                head_run_id = ?,
                                updated_at = ?
                            WHERE session_id = ?
                            """,
                            (
                                tool_calls_delta,
                                tokens_used,
                                forward_passes_delta,
                                sequences_delta,
                                input_tokens_delta,
                                resolved_head,
                                now_iso,
                                session_id,
                            ),
                        )
                    conn.execute(
                        """
                        UPDATE experiments SET
                            head_run_id = ?,
                            updated_at = ?
                        WHERE experiment_id = ?
                        """,
                        (resolved_head, now_iso, session_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

        return LineageStepRecord(
            step_id=step_id,
            session_id=session_id,
            parent_step_id=resolved_parent,
            phase=phase,
            action=action,
            metrics=metrics,
            tool_arguments=tool_arguments,
            output_summary=output_summary,
            state_id_before=state_id_before,
            state_id_after=state_id_after,
            content_digest_before=content_digest_before,
            content_digest_after=content_digest_after,
            tokens_used=tokens_used,
            timestamp=now,
        )

    async def record_patch(
        self,
        *,
        patch_id: str,
        experiment_id: str,
        run_id: str,
        model_id: str,
        base_fingerprint: str | None,
        target_layer: str,
        operation: str,
        category: str,
        delta_l2: float,
        state_id_after: str | None,
        content_digest_after: str | None,
        manifest_json: dict[str, Any],
    ) -> None:
        await self.ensure_db()
        async with new_session() as db:
            await db.merge(
                PatchTableRecord(
                    patch_id=patch_id,
                    experiment_id=experiment_id,
                    run_id=run_id,
                    model_id=model_id,
                    base_fingerprint=base_fingerprint,
                    target_layer=target_layer,
                    operation=operation,
                    category=category,
                    delta_l2=delta_l2,
                    state_id_after=state_id_after,
                    content_digest_after=content_digest_after,
                    manifest_json=manifest_json,
                )
            )
            await db.commit()

    async def record_evaluation(
        self,
        *,
        evaluation_id: str,
        experiment_id: str,
        run_id: str,
        kind: str,
        model_id: str,
        state_id: str | None,
        content_digest: str | None,
        protocol_digest: str | None,
        status: str,
        decision: str,
        summary_json: dict[str, Any],
    ) -> None:
        await self.ensure_db()
        async with new_session() as db:
            await db.merge(
                EvaluationTableRecord(
                    evaluation_id=evaluation_id,
                    experiment_id=experiment_id,
                    run_id=run_id,
                    kind=kind,
                    model_id=model_id,
                    state_id=state_id,
                    content_digest=content_digest,
                    protocol_digest=protocol_digest,
                    status=status,
                    decision=decision,
                    summary_json=summary_json,
                )
            )
            await db.commit()

    async def get_experiment_lineage(self, session_id: str) -> ExperimentLineageResponse | None:
        await self.ensure_db()
        async with new_session() as db:
            sess_res = await db.execute(select(SessionRecord).where(SessionRecord.session_id == session_id))
            sess = sess_res.scalar_one_or_none()
            if not sess:
                return None

            steps_res = await db.execute(
                select(LineageStepRecord)
                .where(LineageStepRecord.session_id == session_id)
                .order_by(LineageStepRecord.timestamp.asc())
            )
            steps = steps_res.scalars().all()

            runs_res = await db.execute(
                select(RunRecord).where(RunRecord.experiment_id == session_id).order_by(RunRecord.started_at.asc())
            )
            runs = {r.run_id: r for r in runs_res.scalars().all()}

            step_nodes = []
            for s in steps:
                summary = s.output_summary if isinstance(s.output_summary, dict) else {}
                run = runs.get(s.step_id)
                state_after = (
                    s.state_id_after
                    or (run.state_id_after if run else None)
                    or summary.get("state_id")
                    or summary.get("source_state_id")
                    or summary.get("post_state_id")
                )
                digest_after = (
                    s.content_digest_after
                    or (run.content_digest_digest if run and hasattr(run, "content_digest_digest") else None)
                    or (run.content_digest_after if run else None)
                    or summary.get("content_digest")
                    or summary.get("source_content_digest")
                    or summary.get("post_content_digest")
                )
                ts_val = s.timestamp
                ts_str = (
                    ts_val.isoformat()
                    if isinstance(ts_val, datetime.datetime)
                    else str(ts_val)
                    if ts_val
                    else datetime.datetime.now(datetime.UTC).isoformat()
                )
                step_nodes.append(
                    LineageStepNode(
                        step_id=s.step_id,
                        parent_step_id=s.parent_step_id,
                        phase=s.phase,
                        action=s.action,
                        metrics=s.metrics or {},
                        tool_arguments=s.tool_arguments if isinstance(s.tool_arguments, dict) else {},
                        output_summary=summary,
                        state_id=state_after,
                        content_digest=digest_after,
                        state_id_before=s.state_id_before or (run.state_id_before if run else None),
                        state_id_after=state_after,
                        content_digest_before=s.content_digest_before or (run.content_digest_before if run else None),
                        content_digest_after=digest_after,
                        status=run.status if run else ("failed" if s.action.endswith(":error") else "completed"),
                        timestamp=ts_str,
                    )
                )

            nodes_by_id = {n.step_id: n for n in step_nodes}
            children_count: dict[str, int] = {n.step_id: 0 for n in step_nodes}
            for n in step_nodes:
                if n.parent_step_id and n.parent_step_id in children_count and n.phase != "rollback":
                    children_count[n.parent_step_id] += 1
            tips = [n for n in step_nodes if n.phase != "rollback" and children_count.get(n.step_id, 0) == 0]
            if not tips and step_nodes:
                tips = [step_nodes[-1]]
            branches: list[ExperimentBranch] = []
            for tip in tips:
                path: list[str] = []
                cur: LineageStepNode | None = tip
                seen: set[str] = set()
                while cur is not None and cur.step_id not in seen:
                    seen.add(cur.step_id)
                    path.append(cur.step_id)
                    cur = nodes_by_id.get(cur.parent_step_id) if cur.parent_step_id else None
                path.reverse()
                branches.append(
                    ExperimentBranch(
                        tip_run_id=tip.step_id,
                        path_run_ids=path,
                        state_id=tip.state_id_after,
                        content_digest=tip.content_digest_after,
                    )
                )

            return ExperimentLineageResponse(
                session_id=sess.session_id,
                hypothesis=sess.hypothesis,
                head_run_id=sess.head_run_id,
                steps=step_nodes,
                branches=branches,
            )


@singleton
def get_lineage_tracker() -> LineageTracker:
    return LineageTracker()
