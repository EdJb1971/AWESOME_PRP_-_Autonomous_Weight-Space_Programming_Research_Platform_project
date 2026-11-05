import datetime
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Conflict, Invalid, NotFound
from weightforge.core.singletons import singleton
from weightforge.orchestrator.budget_manager import (
    SESSION_STATES,
    ExecutionBudgetReservation,
    sanitize_tool_arguments_for_lineage,
)
from weightforge.orchestrator.db_models import (
    ApprovalRecord,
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
    status: str = "active"
    evidence_policy: str = "output_access"
    search_mode: str = "iterative_search"
    publication_permission: str = "local_export_only"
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
        max_wall_clock_seconds: float = 600.0,
        max_gpu_seconds: float = 600.0,
        max_evaluation_calls: int = 16,
        max_candidate_attempts: int = 16,
        evidence_policy: str = "output_access",
        search_mode: str = "iterative_search",
        require_approval_for: list[str] | None = None,
        publication_permission: str = "local_export_only",
        spec_json: dict[str, Any] | None = None,
        spec_digest: str | None = None,
    ) -> SessionRecord:
        await self.ensure_db()
        now = datetime.datetime.now(datetime.UTC)
        spec_payload = dict(spec_json or {})
        spec_payload.setdefault(
            "policy",
            {
                "evidence_policy": evidence_policy,
                "search_mode": search_mode,
                "require_approval_for": list(require_approval_for or []),
                "publication_permission": publication_permission,
                "max_evaluation_calls": max_evaluation_calls,
                "max_candidate_attempts": max_candidate_attempts,
            },
        )
        async with new_session() as db:
            session = SessionRecord(
                session_id=session_id,
                hypothesis=hypothesis,
                model_id=model_id,
                status="active",
                evidence_policy=evidence_policy,
                search_mode=search_mode,
                require_approval_for=list(require_approval_for or []),
                publication_permission=publication_permission,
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
                max_wall_clock_seconds=max_wall_clock_seconds,
                wall_clock_seconds_used=0.0,
                max_gpu_seconds=max_gpu_seconds,
                gpu_seconds_used=0.0,
                max_evaluation_calls=max_evaluation_calls,
                evaluation_calls_used=0,
                max_candidate_attempts=max_candidate_attempts,
                candidate_attempts_used=0,
                head_run_id=None,
                spec_json=spec_payload,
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
                spec_json=spec_payload,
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

    async def bind_session_model(self, session_id: str, model_id: str) -> None:
        await self.ensure_db()
        db_path = self._sqlite_path()
        now = datetime.datetime.now(datetime.UTC).isoformat()
        with self._lock:
            conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "UPDATE agent_sessions SET model_id = ?, updated_at = ? WHERE session_id = ? AND model_id IN ('global', 'matrix', '')",
                        (model_id, now, session_id),
                    )
                    conn.execute(
                        "UPDATE experiments SET model_id = ?, updated_at = ? WHERE experiment_id = ? AND model_id IN ('global', 'matrix', '')",
                        (model_id, now, session_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    async def update_session_status(self, session_id: str, new_status: str) -> SessionRecord:
        if new_status not in SESSION_STATES:
            raise Invalid(f"Invalid session status '{new_status}'. Choose from: {sorted(SESSION_STATES)}")
        await self.ensure_db()
        db_path = self._sqlite_path()
        now = datetime.datetime.now(datetime.UTC).isoformat()
        with self._lock:
            conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT status FROM agent_sessions WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                    if not row:
                        conn.execute("ROLLBACK")
                        raise NotFound(f"Session '{session_id}' not found")
                    current_status = row[0] or "active"
                    if current_status in {"completed", "aborted"} and new_status != current_status:
                        conn.execute("ROLLBACK")
                        raise Conflict(
                            f"Session '{session_id}' is in terminal state '{current_status}' and cannot transition to '{new_status}'."
                        )
                    conn.execute(
                        "UPDATE agent_sessions SET status = ?, updated_at = ? WHERE session_id = ?",
                        (new_status, now, session_id),
                    )
                    conn.execute(
                        "UPDATE experiments SET status = ?, updated_at = ? WHERE experiment_id = ?",
                        (new_status, now, session_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()
        reloaded = await self.get_session(session_id)
        assert reloaded is not None
        return reloaded

    async def reserve_budget_atomic(
        self,
        *,
        session_id: str,
        reserved_calls: int,
        reserved_tokens: int,
        reservation: ExecutionBudgetReservation,
    ) -> None:
        await self.ensure_db()
        db_path = self._sqlite_path()
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        with self._lock:
            conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        """
                        SELECT status, max_tool_calls, tool_calls_used, max_token_budget, tokens_consumed,
                               max_forward_passes, forward_passes_used, max_sequences, sequences_processed,
                               max_input_tokens, input_tokens_processed, max_evaluation_calls, evaluation_calls_used,
                               max_candidate_attempts, candidate_attempts_used,
                               max_wall_clock_seconds, wall_clock_seconds_used, max_gpu_seconds, gpu_seconds_used
                        FROM agent_sessions WHERE session_id = ?
                        """,
                        (session_id,),
                    ).fetchone()
                    if not row:
                        conn.execute("ROLLBACK")
                        raise NotFound(f"Session '{session_id}' not found")
                    (
                        status,
                        max_calls,
                        used_calls,
                        max_toks,
                        used_toks,
                        max_fwds,
                        used_fwds,
                        max_seqs,
                        used_seqs,
                        max_in_toks,
                        used_in_toks,
                        max_evals,
                        used_evals,
                        max_cands,
                        used_cands,
                        max_wall,
                        used_wall,
                        max_gpu,
                        used_gpu,
                    ) = row
                    status = status or "active"
                    if status != "active":
                        conn.execute("ROLLBACK")
                        raise Conflict(f"Session '{session_id}' is '{status}' and cannot execute tool calls.")

                    used_calls = used_calls or 0
                    max_calls = max_calls or 20
                    if reserved_calls > 0 and (used_calls + reserved_calls) > max_calls:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(f"Session {session_id} has exhausted its tool call budget ({max_calls}).")

                    used_toks = used_toks or 0
                    max_toks = max_toks or 16000
                    if reserved_tokens > 0 and (used_toks + reserved_tokens) > max_toks:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} token budget exceeded. "
                            f"Consumed {used_toks} + reserved {reserved_tokens} > limit {max_toks}."
                        )

                    used_fwds = used_fwds or 0
                    max_fwds = max_fwds if max_fwds is not None else 512
                    if reservation.forward_passes > 0 and (used_fwds + reservation.forward_passes) > max_fwds:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} preflight forward-pass budget exceeded: "
                            f"used {used_fwds} + worst-case {reservation.forward_passes} > limit {max_fwds}."
                        )

                    used_seqs = used_seqs or 0
                    max_seqs = max_seqs if max_seqs is not None else 1024
                    if reservation.sequences > 0 and (used_seqs + reservation.sequences) > max_seqs:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} preflight sequence budget exceeded: "
                            f"used {used_seqs} + worst-case {reservation.sequences} > limit {max_seqs}."
                        )

                    used_in_toks = used_in_toks or 0
                    max_in_toks = max_in_toks if max_in_toks is not None else 32768
                    if reservation.input_tokens > 0 and (used_in_toks + reservation.input_tokens) > max_in_toks:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} preflight input-token budget exceeded: "
                            f"used {used_in_toks} + worst-case {reservation.input_tokens} > limit {max_in_toks}."
                        )

                    used_evals = used_evals or 0
                    max_evals = max_evals if max_evals is not None else 16
                    if reservation.evaluation_calls > 0 and (used_evals + reservation.evaluation_calls) > max_evals:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} evaluation feedback budget exceeded: "
                            f"used {used_evals} + {reservation.evaluation_calls} > limit {max_evals}."
                        )

                    used_cands = used_cands or 0
                    max_cands = max_cands if max_cands is not None else 16
                    if reservation.candidate_attempts > 0 and (used_cands + reservation.candidate_attempts) > max_cands:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} candidate search budget exceeded: "
                            f"used {used_cands} + {reservation.candidate_attempts} > limit {max_cands}."
                        )

                    used_wall = float(used_wall or 0.0)
                    max_wall = float(max_wall if max_wall is not None else 600.0)
                    if used_wall >= max_wall:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} wall-clock budget exhausted ({used_wall:.2f}s >= {max_wall:.2f}s)."
                        )

                    used_gpu = float(used_gpu or 0.0)
                    max_gpu = float(max_gpu if max_gpu is not None else 600.0)
                    if used_gpu >= max_gpu:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(
                            f"Session {session_id} GPU-seconds budget exhausted ({used_gpu:.2f}s >= {max_gpu:.2f}s)."
                        )

                    conn.execute(
                        """
                        UPDATE agent_sessions SET
                            tool_calls_used = COALESCE(tool_calls_used, 0) + ?,
                            tokens_consumed = COALESCE(tokens_consumed, 0) + ?,
                            forward_passes_used = COALESCE(forward_passes_used, 0) + ?,
                            sequences_processed = COALESCE(sequences_processed, 0) + ?,
                            input_tokens_processed = COALESCE(input_tokens_processed, 0) + ?,
                            evaluation_calls_used = COALESCE(evaluation_calls_used, 0) + ?,
                            candidate_attempts_used = COALESCE(candidate_attempts_used, 0) + ?,
                            updated_at = ?
                        WHERE session_id = ?
                        """,
                        (
                            reserved_calls,
                            reserved_tokens,
                            reservation.forward_passes,
                            reservation.sequences,
                            reservation.input_tokens,
                            reservation.evaluation_calls,
                            reservation.candidate_attempts,
                            now_iso,
                            session_id,
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    async def create_approval(
        self,
        *,
        session_id: str,
        model_id: str,
        operation: str,
        scope: str,
        state_id_before: str | None,
        content_digest_before: str | None,
        action_digest: str,
        tool_arguments: dict[str, Any],
    ) -> ApprovalRecord:
        await self.ensure_db()
        now = datetime.datetime.now(datetime.UTC)
        approval_id = f"appr-{now.strftime('%H%M%S')}-{action_digest[:12]}"
        sanitized_args = sanitize_tool_arguments_for_lineage(tool_arguments)
        async with new_session() as db:
            existing = await db.execute(select(ApprovalRecord).where(ApprovalRecord.approval_id == approval_id))
            rec = existing.scalar_one_or_none()
            if rec and rec.status == "pending":
                return rec
            if rec:
                import uuid

                approval_id = f"appr-{uuid.uuid4().hex[:12]}"
            record = ApprovalRecord(
                approval_id=approval_id,
                session_id=session_id,
                model_id=model_id,
                operation=operation,
                scope=scope,
                state_id_before=state_id_before,
                content_digest_before=content_digest_before,
                action_digest=action_digest,
                tool_arguments=sanitized_args,
                status="pending",
                created_at=now,
            )
            db.add(record)
            await db.commit()
            await db.refresh(record)
            return record

    async def list_approvals(self, session_id: str) -> list[ApprovalRecord]:
        await self.ensure_db()
        async with new_session() as db:
            res = await db.execute(
                select(ApprovalRecord)
                .where(ApprovalRecord.session_id == session_id)
                .order_by(ApprovalRecord.created_at.desc())
            )
            return list(res.scalars().all())

    async def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        await self.ensure_db()
        async with new_session() as db:
            res = await db.execute(select(ApprovalRecord).where(ApprovalRecord.approval_id == approval_id))
            return res.scalar_one_or_none()

    async def decide_approval(
        self,
        *,
        session_id: str,
        approval_id: str,
        decision: str,
        reason: str | None = None,
    ) -> ApprovalRecord:
        if decision not in {"approved", "denied"}:
            raise Invalid("Approval decision must be 'approved' or 'denied'")
        await self.ensure_db()
        now = datetime.datetime.now(datetime.UTC)
        async with new_session() as db:
            res = await db.execute(
                select(ApprovalRecord).where(
                    ApprovalRecord.approval_id == approval_id,
                    ApprovalRecord.session_id == session_id,
                )
            )
            rec = res.scalar_one_or_none()
            if not rec:
                raise NotFound(f"Approval '{approval_id}' not found in session '{session_id}'")
            if rec.status not in {"pending"}:
                raise Conflict(f"Approval '{approval_id}' is already '{rec.status}'")
            rec.status = decision
            rec.reason = reason
            rec.decided_at = now
            await db.commit()
            await db.refresh(rec)
            return rec

    async def verify_and_consume_approval(
        self,
        *,
        approval_id: str,
        session_id: str,
        model_id: str,
        operation: str,
        scope: str,
        state_id_before: str | None,
        content_digest_before: str | None,
        action_digest: str,
    ) -> ApprovalRecord:
        await self.ensure_db()
        db_path = self._sqlite_path()
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        with self._lock:
            conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
            try:
                conn.execute("PRAGMA busy_timeout = 30000")
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        """
                        SELECT session_id, model_id, operation, scope, state_id_before,
                               content_digest_before, action_digest, status
                        FROM agent_approvals WHERE approval_id = ?
                        """,
                        (approval_id,),
                    ).fetchone()
                    if not row:
                        conn.execute("ROLLBACK")
                        raise NotFound(f"Approval '{approval_id}' not found")
                    (
                        rec_sess,
                        rec_model,
                        rec_op,
                        rec_scope,
                        rec_state,
                        rec_digest,
                        rec_action_digest,
                        rec_status,
                    ) = row
                    if rec_sess != session_id:
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(f"Approval '{approval_id}' belongs to a different session")
                    if rec_status == "denied":
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(f"Approval '{approval_id}' was denied by the human supervisor")
                    if rec_status == "consumed":
                        conn.execute("ROLLBACK")
                        raise Conflict(f"Approval '{approval_id}' has already been consumed and cannot be reused")
                    if rec_status != "approved":
                        conn.execute("ROLLBACK")
                        raise BudgetExceeded(f"Approval '{approval_id}' is '{rec_status}', not 'approved'")
                    if (
                        rec_model != model_id
                        or rec_op != operation
                        or rec_scope != scope
                        or (rec_state or "") != (state_id_before or "")
                        or (rec_digest or "") != (content_digest_before or "")
                        or rec_action_digest != action_digest
                    ):
                        conn.execute("ROLLBACK")
                        raise Conflict(
                            f"Stale or mismatched approval '{approval_id}': candidate state, operation, scope, or arguments changed since approval."
                        )
                    conn.execute(
                        "UPDATE agent_approvals SET status = 'consumed', consumed_at = ? WHERE approval_id = ?",
                        (now_iso, approval_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()
        rec_obj = await self.get_approval(approval_id)
        assert rec_obj is not None
        return rec_obj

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
        evaluation_calls_delta: int = 0,
        candidate_attempts_delta: int = 0,
        wall_clock_seconds_delta: float = 0.0,
        gpu_seconds_delta: float = 0.0,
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
        sanitized_args = sanitize_tool_arguments_for_lineage(tool_arguments)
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
                            json.dumps(sanitized_args),
                            json.dumps(output_summary),
                            state_id_before,
                            state_id_after,
                            content_digest_before,
                            content_digest_after,
                            max(0, tokens_used),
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
                            json.dumps(sanitized_args),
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
                                tool_calls_used = MAX(0, COALESCE(tool_calls_used, 0) + ?),
                                tokens_consumed = MAX(0, COALESCE(tokens_consumed, 0) + ?),
                                forward_passes_used = MAX(0, COALESCE(forward_passes_used, 0) + ?),
                                sequences_processed = MAX(0, COALESCE(sequences_processed, 0) + ?),
                                input_tokens_processed = MAX(0, COALESCE(input_tokens_processed, 0) + ?),
                                evaluation_calls_used = MAX(0, COALESCE(evaluation_calls_used, 0) + ?),
                                candidate_attempts_used = MAX(0, COALESCE(candidate_attempts_used, 0) + ?),
                                wall_clock_seconds_used = MAX(0.0, COALESCE(wall_clock_seconds_used, 0.0) + ?),
                                gpu_seconds_used = MAX(0.0, COALESCE(gpu_seconds_used, 0.0) + ?),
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
                                evaluation_calls_delta,
                                candidate_attempts_delta,
                                wall_clock_seconds_delta,
                                gpu_seconds_delta,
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
                status=sess.status or "active",
                evidence_policy=sess.evidence_policy or "output_access",
                search_mode=sess.search_mode or "iterative_search",
                publication_permission=sess.publication_permission or "local_export_only",
                head_run_id=sess.head_run_id,
                steps=step_nodes,
                branches=branches,
            )


@singleton
def get_lineage_tracker() -> LineageTracker:
    return LineageTracker()
