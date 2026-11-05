import datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from weightforge.core.singletons import singleton
from weightforge.orchestrator.db_models import (
    LineageStepRecord,
    SessionRecord,
    init_db,
    new_session,
)


class LineageStepNode(BaseModel):
    step_id: str
    phase: str
    action: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    state_id: str | None = None
    content_digest: str | None = None
    timestamp: str


class ExperimentLineageResponse(BaseModel):
    session_id: str
    hypothesis: str
    steps: list[LineageStepNode]


class LineageTracker:
    """SQLite-backed chronological session log; branching DAG support ships in Phase 4."""

    def __init__(self):
        self._initialized = False

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    async def create_session(
        self,
        session_id: str,
        hypothesis: str,
        model_id: str,
        max_tool_calls: int = 20,
        max_token_budget: int = 16000,
    ) -> SessionRecord:
        await self.ensure_db()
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
            )
            db.add(session)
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
    ) -> LineageStepRecord:
        await self.ensure_db()
        async with new_session() as db:
            step = LineageStepRecord(
                step_id=step_id,
                session_id=session_id,
                phase=phase,
                action=action,
                metrics=metrics,
                tool_arguments=tool_arguments,
                output_summary=output_summary,
                tokens_used=tokens_used,
                timestamp=datetime.datetime.now(datetime.UTC),
            )
            db.add(step)

            sess_res = await db.execute(select(SessionRecord).where(SessionRecord.session_id == session_id))
            sess = sess_res.scalar_one_or_none()
            if sess:
                if tool_calls_used is not None:
                    sess.tool_calls_used = tool_calls_used
                else:
                    sess.tool_calls_used = (sess.tool_calls_used or 0) + tool_calls_delta

                if tokens_consumed is not None:
                    sess.tokens_consumed = tokens_consumed
                else:
                    sess.tokens_consumed = (sess.tokens_consumed or 0) + tokens_used

                sess.updated_at = datetime.datetime.now(datetime.UTC)
                db.add(sess)

            await db.commit()
            await db.refresh(step)
            return step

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

            step_nodes = []
            for s in steps:
                summary = s.output_summary if isinstance(s.output_summary, dict) else {}
                step_nodes.append(
                    LineageStepNode(
                        step_id=s.step_id,
                        phase=s.phase,
                        action=s.action,
                        metrics=s.metrics or {},
                        tool_arguments=s.tool_arguments if isinstance(s.tool_arguments, dict) else {},
                        output_summary=summary,
                        state_id=summary.get("state_id")
                        or summary.get("source_state_id")
                        or summary.get("post_state_id"),
                        content_digest=summary.get("content_digest")
                        or summary.get("source_content_digest")
                        or summary.get("post_content_digest"),
                        timestamp=s.timestamp.isoformat()
                        if s.timestamp
                        else datetime.datetime.now(datetime.UTC).isoformat(),
                    )
                )

            return ExperimentLineageResponse(
                session_id=sess.session_id,
                hypothesis=sess.hypothesis,
                steps=step_nodes,
            )


@singleton
def get_lineage_tracker() -> LineageTracker:
    return LineageTracker()
