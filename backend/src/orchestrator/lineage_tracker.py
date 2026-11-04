import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from sqlalchemy import select
from backend.src.orchestrator.db_models import (
    LineageStepRecord,
    SessionRecord,
    async_session_factory,
    init_db,
)


class LineageStepNode(BaseModel):
    step_id: str
    phase: str
    action: str
    metrics: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str


class ExperimentLineageResponse(BaseModel):
    session_id: str
    hypothesis: str
    steps: List[LineageStepNode]


class LineageTracker:
    """Asynchronous SQLite-backed DAG experiment lineage and provenance tracker."""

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
        async with async_session_factory() as db:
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

    async def get_session(self, session_id: str) -> Optional[SessionRecord]:
        await self.ensure_db()
        async with async_session_factory() as db:
            result = await db.execute(select(SessionRecord).where(SessionRecord.session_id == session_id))
            return result.scalar_one_or_none()

    async def append_step(
        self,
        session_id: str,
        step_id: str,
        phase: str,
        action: str,
        metrics: Dict[str, Any],
        tool_arguments: Dict[str, Any],
        output_summary: Dict[str, Any],
        tokens_used: int = 0,
        tool_calls_delta: int = 1,
        tool_calls_used: Optional[int] = None,
        tokens_consumed: Optional[int] = None,
    ) -> LineageStepRecord:
        await self.ensure_db()
        async with async_session_factory() as db:
            step = LineageStepRecord(
                step_id=step_id,
                session_id=session_id,
                phase=phase,
                action=action,
                metrics=metrics,
                tool_arguments=tool_arguments,
                output_summary=output_summary,
                tokens_used=tokens_used,
                timestamp=datetime.datetime.now(datetime.timezone.utc),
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

                sess.updated_at = datetime.datetime.now(datetime.timezone.utc)
                db.add(sess)

            await db.commit()
            await db.refresh(step)
            return step

    async def get_experiment_lineage(self, session_id: str) -> Optional[ExperimentLineageResponse]:
        await self.ensure_db()
        async with async_session_factory() as db:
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

            step_nodes = [
                LineageStepNode(
                    step_id=s.step_id,
                    phase=s.phase,
                    action=s.action,
                    metrics=s.metrics or {},
                    timestamp=s.timestamp.isoformat() if s.timestamp else datetime.datetime.now(datetime.timezone.utc).isoformat(),
                )
                for s in steps
            ]

            return ExperimentLineageResponse(
                session_id=sess.session_id,
                hypothesis=sess.hypothesis,
                steps=step_nodes,
            )


_default_tracker: Optional[LineageTracker] = None


def get_lineage_tracker() -> LineageTracker:
    global _default_tracker
    if _default_tracker is None:
        _default_tracker = LineageTracker()
    return _default_tracker
