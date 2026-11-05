import datetime

from sqlalchemy import JSON, Column, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import NullPool

from weightforge.config import get_settings
from weightforge.core.singletons import singleton

Base = declarative_base()


class SessionRecord(Base):
    __tablename__ = "agent_sessions"

    session_id = Column(String(64), primary_key=True, index=True)
    hypothesis = Column(Text, nullable=False)
    model_id = Column(String(128), nullable=False)
    status = Column(String(32), default="active")
    max_tool_calls = Column(Integer, default=20)
    tool_calls_used = Column(Integer, default=0)
    max_token_budget = Column(Integer, default=16000)
    tokens_consumed = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    updated_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class LineageStepRecord(Base):
    __tablename__ = "experiment_lineage_steps"

    step_id = Column(String(64), primary_key=True, index=True)
    session_id = Column(String(64), index=True, nullable=False)
    phase = Column(String(64), nullable=False)
    action = Column(String(128), nullable=False)
    metrics = Column(JSON, default=dict)
    tool_arguments = Column(JSON, default=dict)
    output_summary = Column(JSON, default=dict)
    tokens_used = Column(Integer, default=0)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class BenchmarkExposureRecord(Base):
    __tablename__ = "benchmark_exposures"
    __table_args__ = (UniqueConstraint("model_id", "benchmark_suite", "split", name="uq_benchmark_exposure_scope"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String(128), index=True, nullable=False)
    benchmark_suite = Column(String(128), nullable=False)
    split = Column(String(32), nullable=False)
    exposure_count = Column(Integer, default=1)
    last_accessed = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class FrozenProtocolRecord(Base):
    __tablename__ = "frozen_protocols"

    freeze_id = Column(String(32), primary_key=True, index=True)
    protocol_digest = Column(String(64), index=True, nullable=False)
    request_digest = Column(String(64), unique=True, index=True, nullable=False)
    payload_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


def get_db_url() -> str:
    settings = get_settings()
    settings.ensure_dirs()
    return settings.resolved_database_url()


@singleton
def get_engine() -> AsyncEngine:
    url = get_db_url()
    # SQLite connections are cheap; not pooling them avoids sharing aiosqlite
    # connections across event loops (TestClient and pytest-asyncio each run their own).
    pool = {"poolclass": NullPool} if url.startswith("sqlite") else {}
    return create_async_engine(url, echo=False, **pool)


@singleton
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(), class_=AsyncSession, expire_on_commit=False)


def new_session() -> AsyncSession:
    return get_session_factory()()


async def init_db() -> None:
    async with get_engine().begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
