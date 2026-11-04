import datetime
from typing import Any, Dict
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, JSON
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base
from backend.src.config import get_settings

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
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))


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
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))


class BenchmarkExposureRecord(Base):
    __tablename__ = "benchmark_exposures"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String(128), index=True, nullable=False)
    benchmark_suite = Column(String(128), nullable=False)
    split = Column(String(32), nullable=False)
    exposure_count = Column(Integer, default=1)
    last_accessed = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))


def get_db_url() -> str:
    settings = get_settings()
    settings.ensure_dirs()
    return settings.resolved_database_url()


engine = create_async_engine(get_db_url(), echo=False, future=True)
async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
