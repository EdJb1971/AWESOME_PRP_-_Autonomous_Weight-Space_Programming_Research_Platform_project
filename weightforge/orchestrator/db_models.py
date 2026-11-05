import datetime

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import NullPool
from starlette.concurrency import run_in_threadpool

from weightforge.config import get_settings
from weightforge.core.singletons import singleton

Base = declarative_base()


class SessionRecord(Base):
    __tablename__ = "agent_sessions"

    session_id = Column(String(64), primary_key=True, index=True)
    hypothesis = Column(Text, nullable=False)
    model_id = Column(String(128), nullable=False)
    status = Column(String(32), default="active")
    evidence_policy = Column(String(32), default="output_access")
    search_mode = Column(String(32), default="iterative_search")
    require_approval_for = Column(JSON, default=list)
    publication_permission = Column(String(32), default="local_export_only")
    max_tool_calls = Column(Integer, default=20)
    tool_calls_used = Column(Integer, default=0)
    max_token_budget = Column(Integer, default=16000)
    tokens_consumed = Column(Integer, default=0)
    max_forward_passes = Column(Integer, default=512)
    forward_passes_used = Column(Integer, default=0)
    max_sequences = Column(Integer, default=1024)
    sequences_processed = Column(Integer, default=0)
    max_input_tokens = Column(Integer, default=32768)
    input_tokens_processed = Column(Integer, default=0)
    max_wall_clock_seconds = Column(Float, default=600.0)
    wall_clock_seconds_used = Column(Float, default=0.0)
    max_gpu_seconds = Column(Float, default=600.0)
    gpu_seconds_used = Column(Float, default=0.0)
    max_evaluation_calls = Column(Integer, default=16)
    evaluation_calls_used = Column(Integer, default=0)
    max_candidate_attempts = Column(Integer, default=16)
    candidate_attempts_used = Column(Integer, default=0)
    head_run_id = Column(String(64), nullable=True)
    spec_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    updated_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class ApprovalRecord(Base):
    __tablename__ = "agent_approvals"

    approval_id = Column(String(64), primary_key=True, index=True)
    session_id = Column(String(64), index=True, nullable=False)
    model_id = Column(String(128), index=True, nullable=False)
    operation = Column(String(64), nullable=False)
    scope = Column(String(32), default="local_mutation", nullable=False)
    state_id_before = Column(String(64), nullable=True)
    content_digest_before = Column(String(64), nullable=True)
    action_digest = Column(String(64), nullable=False)
    tool_arguments = Column(JSON, default=dict)
    status = Column(String(32), default="pending", nullable=False)
    reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    decided_at = Column(DateTime, nullable=True)
    consumed_at = Column(DateTime, nullable=True)


class LineageStepRecord(Base):
    __tablename__ = "experiment_lineage_steps"

    step_id = Column(String(64), primary_key=True, index=True)
    session_id = Column(String(64), index=True, nullable=False)
    parent_step_id = Column(String(64), nullable=True)
    phase = Column(String(64), nullable=False)
    action = Column(String(128), nullable=False)
    metrics = Column(JSON, default=dict)
    tool_arguments = Column(JSON, default=dict)
    output_summary = Column(JSON, default=dict)
    state_id_before = Column(String(64), nullable=True)
    state_id_after = Column(String(64), nullable=True)
    content_digest_before = Column(String(64), nullable=True)
    content_digest_after = Column(String(64), nullable=True)
    tokens_used = Column(Integer, default=0)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    experiment_id = Column(String(64), primary_key=True, index=True)
    hypothesis = Column(Text, nullable=False)
    model_id = Column(String(128), nullable=False)
    status = Column(String(32), default="active", nullable=False)
    head_run_id = Column(String(64), nullable=True)
    spec_digest = Column(String(64), nullable=True, index=True)
    spec_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    updated_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class RunRecord(Base):
    __tablename__ = "runs"

    run_id = Column(String(64), primary_key=True, index=True)
    experiment_id = Column(String(64), index=True, nullable=False)
    parent_run_id = Column(String(64), index=True, nullable=True)
    kind = Column(String(64), nullable=False)
    action = Column(String(128), nullable=False)
    inputs = Column(JSON, default=dict)
    outputs = Column(JSON, default=dict)
    metrics = Column(JSON, default=dict)
    state_id_before = Column(String(64), nullable=True)
    state_id_after = Column(String(64), nullable=True)
    content_digest_before = Column(String(64), nullable=True)
    content_digest_after = Column(String(64), nullable=True)
    started_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    finished_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))
    status = Column(String(32), default="completed", nullable=False)


class PatchTableRecord(Base):
    __tablename__ = "patches"

    patch_id = Column(String(64), primary_key=True, index=True)
    experiment_id = Column(String(64), index=True, nullable=True)
    run_id = Column(String(64), index=True, nullable=True)
    model_id = Column(String(128), index=True, nullable=False)
    base_fingerprint = Column(String(64), nullable=True)
    target_layer = Column(String(256), nullable=False)
    operation = Column(String(64), nullable=False)
    category = Column(String(64), nullable=False)
    delta_l2 = Column(Float, default=0.0)
    state_id_after = Column(String(64), nullable=True)
    content_digest_after = Column(String(64), nullable=True)
    manifest_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class EvaluationTableRecord(Base):
    __tablename__ = "evaluations"

    evaluation_id = Column(String(64), primary_key=True, index=True)
    experiment_id = Column(String(64), index=True, nullable=True)
    run_id = Column(String(64), index=True, nullable=True)
    kind = Column(String(32), nullable=False)
    model_id = Column(String(128), index=True, nullable=False)
    state_id = Column(String(64), nullable=True)
    content_digest = Column(String(64), nullable=True)
    protocol_digest = Column(String(64), nullable=True)
    status = Column(String(32), nullable=False)
    decision = Column(String(32), nullable=False)
    summary_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


class DatasetTableRecord(Base):
    __tablename__ = "datasets"

    dataset_id = Column(String(64), primary_key=True, index=True)
    content_hash = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(128), nullable=False)
    records = Column(Integer, nullable=False)
    canonical_bytes = Column(Integer, nullable=False)
    splits_json = Column(JSON, default=dict)
    tasks_json = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.UTC))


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


def get_sync_db_url() -> str:
    url = get_db_url()
    if url.startswith("sqlite+aiosqlite:///"):
        return "sqlite:///" + url.removeprefix("sqlite+aiosqlite:///")
    return url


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


def run_migrations_sync() -> None:
    import sqlite3

    from sqlalchemy import create_engine, inspect, pool, text

    import weightforge.catalog.catalog_models  # noqa: F401

    url = get_sync_db_url()
    engine = create_engine(url, poolclass=pool.NullPool)
    try:
        Base.metadata.create_all(bind=engine, checkfirst=True)
        with engine.begin() as conn:
            inspector = inspect(conn)
            if "agent_sessions" in inspector.get_table_names():
                cols = {c["name"] for c in inspector.get_columns("agent_sessions")}
                if "head_run_id" not in cols:
                    conn.execute(text("ALTER TABLE agent_sessions ADD COLUMN head_run_id VARCHAR(64)"))
                if "spec_json" not in cols:
                    conn.execute(text("ALTER TABLE agent_sessions ADD COLUMN spec_json JSON"))
                for col_name, default_val in (
                    ("max_forward_passes", 512),
                    ("forward_passes_used", 0),
                    ("max_sequences", 1024),
                    ("sequences_processed", 0),
                    ("max_input_tokens", 32768),
                    ("input_tokens_processed", 0),
                    ("max_evaluation_calls", 16),
                    ("evaluation_calls_used", 0),
                    ("max_candidate_attempts", 16),
                    ("candidate_attempts_used", 0),
                ):
                    if col_name not in cols:
                        conn.execute(
                            text(f"ALTER TABLE agent_sessions ADD COLUMN {col_name} INTEGER DEFAULT {default_val}")
                        )
                for col_name, default_val in (
                    ("max_wall_clock_seconds", 600.0),
                    ("wall_clock_seconds_used", 0.0),
                    ("max_gpu_seconds", 600.0),
                    ("gpu_seconds_used", 0.0),
                ):
                    if col_name not in cols:
                        conn.execute(
                            text(f"ALTER TABLE agent_sessions ADD COLUMN {col_name} FLOAT DEFAULT {default_val}")
                        )
                for col_name, default_str in (
                    ("evidence_policy", "'output_access'"),
                    ("search_mode", "'iterative_search'"),
                    ("publication_permission", "'local_export_only'"),
                ):
                    if col_name not in cols:
                        conn.execute(
                            text(f"ALTER TABLE agent_sessions ADD COLUMN {col_name} VARCHAR(32) DEFAULT {default_str}")
                        )
                if "require_approval_for" not in cols:
                    conn.execute(text("ALTER TABLE agent_sessions ADD COLUMN require_approval_for JSON DEFAULT '[]'"))
            if "experiment_lineage_steps" in inspector.get_table_names():
                cols = {c["name"] for c in inspector.get_columns("experiment_lineage_steps")}
                for col_name in (
                    "parent_step_id",
                    "state_id_before",
                    "state_id_after",
                    "content_digest_before",
                    "content_digest_after",
                ):
                    if col_name not in cols:
                        conn.execute(text(f"ALTER TABLE experiment_lineage_steps ADD COLUMN {col_name} VARCHAR(64)"))
            conn.execute(
                text("CREATE TABLE IF NOT EXISTS alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)")
            )
            conn.execute(text("INSERT OR IGNORE INTO alembic_version (version_num) VALUES ('0001_experiment_dag')"))
    except sqlite3.OperationalError:
        pass
    finally:
        engine.dispose()


async def init_db() -> None:
    await run_in_threadpool(run_migrations_sync)
