"""Initial WeightForge schema and Slice 4.2 typed experiment DAG tables."""

import sqlalchemy as sa
from alembic import op

revision = "0001_experiment_dag"
down_revision = None
branch_labels = None
depends_on = None


def _ensure_column(inspector, table_name: str, column: sa.Column) -> None:
    existing = {col["name"] for col in inspector.get_columns(table_name)}
    if column.name not in existing:
        op.add_column(table_name, column)


def upgrade() -> None:
    bind = op.get_bind()
    from weightforge.orchestrator.db_models import Base

    Base.metadata.create_all(bind=bind, checkfirst=True)
    inspector = sa.inspect(bind)
    if "agent_sessions" in inspector.get_table_names():
        _ensure_column(inspector, "agent_sessions", sa.Column("head_run_id", sa.String(length=64), nullable=True))
        _ensure_column(inspector, "agent_sessions", sa.Column("spec_json", sa.JSON(), nullable=True))
        _ensure_column(inspector, "agent_sessions", sa.Column("max_forward_passes", sa.Integer(), server_default="512"))
        _ensure_column(inspector, "agent_sessions", sa.Column("forward_passes_used", sa.Integer(), server_default="0"))
        _ensure_column(inspector, "agent_sessions", sa.Column("max_sequences", sa.Integer(), server_default="1024"))
        _ensure_column(inspector, "agent_sessions", sa.Column("sequences_processed", sa.Integer(), server_default="0"))
        _ensure_column(inspector, "agent_sessions", sa.Column("max_input_tokens", sa.Integer(), server_default="32768"))
        _ensure_column(
            inspector, "agent_sessions", sa.Column("input_tokens_processed", sa.Integer(), server_default="0")
        )
        _ensure_column(
            inspector,
            "agent_sessions",
            sa.Column("evidence_policy", sa.String(length=32), server_default="output_access"),
        )
        _ensure_column(
            inspector,
            "agent_sessions",
            sa.Column("search_mode", sa.String(length=32), server_default="iterative_search"),
        )
        _ensure_column(inspector, "agent_sessions", sa.Column("require_approval_for", sa.JSON(), nullable=True))
        _ensure_column(
            inspector,
            "agent_sessions",
            sa.Column("publication_permission", sa.String(length=32), server_default="local_export_only"),
        )
        _ensure_column(
            inspector, "agent_sessions", sa.Column("max_wall_clock_seconds", sa.Float(), server_default="600.0")
        )
        _ensure_column(
            inspector, "agent_sessions", sa.Column("wall_clock_seconds_used", sa.Float(), server_default="0.0")
        )
        _ensure_column(inspector, "agent_sessions", sa.Column("max_gpu_seconds", sa.Float(), server_default="600.0"))
        _ensure_column(inspector, "agent_sessions", sa.Column("gpu_seconds_used", sa.Float(), server_default="0.0"))
        _ensure_column(
            inspector, "agent_sessions", sa.Column("max_evaluation_calls", sa.Integer(), server_default="16")
        )
        _ensure_column(
            inspector, "agent_sessions", sa.Column("evaluation_calls_used", sa.Integer(), server_default="0")
        )
        _ensure_column(
            inspector, "agent_sessions", sa.Column("max_candidate_attempts", sa.Integer(), server_default="16")
        )
        _ensure_column(
            inspector, "agent_sessions", sa.Column("candidate_attempts_used", sa.Integer(), server_default="0")
        )
    if "experiment_lineage_steps" in inspector.get_table_names():
        _ensure_column(
            inspector, "experiment_lineage_steps", sa.Column("parent_step_id", sa.String(length=64), nullable=True)
        )
        _ensure_column(
            inspector, "experiment_lineage_steps", sa.Column("state_id_before", sa.String(length=64), nullable=True)
        )
        _ensure_column(
            inspector, "experiment_lineage_steps", sa.Column("state_id_after", sa.String(length=64), nullable=True)
        )
        _ensure_column(
            inspector,
            "experiment_lineage_steps",
            sa.Column("content_digest_before", sa.String(length=64), nullable=True),
        )
        _ensure_column(
            inspector,
            "experiment_lineage_steps",
            sa.Column("content_digest_after", sa.String(length=64), nullable=True),
        )


def downgrade() -> None:
    pass
