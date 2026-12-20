"""judge provenance on results; verdicts the API bought at run time

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-12-20 12:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f6a7b8c9d0e1"
down_revision: str | Sequence[str] | None = "e5f6a7b8c9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("results") as batch:
        batch.add_column(sa.Column("judge_model", sa.String(128), nullable=True))
        batch.add_column(sa.Column("judge_at", sa.String(32), nullable=True))
        batch.add_column(sa.Column("judge_live", sa.Boolean(), nullable=True))
        batch.add_column(sa.Column("judge_latency_s", sa.Float(), nullable=True))
    op.create_table(
        "judge_verdicts",
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("label", sa.String(16), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("tokens_in", sa.Integer(), nullable=False),
        sa.Column("tokens_out", sa.Integer(), nullable=False),
        sa.Column("reasoning_tokens", sa.Integer(), nullable=False),
        sa.Column("batch", sa.Integer(), nullable=False),
        sa.Column("date", sa.String(10), nullable=False),
        sa.Column("at", sa.String(32), nullable=True),
        sa.Column("latency_s", sa.Float(), nullable=True),
        sa.Column("prompt_version", sa.String(32), nullable=False),
        sa.Column("live", sa.Boolean(), nullable=False),
        sa.Column("tenant", sa.String(64), nullable=True),
        sa.Column("transaction_id", sa.String(128), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("judge_verdicts")
    with op.batch_alter_table("results") as batch:
        batch.drop_column("judge_latency_s")
        batch.drop_column("judge_live")
        batch.drop_column("judge_at")
        batch.drop_column("judge_model")
