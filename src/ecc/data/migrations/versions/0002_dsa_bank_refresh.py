"""dsa bank hash and bank-owned test cases

Lets a corrected problem bank reach databases that were seeded earlier:

* ``dsa_problem.bank_hash`` records which version of a shipped problem a row
  was seeded from.  Existing rows start empty, so every shipped problem is
  refreshed once on the next start-up.
* ``dsa_test_case.from_bank`` marks the cases the bank wrote, so a refresh can
  replace exactly those and leave cases the user added alone.

Revision ID: 0002_dsa_bank_refresh
Revises: 0001_baseline
Create Date: 2026-12-06 17:50:16.750165
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0002_dsa_bank_refresh'
down_revision: str | None = '0001_baseline'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _has_column(table: str, column: str) -> bool:
    return column in {c['name'] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    # A database from before migrations existed is stamped at the baseline and
    # then upgraded (ecc.data.migrations._alembic_path), but its missing tables
    # are first created from the *current* models, so these columns may
    # already be there.
    if not _has_column('dsa_problem', 'bank_hash'):
        with op.batch_alter_table('dsa_problem', schema=None) as batch_op:
            batch_op.add_column(sa.Column('bank_hash', sa.String(length=64), server_default='', nullable=False))

    if not _has_column('dsa_test_case', 'from_bank'):
        with op.batch_alter_table('dsa_test_case', schema=None) as batch_op:
            batch_op.add_column(sa.Column('from_bank', sa.Boolean(), server_default=sa.text('0'), nullable=False))

    # Before this revision nothing recorded who wrote a case.  The seeder always
    # wrote one of two exact shapes - a visible sample of weight 1, or a hidden
    # case of weight 2 - while DSAService.add_test_case defaults to
    # is_sample=False, hidden=False, which matches neither.
    op.execute(
        "UPDATE dsa_test_case SET from_bank = 1 WHERE "
        "(is_sample = 1 AND hidden = 0 AND weight = 1.0) OR "
        "(is_sample = 0 AND hidden = 1 AND weight = 2.0)"
    )


def downgrade() -> None:
    with op.batch_alter_table('dsa_test_case', schema=None) as batch_op:
        batch_op.drop_column('from_bank')

    with op.batch_alter_table('dsa_problem', schema=None) as batch_op:
        batch_op.drop_column('bank_hash')
