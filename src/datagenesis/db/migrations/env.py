from alembic import context

from datagenesis.db.models import Base
from datagenesis.db.session import engine

with engine().connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()
