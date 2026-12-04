# Migrations

Schema is currently created via `Base.metadata.create_all` in
`PostgresStore.connect()` — adequate while the schema is young.

When the schema stabilises (after Phase 4 freezes the public API contract),
switch to Alembic:

```bash
alembic init db/migrations
# set sqlalchemy.url from DATABASE_URL in env.py, target_metadata = db.models.Base.metadata
alembic revision --autogenerate -m "initial schema"
alembic upgrade head
```

Rule: never edit an applied migration; always add a new revision.
