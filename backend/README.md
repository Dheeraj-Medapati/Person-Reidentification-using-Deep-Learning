# Backend — FastAPI Server

> REST API layer, business logic, and database access.

## Architecture

```
Routes (api/v1/) → Schemas (schemas/) → Services (services/) → Repositories (repositories/) → Models (models/)
```

| Layer | Purpose |
|-------|---------|
| `api/v1/` | HTTP endpoint definitions. Thin — parse request, call service, return response. |
| `schemas/` | Pydantic request/response models. API contract source of truth. |
| `services/` | Business logic. Orchestrates repos, ML pipeline, and external integrations. |
| `repositories/` | Data access layer. All DB queries live here. |
| `models/` | SQLAlchemy ORM table definitions. |
| `middleware/` | Cross-cutting: auth, CORS, rate limiting, logging. |
| `utils/` | Backend-specific helper functions. |
| `db/` | Database setup, session factory, Alembic migrations. |

## Setup

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
