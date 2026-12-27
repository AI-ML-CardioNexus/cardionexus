# cardionexus
Cloud-native agentic AI platform for ECG classification, integrating MLOps, LLMOps, RAG, CI/CD, and Kubernetes.

## PostgreSQL Conversation Persistence

CardioNexus uses PostgreSQL 16, asynchronous SQLAlchemy,
psycopg, and Alembic for persistent conversation history
and agent execution telemetry.

### Local database setup

For a fresh installation, generate a database password:

    if [ ! -e .env ]; then
        (
            umask 077
            python -c 'import secrets; print("CARDIONEXUS_POSTGRES_PASSWORD=" + secrets.token_hex(32))' > .env
        )
    fi

Retain your existing password if PostgreSQL has already
been initialized.

Start the application and apply migrations:

    docker compose up -d --wait postgres
    docker compose build backend frontend
    docker compose run --rm --no-deps backend alembic upgrade head
    docker compose up -d

The application also requires local research artifacts
and Ollama models.

Open http://localhost:5173.

### Database architecture

| Table | Purpose |
|---|---|
| conversations | Conversation identifiers and hashed access tokens |
| messages | Ordered conversation history |
| agent_runs | Execution status, model, latency, and errors |
| tool_calls | Ordered MCP tool names |
| alembic_version | Applied migration revision |

Conversation history survives browser refreshes and
backend restarts. Conversation deletion cascades to
messages and execution telemetry.

Restored answers do not retain original tool evidence.

### Verify database migrations

    docker compose exec -T backend alembic current
    docker compose exec -T backend alembic check

### Continuous integration

GitHub Actions verifies artifact-independent backend tests,
PostgreSQL integration tests, database migrations,
frontend tests, and Docker image builds.

Artifact-dependent tests remain in the full local suite.

### Security and limitations

- Database credentials are stored in an ignored .env file.
- PostgreSQL is not exposed through a host port.
- Conversation access tokens are hashed.
- Database records persist in a named Docker volume.
- Execution telemetry is best-effort.
- The application is intended for research demonstrations.
- Do not store identifiable patient information.
- Public deployment requires additional authentication,
  rate limiting, backup, and security controls.
- Do not run docker compose down -v unless you intend
  to permanently remove the database volume.

## Hybrid LLM Inference

The Research Copilot supports two inference modes:

| Mode | Provider | Conversation storage |
|---|---|---|
| Private | Local Qwen3 4B through Ollama | PostgreSQL |
| Public research | Gemini 3.1 Flash-Lite | Temporary session |

Public research mode requires explicit consent and permits
approved aggregate research data and verified article passages.

Raw ECG signals, individual prediction tools, private conversation
history, and credentials must not be transmitted to Gemini.

Optional backend environment variables:

- CARDIONEXUS_GEMINI_PUBLIC_MODE
- CARDIONEXUS_GEMINI_API_KEY
- CARDIONEXUS_GEMINI_APPROVED_CORPUS_SHA256

Gemini is disabled by default. Enable it only after reviewing
the approved research corpus and the provider's data-use terms.

Ollama remains responsible for local article embeddings and
private language-model inference.

Public research mode does not mean unauthenticated internet access.

## Kubernetes Deployment

CardioNexus supports local container orchestration using Kubernetes
and kind, including rolling updates, persistent PostgreSQL storage,
horizontal scaling, and automatic pod replacement.

See the [Kubernetes deployment guide](deploy/kubernetes/README.md)
for setup instructions, integration tests, and deployment limitations.
