# CardioNexus Kubernetes Deployment

CardioNexus supports local Kubernetes deployment using kind
and Docker Desktop.

## Architecture

- Frontend: React application served through Nginx
- Backend: FastAPI, ML inference, MCP tools, and RAG
- Database: PostgreSQL StatefulSet with persistent storage
- Database migrations: Kubernetes Job using Alembic
- LLM inference and embeddings: Host Ollama service
- Research artifacts: Read-only local volume mounts
- Networking: Internal Kubernetes Services

## Prerequisites

- Docker Desktop
- kind
- kubectl
- Python environment with project dependencies
- Prepared ECG datasets, trained models, and research results
- Running Ollama service with the required models

## Deployment

Run the following commands from the repository root.

Create the cluster:

    ./deploy/kubernetes/create-kind-cluster.sh

Create the namespace and database credentials:

    kubectl --context kind-cardionexus apply -f deploy/kubernetes/namespace.yaml
    python deploy/kubernetes/create-db-secret.py

Deploy PostgreSQL:

    kubectl --context kind-cardionexus apply -f deploy/kubernetes/postgres.yaml
    kubectl --context kind-cardionexus -n cardionexus rollout status statefulset/postgres --timeout=180s

Build and load application images:

    docker build -t cardionexus-backend:k8s-local .
    docker build -t cardionexus-frontend:k8s-local ./frontend
    kind load docker-image cardionexus-backend:k8s-local --name cardionexus
    kind load docker-image cardionexus-frontend:k8s-local --name cardionexus

Configure the backend and execute database migrations:

    kubectl --context kind-cardionexus apply -f deploy/kubernetes/backend-config.yaml
    kubectl --context kind-cardionexus apply -f deploy/kubernetes/migration-job.yaml
    kubectl --context kind-cardionexus -n cardionexus wait --for=condition=complete job/db-migration --timeout=180s

Deploy the application:

    kubectl --context kind-cardionexus apply -f deploy/kubernetes/backend.yaml
    kubectl --context kind-cardionexus apply -f deploy/kubernetes/frontend.yaml
    kubectl --context kind-cardionexus -n cardionexus rollout status deployment/backend --timeout=180s
    kubectl --context kind-cardionexus -n cardionexus rollout status deployment/frontend --timeout=180s

Expose the frontend locally:

    kubectl --context kind-cardionexus -n cardionexus port-forward --address 127.0.0.1 service/frontend 15174:80

Open http://127.0.0.1:15174 in your browser.

## Integration testing

With port forwarding active, run:

    python deploy/kubernetes/smoke-test.py

## Validated capabilities

- Dataset availability and all 16 trained models
- MCP benchmark retrieval
- Rolling backend replacement
- Conversation persistence across backend restarts
- Contextual conversation recovery
- Manual horizontal scaling to two backend replicas
- Automatic backend pod replacement
- PostgreSQL persistent volume provisioning

## Deployment limitations

This configuration targets local development and validation.

The cluster uses a single node, local research artifact mounts,
and local persistent storage. It does not establish multi-node
high availability or production-grade storage durability.

Gemini public research mode is disabled in this configuration.

Database credentials are generated locally rather than committed
to the repository. Kubernetes Secrets require additional security
controls in production environments.

Deleting the kind cluster may destroy its local database storage.

The existing GCP Docker Compose deployment is independent of
this Kubernetes environment.
