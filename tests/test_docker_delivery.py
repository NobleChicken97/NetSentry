"""Structural checks for the local, reproducible Compose demo."""
from __future__ import annotations

from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_compose_demo_declares_required_services_and_healthchecks() -> None:
    compose_path = PROJECT_ROOT / "docker-compose.yml"
    assert compose_path.exists()

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"app", "postgres", "redis", "qdrant"} <= set(services)
    assert services["app"]["ports"] == ["${APP_PORT:-8001}:8000"]
    assert services["app"]["healthcheck"]
    assert services["app"]["healthcheck"]["start_period"] == "300s"
    assert services["app"]["healthcheck"]["retries"] >= 5
    assert services["app"]["depends_on"]
    assert services["app"]["environment"]["RAG_ENABLED"] == "true"
    assert services["qdrant"]["healthcheck"]["test"] == [
        "CMD-SHELL", "bash -c '</dev/tcp/localhost/6333'"
    ]


def test_compose_ingester_refreshes_kb_on_schedule() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    ingester = compose["services"]["ingester"]
    assert ingester["environment"]["QDRANT_URL"] == "http://qdrant:6333"
    assert ingester["depends_on"]["qdrant"]["condition"] == "service_healthy"
    command = " ".join(ingester["command"])
    assert "python -m rag.ingester" in command
    assert "sleep 21600" in command  # 6h cadence per rag/ingester.py schedule note
    # It is a batch loop with no web server, so the inherited HTTP healthcheck is off.
    assert ingester["healthcheck"]["disable"] is True


def test_dockerfile_and_ignore_file_support_the_python_app() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    ignored = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "python:3.11-slim" in dockerfile
    assert "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1" in dockerfile
    assert "pip install --no-cache-dir -r requirements.txt" in dockerfile
    assert '"run.py"' in dockerfile
    assert '"--seed-demo"' in dockerfile
    assert ".env" in ignored
    assert "data/pheme" in ignored
    assert "data/processed/*.pkl" in ignored
    # Trained heads ship in the image so a container run is model-backed.
    assert "models/trained/*" in ignored
    assert "!models/trained/content_classifier.joblib" in ignored
    assert "!models/trained/virality_logistic.joblib" in ignored
