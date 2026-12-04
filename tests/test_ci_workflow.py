from __future__ import annotations

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
REPO = Path(__file__).resolve().parents[1]


def _content() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _parsed() -> dict:
    return yaml.safe_load(_content())


def test_ci_workflow_exists_and_is_valid_yaml():
    assert WORKFLOW.is_file()
    doc = _parsed()
    assert set(doc["jobs"]) >= {"lint", "test", "docker"}


def test_ci_has_concurrency_control():
    content = _content()
    assert "concurrency:" in content
    assert "cancel-in-progress: true" in content


def test_ci_lints_with_ruff():
    import re

    assert re.search(r"ruff(@\S+)? check", _content())


def test_ci_installs_cpu_torch_to_skip_cuda_wheel():
    assert "download.pytorch.org/whl/cpu" in _content()


def test_ci_tests_multiple_python_versions():
    content = _content()
    assert "python-version" in content
    assert '"3.11"' in content and '"3.12"' in content


def test_ci_enforces_coverage():
    content = _content()
    assert "--cov=" in content
    assert "--cov-fail-under=" in content
    assert "--cov-fail-under=60" in content
    assert "--cov-report=xml" in content


def test_ci_validates_docker_compose():
    assert "docker compose config" in _content()


def test_ci_builds_docker_image():
    assert "docker build" in _content()


def test_ci_uses_pinned_action_versions():
    content = _content()
    assert "actions/checkout@v4" in content
    assert "astral-sh/setup-uv@v5" in content


def test_ci_does_not_reference_stale_branches():
    assert "Nitin" not in _content()


def test_ci_jobs_wait_for_lint():
    doc = _parsed()
    assert doc["jobs"]["test"].get("needs") == ["lint"]
    assert doc["jobs"]["docker"].get("needs") == ["lint"]


def test_requirements_pins_transformer_stack():
    # 2026-10-15: unpinned transformers floated to 5.18+, which calls
    # torch.accelerator at import and breaks with torch 2.5.1.
    reqs = (REPO / "requirements.txt").read_text()
    assert "transformers==" in reqs
    assert "sentence-transformers==" in reqs


# ---------------------------------------------------------------------------
# App-specific gates added 2026-10-17: each one guards a failure mode that
# only shows up in this codebase (broken syntax, new bandit-grade finding, a
# DOM id the JS looks up disappearing, the image dropping the web assets).
# ---------------------------------------------------------------------------


def test_ci_declares_the_app_specific_gates():
    doc = _parsed()
    assert set(doc["jobs"]) >= {"lint", "syntax", "security", "frontend", "test", "docker"}


def test_ci_app_source_list_matches_the_repo():
    """Every path the syntax/security/docker gates scan must actually exist."""
    sources = _parsed()["env"]["APP_SOURCES"].split()
    assert "api" in sources and "nlp" in sources
    for entry in sources:
        assert (REPO / entry).exists(), f"APP_SOURCES entry does not exist: {entry}"


def test_ci_byte_compiles_the_application():
    content = _content()
    assert "python -m compileall" in content
    assert "$APP_SOURCES" in content


def test_ci_runs_bandit_on_a_311_interpreter():
    content = _content()
    # bandit uses ast.Num, removed in 3.12: it must run on 3.11.
    assert "--python 3.11 bandit@" in content
    assert "--skip B104,B301,B403" in content
    assert "-ll" in content


def test_ci_parses_the_browser_javascript():
    content = _content()
    assert "node --check" in content
    assert "web/assets/js/main.js" in content
    assert "web/assets/js/tailwind-config.js" in content


def test_ci_runs_the_frontend_contract_tests():
    assert "tests/test_frontend_static.py" in _content()


def test_ci_frontend_job_skips_the_heavy_conftest():
    # The job installs pytest only; tests/conftest.py pulls in the application
    # stack and an autouse embedder fixture, so it must not be loaded there.
    assert "--noconftest" in _content()


def test_ci_fails_on_unknown_pytest_markers():
    assert "--strict-markers" in _content()


def test_ci_smokes_the_built_image():
    content = _content()
    assert "docker run --rm --entrypoint python" in content
    assert "assets/js/main.js" in content


def test_ci_every_job_waits_for_lint():
    doc = _parsed()
    for name, job in doc["jobs"].items():
        if name == "lint":
            continue
        assert job.get("needs") == ["lint"], f"job {name} does not gate on lint"
