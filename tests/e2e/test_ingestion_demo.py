"""Acceptance tests for the live-ingestion demo surface (Phase B–D).

The flow/progression assertions run against the deterministic SHA-256 embedder
from ``tests/e2e/conftest.py``; real-MiniLM merge behaviour is covered by the
manual live smoke against the running API.

These pin the contract that makes the evaluator demo honest and reproducible:

* the ingest endpoint is master-key gated and rejects unknown sources / bad input
* a drip-fed story grows the temporal graph as sources and amplification arrive
* a tier-0 fact-check debunk forces the FAKE floor
* a negation of a trusted, verified story flips to FAKE via the shipped guard
* the timeline and graph endpoints expose the per-step evidence the UI renders
"""

from __future__ import annotations

import pytest

from api.routes import ingest as ingest_routes


@pytest.fixture(autouse=True)
def clear_ingest_events(tmp_path, monkeypatch):
    """Isolate the demo timeline and its audit file per test."""
    ingest_routes._EVENTS.clear()
    monkeypatch.setattr(ingest_routes, "_EVENTS_PATH", tmp_path / "events.jsonl")
    yield
    ingest_routes._EVENTS.clear()


def _post(client, headers, payload):
    return client.post("/v1/ingest", headers=headers, json=payload)


def test_ingest_requires_master_key(e2e_client):
    resp = e2e_client.post(
        "/v1/ingest",
        json={
            "title": "Parliament passes the new data protection bill",
            "content": "A viral post claims the bill was passed today.",
        },
    )
    assert resp.status_code == 401


def test_ingest_rejects_unknown_source(e2e_client, auth_headers):
    resp = _post(
        e2e_client,
        auth_headers,
        {
            "title": "Parliament passes the new data protection bill",
            "content": "A viral post claims the bill was passed today.",
            "source_key": "not_a_real_source",
        },
    )
    assert resp.status_code == 422
    assert "UNKNOWN_SOURCE_KEY" in resp.json()["detail"]


def test_ingest_rejects_degenerate_content(e2e_client, auth_headers):
    resp = _post(
        e2e_client,
        auth_headers,
        {
            "title": "aaaaaaaaaaaaaaaaaaaa",
            "content": "aaaaaaaaaaaaaaaaaaaa",
        },
    )
    assert resp.status_code == 422
    assert "INSUFFICIENT_INPUT" in resp.json()["detail"]


def test_scenario_and_sources_endpoints(e2e_client, auth_headers):
    scenarios = e2e_client.get("/v1/ingest/scenario", headers=auth_headers)
    assert scenarios.status_code == 200
    names = scenarios.json()["scenarios"]
    assert {"rumor_arc", "bill_arc"} <= set(names)
    assert "heuristic_note" in scenarios.json()

    sources = e2e_client.get("/v1/ingest/sources", headers=auth_headers)
    assert sources.status_code == 200
    keys = {row["key"] for row in sources.json()["sources"]}
    assert {"unverified_twitter", "the_hindu", "altnews_en"} <= keys


async def test_rumor_arc_grows_graph_then_debunks(e2e_client, auth_headers):
    scenario = e2e_client.get("/v1/ingest/scenario", headers=auth_headers).json()[
        "scenarios"
    ]["rumor_arc"]

    results = []
    for event in scenario:
        resp = _post(e2e_client, auth_headers, event)
        assert resp.status_code == 200, resp.text
        results.append(resp.json())

    # A lone tier-3 claim has no evidence: the shipped no-evidence gate applies.
    assert results[0]["verdict"]["label"] == "UNVERIFIED"

    # The amplification steps grow the real temporal graph.
    cascades = [r["graph"]["features"]["cascade_size"] for r in results[:3]]
    assert cascades == sorted(cascades)
    assert cascades[-1] > cascades[0]
    assert results[2]["graph"]["features"]["depth"] >= results[0]["graph"]["features"]["depth"]
    assert results[2]["verdict"]["tgnn_score"] is not None

    # Per-stage trace is present and ordered.
    stage_ids = [stage["id"] for stage in results[0]["stages"]]
    assert stage_ids == [
        "INGEST", "LANGUAGE", "EMBED", "CLUSTER",
        "SCORERS", "FUSION", "OVERRIDES", "VERDICT",
    ]
    assert results[0]["stages"][0]["detail"].startswith("Unverified Twitter")
    assert "cosine" in results[0]["stages"][2]["detail"]
    assert "0.35*" in results[0]["stages"][5]["detail"]

    # Coordination appears once simulated amplifiers arrive.
    assert results[1]["actors"]["cib_detected"] is True
    assert results[1]["actors"]["top"]["size"] >= 2
    assert results[1]["event"]["actor_cluster_size"] >= 2

    # Cluster state endpoint exposes the item/source table for a chosen cluster.
    rumor_cluster = results[2]["verdict"]["cluster_id"]
    state = e2e_client.get(
        f"/v1/ingest/state?cluster_id={rumor_cluster}", headers=auth_headers
    ).json()
    assert state["items"]
    assert state["actors"]["cib_detected"] is True
    assert state["graph"]["nodes"]

    # The tier-0 fact-check debunk forces the FAKE floor (score 0.85).
    assert results[-1]["verdict"]["label"] == "FAKE"
    assert results[-1]["verdict"]["score_breakdown"]["final_score"] >= 0.85

    timeline = e2e_client.get("/v1/ingest/timeline", headers=auth_headers).json()
    assert timeline["count"] == len(scenario)
    assert timeline["events"][0]["heuristic_note"]
    assert timeline["events"][0]["replay_note"]

    graph = e2e_client.get("/v1/ingest/graph", headers=auth_headers).json()
    assert graph["nodes"] and graph["edges"]
    assert "0.35*rate" in graph["formula"]["tgnn_score"]


async def test_rumor_arc_graph_scores_match_shipped_heuristic(
    e2e_client, auth_headers
):
    from ml.temporal.inference import infer_temporal_graph

    scenario = e2e_client.get("/v1/ingest/scenario", headers=auth_headers).json()[
        "scenarios"
    ]["rumor_arc"]
    for event in scenario[:3]:
        assert _post(e2e_client, auth_headers, event).status_code == 200

    graph = e2e_client.get("/v1/ingest/graph", headers=auth_headers).json()
    shipped = infer_temporal_graph(
        {"nodes": graph["nodes"], "edges": graph["edges"], **graph["features"]}
    )
    assert graph["scores"]["tgnn_score"] == pytest.approx(shipped.tgnn_score, abs=1e-4)
    assert graph["scores"]["virality_score"] == pytest.approx(
        shipped.virality_score, abs=1e-4
    )


async def test_bill_arc_negation_flips_to_fake(e2e_client, auth_headers):
    scenario = e2e_client.get("/v1/ingest/scenario", headers=auth_headers).json()[
        "scenarios"
    ]["bill_arc"]

    assert len(scenario) == 20
    results = []
    for event in scenario:
        resp = _post(e2e_client, auth_headers, event)
        assert resp.status_code == 200, resp.text
        results.append(resp.json())

    # Social amplification + one regional outlet + a single trusted report are
    # still not enough: the source gate withholds confirmation until a second
    # major outlet arrives.
    assert [r["verdict"]["label"] for r in results[:6]] == ["UNVERIFIED"] * 6
    assert results[5]["verdict"]["label"] == "UNVERIFIED"  # The Hindu alone

    # PTI resolves the gate; the remaining trusted outlets corroborate.
    assert [r["verdict"]["label"] for r in results[6:13]] == ["REAL"] * 7
    for result in results[6:13]:
        assert any(source["tier"] <= 1 for source in result["verdict"]["sources"])

    # Three tier-0 fact-check confirmations apply the real ceiling.
    assert all(
        "TIER0_CEILING" in result["event"]["gates"] for result in results[10:13]
    )

    # Two negations are contradicted by the verified cluster and flip to FAKE.
    assert [r["verdict"]["label"] for r in results[13:15]] == ["FAKE", "FAKE"]
    for result in results[13:15]:
        assert "opposite of a verified true story" in result["verdict"]["explanation"]
        assert "CONTRADICTION_GUARD" in result["event"]["gates"]

    # Recovery: affirmative duplicates leave the negation clusters and rejoin
    # the verified story.
    assert [r["verdict"]["label"] for r in results[15:]] == ["REAL"] * 5


def test_reset_clears_timeline(e2e_client, auth_headers):
    ingest = _post(
        e2e_client,
        auth_headers,
        {
            "title": "Parliament passes the new data protection bill",
            "content": "A viral post claims the bill was passed today.",
            "source_key": "unverified_twitter",
        },
    )
    assert ingest.status_code == 200
    assert e2e_client.get("/v1/ingest/timeline", headers=auth_headers).json()["count"] == 1

    reset = e2e_client.post("/v1/ingest/reset", headers=auth_headers)
    assert reset.status_code == 200
    assert reset.json()["cleared"] >= 1
    assert e2e_client.get("/v1/ingest/timeline", headers=auth_headers).json()["count"] == 0


async def test_replay_endpoint_reproduces_timeline(e2e_client, auth_headers):
    resp = e2e_client.post(
        "/v1/ingest/replay", headers=auth_headers, json={"name": "bill_arc"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario"] == "bill_arc"
    assert len(body["steps"]) == 20
    labels = [step["verdict"]["label"] for step in body["steps"]]
    assert labels[:6] == ["UNVERIFIED"] * 6
    assert labels[6:13] == ["REAL"] * 7
    assert labels[13:15] == ["FAKE", "FAKE"]
    assert labels[15:] == ["REAL"] * 5

    timeline = e2e_client.get("/v1/ingest/timeline", headers=auth_headers).json()
    assert timeline["count"] == 20
