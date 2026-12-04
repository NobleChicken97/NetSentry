"""Production-safe temporal inference wrapper with graceful fallback."""
from __future__ import annotations

from dataclasses import dataclass

from core.deduplicator import StoryCluster
from ml.adapters import cluster_to_temporal_graph
from ml.data.features import extract_graph_features


@dataclass
class TemporalSignals:
    temporal_score: float
    tgnn_score: float
    virality_score: float


def infer_temporal_graph(graph: dict) -> TemporalSignals:
    features = extract_graph_features(graph)

    cascade = features.get("cascade_size", 0.0)
    depth = features.get("depth", 0.0)
    span = max(features.get("span_seconds", 0.0), 1.0)
    reply_edges = features.get("edge_reply", 0.0)

    spread_rate = (cascade + reply_edges) / (span / 3600.0)
    rate_norm = _clamp(spread_rate / 500.0)
    cascade_norm = _clamp(cascade / 200.0)
    depth_norm = _clamp(depth / 8.0)

    tgnn_score = _clamp(0.35 * rate_norm + 0.40 * cascade_norm + 0.25 * depth_norm)
    virality_score = _clamp(0.45 * rate_norm + 0.35 * cascade_norm + 0.20 * depth_norm)

    return TemporalSignals(
        temporal_score=tgnn_score,
        tgnn_score=tgnn_score,
        virality_score=virality_score,
    )


class TemporalInference:
    """Infer temporal and virality signals from a cluster.

    This uses deterministic graph features as a fallback-first production path.
    """

    async def score_cluster(self, cluster: StoryCluster) -> TemporalSignals:
        return infer_temporal_graph(cluster_to_temporal_graph(cluster))


def _clamp(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value
