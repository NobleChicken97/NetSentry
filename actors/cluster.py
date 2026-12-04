"""Similarity graph and clustering."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, cast

from actors.traces import build_user_traces

FEATURE_GROUPS = {
    "hashtags": "hashtag",
    "domains": "domain",
    "urls": "url",
    "mentioned_users": "mention",
    "retweeted_tweet_ids": "retweet",
    "active_hours": "hour",
}


def vectorize_trace(trace: dict, feature_groups: dict[str, str] | None = None) -> dict[str, float]:
    """Convert a user trace into a sparse feature vector."""
    groups = feature_groups or FEATURE_GROUPS
    vector: dict[str, float] = {}
    for group_name, prefix in groups.items():
        values = trace.get(group_name) or {}
        if isinstance(values, dict):
            for key, value in values.items():
                weight = _float_weight(value)
                if weight > 0:
                    vector[f"{prefix}:{key}"] = weight
        elif isinstance(values, list):
            for key in values:
                feature = f"{prefix}:{key}"
                vector[feature] = vector.get(feature, 0.0) + 1.0
    return vector


def cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    """Compute cosine similarity for two sparse vectors."""
    if not left or not right:
        return 0.0

    shared = set(left) & set(right)
    dot = sum(left[key] * right[key] for key in shared)
    if dot == 0:
        return 0.0

    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def build_similarity_edges(
    traces: dict[str, dict],
    *,
    min_similarity: float = 0.1,
    top_frac: float | None = None,
    max_edges: int | None = None,
) -> list[dict]:
    """Build user-user similarity edges from behavioral traces."""
    vectors = {user_id: vectorize_trace(trace) for user_id, trace in sorted(traces.items())}
    user_ids = sorted(vectors)
    edges: list[dict] = []

    for left_index, src_user_id in enumerate(user_ids):
        for dst_user_id in user_ids[left_index + 1 :]:
            similarity = cosine_similarity(vectors[src_user_id], vectors[dst_user_id])
            if similarity < min_similarity:
                continue
            edges.append(
                {
                    "src_user_id": src_user_id,
                    "dst_user_id": dst_user_id,
                    "similarity": similarity,
                    "shared_features": sorted(set(vectors[src_user_id]) & set(vectors[dst_user_id])),
                }
            )

    edges.sort(key=lambda edge: (-edge["similarity"], edge["src_user_id"], edge["dst_user_id"]))
    if top_frac is not None and 0 < top_frac < 1 and edges:
        keep_count = max(1, math.ceil(len(edges) * top_frac))
        edges = edges[:keep_count]
    if max_edges is not None:
        edges = edges[:max_edges]
    return edges


def detect_coordination(
    traces_or_events: dict[str, dict] | Iterable[dict] | None = None,
    *,
    min_similarity: float = 0.5,
    top_frac: float | None = None,
    max_edges: int | None = None,
    min_cluster_size: int = 2,
    method: str = "components",
) -> list[dict]:
    """Build a similarity graph and return user clusters.

    The default connected-components method preserves the Phase 0 behavior.
    The optional Louvain method uses weighted greedy modularity communities.
    """
    if method not in {"components", "louvain"}:
        raise ValueError("method must be 'components' or 'louvain'")
    if traces_or_events is None:
        return []

    if isinstance(traces_or_events, dict):
        traces = cast(dict[str, dict], traces_or_events)
    else:
        traces = build_user_traces(traces_or_events)

    edges = build_similarity_edges(
        traces, min_similarity=min_similarity, top_frac=top_frac, max_edges=max_edges
    )
    if method == "components":
        components = _connected_components(edges)
    else:
        components = _louvain_components(edges)
    clusters: list[dict] = []

    for component in components:
        members = sorted(component)
        if len(members) < min_cluster_size:
            continue
        cluster_edges = [
            edge
            for edge in edges
            if edge["src_user_id"] in component and edge["dst_user_id"] in component
        ]
        if not cluster_edges:
            continue
        avg_similarity = sum(edge["similarity"] for edge in cluster_edges) / len(cluster_edges)
        clusters.append(
            {
                "cluster_id": f"cluster-{len(clusters) + 1}",
                "members": members,
                "size": len(members),
                "avg_similarity": avg_similarity,
                "suspicion_score": _suspicion_score(len(members), avg_similarity),
                "edge_count": len(cluster_edges),
                "edges": cluster_edges,
            }
        )

    clusters.sort(key=lambda cluster: (-cluster["suspicion_score"], -cluster["size"], cluster["members"]))
    return clusters


def _louvain_components(edges: list[dict]) -> list[set[str]]:
    if not edges:
        return []
    try:
        import networkx as nx
    except ImportError:
        return _connected_components(edges)

    graph = nx.Graph()
    for edge in edges:
        graph.add_edge(
            edge["src_user_id"],
            edge["dst_user_id"],
            weight=edge["similarity"],
        )
    communities = nx.community.greedy_modularity_communities(
        graph,
        weight="weight",
    )
    return sorted(
        (set(community) for community in communities),
        key=lambda community: tuple(sorted(community)),
    )


def _connected_components(edges: list[dict]) -> list[set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        src = edge["src_user_id"]
        dst = edge["dst_user_id"]
        adjacency[src].add(dst)
        adjacency[dst].add(src)

    seen: set[str] = set()
    components: list[set[str]] = []
    for user_id in sorted(adjacency):
        if user_id in seen:
            continue
        stack = [user_id]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.add(current)
            stack.extend(sorted(adjacency[current] - seen))
        components.append(component)
    return components


def _suspicion_score(size: int, avg_similarity: float) -> float:
    size_boost = 1.0 + max(0, size - 2) * 0.1
    return min(1.0, avg_similarity * size_boost)


def _float_weight(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
