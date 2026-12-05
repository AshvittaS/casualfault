"""Layer 2 — typed dependency graph G_t = (V, E_t, T) reconstructed from events.

Only explicit/inferred non-temporal links become causal edges; temporal-only and
uncertain links are kept but flagged, so downstream analysis can ignore them.
"""

from __future__ import annotations

import networkx as nx

from causalfault.capture.events import DependencyConfidence, DependencyKind, ExecutionEvent


def build_graph(events: list[ExecutionEvent]) -> nx.DiGraph:
    g = nx.DiGraph()
    for e in events:
        g.add_node(e.event_id, component=e.component_id, type=e.component_type.value,
                   t=e.timestamp.isoformat(), config=e.config_version,
                   model=e.model_version, faults=list(e.injected_faults))
    for e in events:
        for p in e.parent_events:
            if p.event_id not in g:
                g.add_node(p.event_id, component="<missing>", type="unknown")
            causal = (p.kind != DependencyKind.TEMPORAL
                      and p.confidence != DependencyConfidence.UNCERTAIN)
            g.add_edge(p.event_id, e.event_id, kind=p.kind.value,
                       confidence=p.confidence.value, causal=causal)
    return g


def causal_subgraph(g: nx.DiGraph) -> nx.DiGraph:
    h = nx.DiGraph()
    h.add_nodes_from(g.nodes(data=True))
    h.add_edges_from((u, v, d) for u, v, d in g.edges(data=True) if d.get("causal"))
    return h


def validate(g: nx.DiGraph) -> dict:
    """Structural checks: acyclic, no dangling parents, single sink, completeness."""
    missing = [n for n, d in g.nodes(data=True) if d.get("component") == "<missing>"]
    cg = causal_subgraph(g)
    sinks = [n for n in cg if cg.out_degree(n) == 0]
    return {
        "acyclic": nx.is_directed_acyclic_graph(g),
        "missing_parents": len(missing),
        "n_nodes": g.number_of_nodes(),
        "n_causal_edges": cg.number_of_edges(),
        "n_noncausal_edges": g.number_of_edges() - cg.number_of_edges(),
        "sinks": [g.nodes[s]["component"] for s in sinks],
        "complete": not missing and nx.is_directed_acyclic_graph(g),
    }


def upstream_components(g: nx.DiGraph, component: str) -> list[str]:
    """Components with a causal path into `component` (candidate causes, NOT established)."""
    cg = causal_subgraph(g)
    targets = [n for n, d in cg.nodes(data=True) if d.get("component") == component]
    anc: set[str] = set()
    for t in targets:
        anc |= nx.ancestors(cg, t)
    return sorted({cg.nodes[a]["component"] for a in anc})


def component_graph(g: nx.DiGraph) -> nx.DiGraph:
    """Collapse event graph to a component-level architecture graph."""
    h = nx.DiGraph()
    for u, v, d in g.edges(data=True):
        cu, cv = g.nodes[u].get("component"), g.nodes[v].get("component")
        if h.has_edge(cu, cv):
            h[cu][cv]["count"] += 1
        else:
            h.add_edge(cu, cv, kind=d["kind"], causal=d["causal"], count=1)
    return h
