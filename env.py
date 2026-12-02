"""env.py -- graph environment: grid graph with obstacles, N robots, subgoals, handoffs."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import networkx as nx

@dataclass
class Config:
    grid_rows: int = 6
    grid_cols: int = 6
    obstacle_frac: float = 0.12
    n_robots: int = 4
    subgoals_per_robot: int = 2
    n_handoffs: int = 2
    node_capacity: int = 1
    handoff_window: int = 2       # delta
    max_rendezvous_wait: int = 8  # beta
    horizon: int = 200
    seed: int = 0
    graph_type: str = "grid"      # grid | warehouse | geometric | smallworld

def config_for(N, seed=1, beta=10, horizon=200, obstacle_frac=0.12, graph_type="grid"):
    sg, hd = 2, max(1, round(N / 3))
    need = N * (1 + sg) + hd
    side = max(5, math.ceil(math.sqrt((need + N) / 0.7)))
    return Config(seed=seed, n_robots=N, grid_rows=side, grid_cols=side,
                  subgoals_per_robot=sg, n_handoffs=hd, max_rendezvous_wait=beta,
                  horizon=horizon, obstacle_frac=obstacle_frac, graph_type=graph_type)

def _relabel(H):
    """Give every graph node a 2-D integer label so the space-time A* heuristic works."""
    pos = nx.spring_layout(H, seed=0) if not all(isinstance(n, tuple) for n in H.nodes()) else None
    if pos is None: return H
    mapping, used = {}, set()
    for n, (x, y) in pos.items():
        a, b = int(round(x * 12)), int(round(y * 12))
        while (a, b) in used: b += 1
        used.add((a, b)); mapping[n] = (a, b)
    return nx.relabel_nodes(H, mapping)


def build_warehouse(cfg, rng):
    """Aisle topology: full horizontal corridors, vertical racks pierced by cross-aisles."""
    R, C = cfg.grid_rows, cfg.grid_cols
    G = nx.grid_2d_graph(R, C)
    for r in range(R):
        for c in range(C):
            if r % 2 == 1 and c % 3 != 0:          # rack cells blocked except at cross-aisles
                if G.has_node((r, c)): G.remove_node((r, c))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    for u, v in G.edges(): G[u][v]["weight"] = 1
    return G


def build_geometric(cfg, rng):
    """Random geometric graph: irregular degrees, unlike the regular grid."""
    n = cfg.grid_rows * cfg.grid_cols
    for _ in range(40):
        H = nx.random_geometric_graph(n, radius=1.15 / math.sqrt(n) * 1.6, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(H):
            H = _relabel(H)
            for u, v in H.edges(): H[u][v]["weight"] = 1
            return H
    return build_graph(Config(**{**cfg.__dict__, "graph_type": "grid"}), rng)


def build_smallworld(cfg, rng):
    """Grid plus a few long-range shortcuts: shortest paths concentrate on the shortcuts."""
    G = nx.grid_2d_graph(cfg.grid_rows, cfg.grid_cols)
    nodes = list(G.nodes())
    for _ in range(max(2, len(nodes) // 12)):
        u, v = (nodes[i] for i in rng.choice(len(nodes), size=2, replace=False))
        G.add_edge(u, v)
    for u, v in G.edges(): G[u][v]["weight"] = 1
    return G


def build_maze(cfg, rng):
    """Braided maze: a randomized-DFS spanning tree over the grid plus a few loop edges.
    Shortest-path length between cells is far longer than their Manhattan distance (walls force
    detours), so a geometric heuristic badly under-estimates route length while a graph-aware
    predictor, seeing the true adjacency, can recover it."""
    R, C = cfg.grid_rows, cfg.grid_cols
    full = nx.grid_2d_graph(R, C)
    start = (0, 0)
    visited = {start}; stack = [start]
    tree = nx.Graph(); tree.add_nodes_from(full.nodes())
    while stack:
        u = stack[-1]
        nbrs = [v for v in full.neighbors(u) if v not in visited]
        if not nbrs:
            stack.pop(); continue
        v = nbrs[int(rng.integers(len(nbrs)))]
        tree.add_edge(u, v); visited.add(v); stack.append(v)
    extra = [e for e in full.edges() if not tree.has_edge(*e)]
    k = int(0.08 * len(extra))                       # light braiding -> a few loops, still maze-like
    for i in rng.permutation(len(extra))[:k]:
        tree.add_edge(*extra[i])
    for u, v in tree.edges(): tree[u][v]["weight"] = 1
    return tree


def build_graph(cfg: Config, rng: np.random.Generator) -> nx.Graph:
    if cfg.graph_type == "warehouse": return build_warehouse(cfg, rng)
    if cfg.graph_type == "geometric": return build_geometric(cfg, rng)
    if cfg.graph_type == "smallworld": return build_smallworld(cfg, rng)
    if cfg.graph_type == "maze": return build_maze(cfg, rng)
    G = nx.grid_2d_graph(cfg.grid_rows, cfg.grid_cols)
    nodes = list(G.nodes())
    n_remove = int(cfg.obstacle_frac * len(nodes))
    for _ in range(20):
        H = G.copy()
        victims = rng.choice(len(nodes), size=n_remove, replace=False)
        H.remove_nodes_from([nodes[i] for i in victims])
        if H.number_of_nodes() > 0 and nx.is_connected(H):
            for u, v in H.edges():
                H[u][v]["weight"] = 1
            return H
    for u, v in G.edges():
        G[u][v]["weight"] = 1
    return G

@dataclass
class Mission:
    starts: dict
    subgoals: dict
    handoffs: list                # (robot_i, robot_j, rendezvous_node)

def build_mission(G: nx.Graph, cfg: Config, rng: np.random.Generator) -> Mission:
    nodes = list(G.nodes())
    need = cfg.n_robots * (1 + cfg.subgoals_per_robot) + cfg.n_handoffs
    picks = rng.choice(len(nodes), size=min(len(nodes), need), replace=False)
    pool = [nodes[i] for i in picks]
    it = iter(pool)
    starts, subgoals = {}, {}
    for r in range(cfg.n_robots):
        starts[r] = next(it)
        subgoals[r] = [next(it) for _ in range(cfg.subgoals_per_robot)]
    handoffs = []
    for _ in range(cfg.n_handoffs):
        i, j = (int(x) for x in rng.choice(cfg.n_robots, size=2, replace=False))
        node = next(it)
        handoffs.append((i, j, node))
        subgoals[i].append(node)
        subgoals[j].append(node)
    return Mission(starts, subgoals, handoffs)

def plan_route(G, start, ordered_goals):
    route = [start]
    cur = start
    for g in ordered_goals:
        seg = nx.shortest_path(G, cur, g, weight="weight")
        route.extend(seg[1:])
        cur = g
    return route

def make_instance(cfg, inst_seed):
    rng = np.random.default_rng(inst_seed)
    G = build_graph(cfg, rng)
    m = build_mission(G, cfg, rng)
    return G, m
