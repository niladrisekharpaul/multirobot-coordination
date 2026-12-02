"""
A torch-free temporal graph-convolutional predictor (SGC-style) for robot urgency.

Model.  For an instance graph G we form the symmetrically normalized adjacency
  A_hat = D^{-1/2}(A + I)D^{-1/2}
and precompute its powers {I, A_hat, A_hat^2, A_hat^3} (graph convolution operators).
For a robot at position p, with its still-to-visit subgoal set S and a 2-step position
history, we build node-indicator channels X = [1_p, 1_S, 1_{prev1}, 1_{prev2}, deg/4] and
read out, AT THE ROBOT'S NODE, the graph-convolved values (A_hat^k X)[p] for k=0..3 (the
simplified-GCN features of Wu et al., 2019), together with a few geometric scalars. A learned
MLP maps these to the predicted remaining shortest-path length s_hat (the urgency). The graph
convolution supplies the obstacle-aware propagation; the history channels make it temporal.

This is the learned predictor whose prediction error delta_pred is an OPERATING POINT on the
delta_pred -> epsilon curve of Theorem T3. No external deep-learning framework is required.
"""
import sys, os
import numpy as np
import networkx as nx
from sklearn.neural_network import MLPRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance, plan_route

HERE = os.path.dirname(os.path.abspath(__file__))
rng_feat = np.random.default_rng(0)


def graph_ops(G):
    """Return node list, index map, and powers [I, A_hat, A_hat^2, A_hat^3]."""
    nodes = list(G.nodes())
    idx = {v: k for k, v in enumerate(nodes)}
    n = len(nodes)
    A = np.zeros((n, n))
    for u, v in G.edges():
        A[idx[u], idx[v]] = 1; A[idx[v], idx[u]] = 1
    A = A + np.eye(n)
    d = A.sum(1)
    Dinv = np.diag(1.0 / np.sqrt(d))
    Ah = Dinv @ A @ Dinv
    deg = np.array([G.degree(v) for v in nodes], float) / 4.0
    P = [np.eye(n), Ah, Ah @ Ah, Ah @ Ah @ Ah]
    return nodes, idx, P, deg


def _manh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def features(G, ops, pos, remaining_subgoals, prev1, prev2, size):
    nodes, idx, P, deg = ops
    n = len(nodes)
    X = np.zeros((n, 5))
    X[idx[pos], 0] = 1.0
    for s in remaining_subgoals:
        if s in idx: X[idx[s], 1] = 1.0
    if prev1 in idx: X[idx[prev1], 2] = 1.0
    if prev2 in idx: X[idx[prev2], 3] = 1.0
    X[:, 4] = deg
    p = idx[pos]
    conv = np.concatenate([(Pk @ X)[p] for Pk in P])          # 4*5 = 20 graph-conv features
    man = [_manh(pos, s) for s in remaining_subgoals] or [0]
    scal = np.array([min(man) / size, sum(man) / (size * 2),
                     len(remaining_subgoals) / 4.0, n / 100.0, deg[p]])
    return np.concatenate([conv, scal])                        # 25-dim


def remaining_subgoals_of(route, subgoals_r, pos_idx):
    """Subgoal nodes still ahead on the route (known to the robot; not the path length)."""
    ahead = set()
    # last route index of each subgoal; remaining if that index > pos_idx
    for g in subgoals_r:
        last = max(k for k, v in enumerate(route) if v == g)
        if last > pos_idx: ahead.add(g)
    return ahead


def build_dataset(n_inst, N=8, beta=10, base=1, snap_every=3):
    """Roll out instances; collect (features -> true remaining length) snapshots."""
    cfg = config_for(N, seed=base, beta=beta)
    Xs, ys = [], []
    for s in range(n_inst):
        G, m = make_instance(cfg, base * 100003 + s)
        ops = graph_ops(G)
        size = cfg.grid_rows
        routes = {r: plan_route(G, m.starts[r], m.subgoals[r]) for r in m.starts}
        rzv = {nd for (_, _, nd) in m.handoffs}
        cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
        pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
        prev1 = {r: pos[r] for r in routes}; prev2 = {r: pos[r] for r in routes}
        tok = {r: (hash((r, 7)) % 1000003) / 1000003 for r in routes}
        t = 0
        while t < cfg.horizon:
            done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
            if all(done.values()): break
            active = [r for r in routes if not done[r]]
            if t % snap_every == 0:
                for r in active:
                    rs = remaining_subgoals_of(routes[r], m.subgoals[r], pos_idx[r])
                    Xs.append(features(G, ops, pos[r], rs, prev1[r], prev2[r], size))
                    ys.append(len(routes[r]) - 1 - pos_idx[r])       # true remaining length
            # oracle advance (order by true remaining length)
            desired = {r: routes[r][pos_idx[r] + 1] for r in active}
            srem = {r: len(routes[r]) - 1 - pos_idx[r] for r in active}
            order = sorted(active, key=lambda r: (-srem[r], tok[r]))
            occ, granted = {}, {}
            for r in order:
                tgt = desired[r]
                if tgt == pos[r]: granted[r] = pos[r]; continue
                if occ.get(tgt, 0) < cap(tgt):
                    granted[r] = tgt; occ[tgt] = occ.get(tgt, 0) + 1
                else: granted[r] = pos[r]
            for r in active:
                if granted[r] != pos[r]:
                    prev2[r] = prev1[r]; prev1[r] = pos[r]
                    pos[r] = granted[r]; pos_idx[r] += 1
            t += 1
    return np.array(Xs), np.array(ys)


def train_gnn(n_train=300, N=8):
    X, y = build_dataset(n_train, N=N)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    model = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu",
                         max_iter=400, early_stopping=True, random_state=0)
    model.fit(Xn, y)
    r2 = model.score(Xn, y)
    return dict(model=model, mu=mu, sd=sd, train_r2=float(r2))


def gnn_urgency_fn(bundle):
    """Return an urgency function urgency_fn(G, ops, pos, remaining, prev1, prev2, size) -> s_hat."""
    model, mu, sd = bundle["model"], bundle["mu"], bundle["sd"]
    def fn(G, ops, pos, remaining, prev1, prev2, size):
        f = (features(G, ops, pos, remaining, prev1, prev2, size) - mu) / sd
        return float(model.predict(f.reshape(1, -1))[0])
    return fn
