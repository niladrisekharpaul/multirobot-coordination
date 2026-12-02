"""
Comment 6, honest "where does learning help" experiment.

On open grids the remaining ROUTE LENGTH is almost fully determined by geometry, so a Manhattan
heuristic is near-oracle and a learned predictor adds nothing (see predictor_bench.py). The
learned component earns its place on a DIFFERENT target: the congestion-adjusted remaining TIME to
completion. Under a congested team the actual time a robot still needs exceeds its route length by
the deferrals it will incur, and that excess depends on where the OTHER robots are --- information
a geometric or route-length heuristic is blind to, but a predictor given dynamic inter-robot
density features can learn.

Target: finish_time - t (true remaining rounds under the coordinator, incl. congestion delay).
Models:
  * RouteLen   -- predict remaining route length (congestion-blind; a perfect geometry gives this)
  * Manhattan  -- scaled ordered-Manhattan distance (congestion-blind)
  * MLP-static -- MLP on static graph+geometry features (no view of other robots)
  * SGC+dyn    -- ours: static features PLUS dynamic inter-robot density (Â^k over others' nodes)
Train/test on disjoint seed bases. If SGC+dyn beats the congestion-blind baselines, the learning
advantage is genuine; we report it honestly either way.
"""
import os, sys, json, time
import numpy as np
from sklearn.neural_network import MLPRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance, plan_route
from gnn_predictor import graph_ops, features, remaining_subgoals_of, _manh
from predictor_bench import ordered_remaining, ordered_manhattan, metrics, mlp_params


def rollout_record(G, cfg, mission):
    """Oracle-order coordinator with congestion; record every robot's position each round and its
    finish time."""
    routes = {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts}
    rzv = {nd for (_, _, nd) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
    tok = {r: (hash((r, 7)) % 1000003) / 1000003 for r in routes}
    traj = {r: [pos[r]] for r in routes}
    finish = {r: None for r in routes}
    t = 0
    while t < cfg.horizon:
        done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
        for r in routes:
            if done[r] and finish[r] is None:
                finish[r] = t
        if all(done.values()):
            break
        active = [r for r in routes if not done[r]]
        desired = {r: routes[r][pos_idx[r] + 1] for r in active}
        srem = {r: len(routes[r]) - 1 - pos_idx[r] for r in active}
        order = sorted(active, key=lambda r: (-srem[r], tok[r]))
        occ, granted = {}, {}
        for r in order:
            tgt = desired[r]
            if tgt == pos[r]:
                granted[r] = pos[r]; continue
            if occ.get(tgt, 0) < cap(tgt):
                granted[r] = tgt; occ[tgt] = occ.get(tgt, 0) + 1
            else:
                granted[r] = pos[r]
        for r in routes:
            if r in active and granted[r] != pos[r]:
                pos[r] = granted[r]; pos_idx[r] += 1
            traj[r].append(pos[r])
        t += 1
    for r in routes:
        if finish[r] is None:
            finish[r] = t
    return routes, traj, finish, t


def dense_cfg(side=14, N=45, sg=1, graph_type="warehouse"):
    from env import Config
    return Config(grid_rows=side, grid_cols=side, n_robots=N, subgoals_per_robot=sg,
                  n_handoffs=max(1, N // 6), node_capacity=1, graph_type=graph_type,
                  horizon=400, obstacle_frac=0.12)


def build(n_inst, cfg, base=1, snap_every=3):
    Xstat, Xdyn, RouteLen, Man, y = [], [], [], [], []
    for s in range(n_inst):
        G, m = make_instance(cfg, base * 100003 + s)
        ops = graph_ops(G); nodes, idx, P, deg = ops
        size = cfg.grid_rows
        routes, traj, finish, T = rollout_record(G, cfg, m)
        prev1 = {r: routes[r][0] for r in routes}; prev2 = {r: routes[r][0] for r in routes}
        pos_idx = {r: 0 for r in routes}
        for t in range(T):
            active = [r for r in routes if finish[r] > t and pos_idx[r] < len(routes[r]) - 1]
            if t % snap_every == 0 and active:
                # dynamic density: indicator of OTHER active robots' current nodes, diffused
                Oall = np.zeros(len(nodes))
                for r in active:
                    Oall[idx[traj[r][t]]] += 1.0
                for r in active:
                    p = idx[traj[r][t]]
                    Oo = Oall.copy(); Oo[p] -= 1.0        # exclude self
                    dens = np.array([(Pk @ Oo)[p] for Pk in P])     # 4 density channels
                    rs = remaining_subgoals_of(routes[r], m.subgoals[r], pos_idx[r])
                    rem_ord = ordered_remaining(routes[r], m.subgoals[r], pos_idx[r])
                    fstat = features(G, ops, traj[r][t], rs, prev1[r], prev2[r], size)
                    Xstat.append(fstat)
                    Xdyn.append(np.concatenate([fstat, dens, [len(active) / cfg.n_robots]]))
                    RouteLen.append(len(routes[r]) - 1 - pos_idx[r])
                    Man.append(ordered_manhattan(traj[r][t], rem_ord))
                    y.append(finish[r] - t)                 # true remaining TIME (incl. congestion)
            # advance pos_idx/prev trackers to follow the recorded trajectory
            for r in routes:
                if t + 1 < len(traj[r]) and traj[r][t + 1] != traj[r][t]:
                    prev2[r] = prev1[r]; prev1[r] = traj[r][t]
                    pos_idx[r] += 1
    return (np.array(Xstat), np.array(Xdyn), np.array(RouteLen, float),
            np.array(Man, float), np.array(y, float))


def main(n_train=300, n_test=120, side=14, N=45, graph_type="warehouse"):
    cfg = dense_cfg(side=side, N=N, graph_type=graph_type)
    Xs, Xd, RL, Man, y = build(n_train, cfg, base=1)
    XsT, XdT, RLT, ManT, yT = build(n_test, cfg, base=777)
    print(f"train={len(y)} test={len(yT)}  mean true remaining time={y.mean():.1f}, "
          f"mean route-len remaining={RL.mean():.1f}  (congestion excess={y.mean()-RL.mean():.1f})")
    res = {}

    # congestion-blind baselines
    res["RouteLen"] = metrics(RLT, yT, 1, 0.0)
    scM = float(np.dot(Man, y) / np.dot(Man, Man))
    res["Manhattan"] = metrics(scM * ManT, yT, 1, 0.0)

    def fe(name, Xtr, Xte):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        mdl = MLPRegressor(hidden_layer_sizes=(96, 96), max_iter=600, early_stopping=True, random_state=0)
        mdl.fit((Xtr - mu) / sd, y)
        t0 = time.perf_counter(); p = mdl.predict((Xte - mu) / sd); inf = (time.perf_counter() - t0) * 1000
        res[name] = metrics(p, yT, mlp_params(mdl), inf)

    fe("MLP-static", Xs, XsT)
    fe("SGC+dyn (ours)", Xd, XdT)

    order = ["RouteLen", "Manhattan", "MLP-static", "SGC+dyn (ours)"]
    print(f"\n{'model':18s} {'MAE':>6} {'RMSE':>6} {'maxE':>6} {'R2':>7}")
    for k in order:
        m = res[k]
        print(f"{k:18s} {m['MAE']:6.3f} {m['RMSE']:6.3f} {m['maxE']:6.2f} {m['R2']:7.3f}")
    imp = 100 * (res["Manhattan"]["MAE"] - res["SGC+dyn (ours)"]["MAE"]) / res["Manhattan"]["MAE"]
    print(f"\nSGC+dyn improves MAE over Manhattan by {imp:.1f}%  (graph+dynamic density vs geometry)")
    json.dump({"order": order, "results": res, "graph": graph_type, "N": N,
               "n_train": int(len(y)), "n_test": int(len(yT)),
               "mean_remaining_time": float(y.mean()), "mean_route_len": float(RL.mean())},
              open(os.path.join(os.path.dirname(__file__), "predictor_congestion_results.json"), "w"), indent=2)
    return res


if __name__ == "__main__":
    main()
