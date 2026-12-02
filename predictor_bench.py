"""
Comment 6 (predictor): benchmark the arrival-time predictor against simpler alternatives and
report full regression metrics, so the contribution of the graph convolution and the temporal
history is isolated honestly.

Models (all torch-free, reproducible on a standard scientific-Python stack):
  * Manhattan   -- geometric heuristic, no learning (ordered Manhattan distance through subgoals)
  * Ridge       -- linear regression on the full feature vector
  * MLP-geom    -- MLP on the 5 geometric scalars only (no graph structure)
  * SGC (ours)  -- MLP on graph-convolution + geometric features, with the 2-step history
  * SGC-no-temp -- ours with the history channels removed (temporal ablation)

Note on GCN/GAT. A full GCN/GAT needs a deep-learning framework, which we deliberately avoid for
a reproducible, dependency-light release. The SGC features ARE the linearised GCN of Wu et al.
(2019), which that paper shows matches GCN accuracy on node tasks; the MLP-geom vs SGC gap is
exactly the contribution of graph convolution, and SGC vs SGC-no-temp is the contribution of
temporal history.

Train and test instances are drawn from disjoint seed bases (no leakage). We report MAE, RMSE,
the maximum absolute error (= the theoretical delta_pred), R^2, parameter count, and per-sample
inference time.
"""
import os, sys, json, time
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance, plan_route
from gnn_predictor import graph_ops, features, remaining_subgoals_of, _manh

HERE = os.path.dirname(os.path.abspath(__file__))


def ordered_remaining(route, subgoals_r, pos_idx):
    """Remaining subgoals in route order (ahead of the current index)."""
    out = []
    for g in subgoals_r:
        last = max(k for k, v in enumerate(route) if v == g)
        if last > pos_idx:
            out.append((last, g))
    return [g for _, g in sorted(out)]


def ordered_manhattan(pos, rem_ordered):
    est, cur = 0.0, pos
    for g in rem_ordered:
        est += _manh(cur, g); cur = g
    return est


def build(n_inst, N=8, base=1, snap_every=3, graph_type="grid"):
    cfg = config_for(N, seed=base, beta=10, graph_type=graph_type)
    Xf, Xnt, Man, y = [], [], [], []
    for s in range(n_inst):
        G, m = make_instance(cfg, base * 100003 + s)
        ops = graph_ops(G); size = cfg.grid_rows
        routes = {r: plan_route(G, m.starts[r], m.subgoals[r]) for r in m.starts}
        rzv = {nd for (_, _, nd) in m.handoffs}
        cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
        pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
        prev1 = {r: pos[r] for r in routes}; prev2 = {r: pos[r] for r in routes}
        tok = {r: (hash((r, 7)) % 1000003) / 1000003 for r in routes}
        t = 0
        while t < cfg.horizon:
            done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
            if all(done.values()):
                break
            active = [r for r in routes if not done[r]]
            if t % snap_every == 0:
                for r in active:
                    rs = remaining_subgoals_of(routes[r], m.subgoals[r], pos_idx[r])
                    rem_ord = ordered_remaining(routes[r], m.subgoals[r], pos_idx[r])
                    Xf.append(features(G, ops, pos[r], rs, prev1[r], prev2[r], size))
                    Xnt.append(features(G, ops, pos[r], rs, pos[r], pos[r], size))  # history off
                    Man.append(ordered_manhattan(pos[r], rem_ord))
                    y.append(len(routes[r]) - 1 - pos_idx[r])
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
            for r in active:
                if granted[r] != pos[r]:
                    prev2[r] = prev1[r]; prev1[r] = pos[r]
                    pos[r] = granted[r]; pos_idx[r] += 1
            t += 1
    return np.array(Xf), np.array(Xnt), np.array(Man), np.array(y)


def metrics(pred, y, params, infer_ms):
    e = pred - y
    ss_res = float(np.sum(e ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                maxE=float(np.max(np.abs(e))), R2=float(1 - ss_res / ss_tot),
                params=int(params), infer_us_per_sample=float(infer_ms * 1000.0 / len(y)))


def mlp_params(m):
    return int(sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_))


def main(n_train=400, n_test=160, N=8, graph_type="grid"):
    Xf, Xnt, Man, y = build(n_train, N=N, base=1, graph_type=graph_type)
    XfT, XntT, ManT, yT = build(n_test, N=N, base=777, graph_type=graph_type)   # disjoint base -> no leakage
    Xg, XgT = Xf[:, -5:], XfT[:, -5:]                      # geometric scalars only
    print(f"train samples={len(y)}  test samples={len(yT)}")

    res = {}
    # Manhattan heuristic (no training) -- linear-rescale to remaining length via train least squares scale
    sc = float(np.dot(Man, y) / np.dot(Man, Man))
    t0 = time.perf_counter(); pm = sc * ManT; infer = (time.perf_counter() - t0) * 1000
    res["Manhattan"] = metrics(pm, yT, 1, infer)

    def fit_and_eval(name, Xtr, Xte, model):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        model.fit((Xtr - mu) / sd, y)
        t0 = time.perf_counter(); p = model.predict((Xte - mu) / sd); infer = (time.perf_counter() - t0) * 1000
        pr = mlp_params(model) if isinstance(model, MLPRegressor) else int(Xtr.shape[1] + 1)
        res[name] = metrics(p, yT, pr, infer)

    fit_and_eval("Ridge-full", Xf, XfT, Ridge(alpha=1.0))
    fit_and_eval("MLP-geom", Xg, XgT, MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=400, early_stopping=True, random_state=0))
    fit_and_eval("SGC-no-temporal", Xnt, XntT, MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=400, early_stopping=True, random_state=0))
    fit_and_eval("SGC (ours)", Xf, XfT, MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=400, early_stopping=True, random_state=0))

    order = ["Manhattan", "Ridge-full", "MLP-geom", "SGC-no-temporal", "SGC (ours)"]
    print(f"\n{'model':16s} {'MAE':>6} {'RMSE':>6} {'maxE':>6} {'R2':>6} {'params':>7} {'us/smpl':>8}")
    for k in order:
        m = res[k]
        print(f"{k:16s} {m['MAE']:6.3f} {m['RMSE']:6.3f} {m['maxE']:6.2f} {m['R2']:6.3f} "
              f"{m['params']:7d} {m['infer_us_per_sample']:8.2f}")
    json.dump({"order": order, "results": res, "n_train": int(len(y)), "n_test": int(len(yT))},
              open(os.path.join(HERE, "predictor_bench_results.json"), "w"), indent=2)

    # ---- figure: MAE (with maxE marker) and R^2 per model ----
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    x = np.arange(len(order)); col = "#2b6cb0"
    mae = [res[k]["MAE"] for k in order]; mx = [res[k]["maxE"] for k in order]
    ax[0].bar(x, mae, 0.6, color=col, label="MAE (mean $|e|$)")
    ax[0].plot(x, mx, "D", color="#c53030", ms=8, label=r"max $|e|$ ($\delta_{pred}$)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(order, rotation=18, ha="right")
    ax[0].set_ylabel("prediction error (slots)")
    ax[0].set_title("(a) mean vs max absolute error by model")
    ax[0].grid(alpha=0.25, axis="y"); ax[0].legend(frameon=False)
    ax[1].bar(x, [res[k]["R2"] for k in order], 0.6, color="#2f855a")
    ax[1].set_xticks(x); ax[1].set_xticklabels(order, rotation=18, ha="right")
    ax[1].set_ylabel(r"$R^2$ on held-out instances"); ax[1].set_ylim(0, 1)
    ax[1].set_title("(b) goodness of fit ($R^2$)")
    ax[1].grid(alpha=0.25, axis="y")
    fig.suptitle("Predictor benchmark on disjoint test instances (grid, $N=8$)", fontsize=13)
    fig.savefig(os.path.join(HERE, "fig_predictor_bench.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_predictor_bench.png")


if __name__ == "__main__":
    main()
