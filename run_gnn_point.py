import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance, plan_route
from gnn_predictor import (graph_ops, features, remaining_subgoals_of,
                           train_gnn, gnn_urgency_fn)
from t3_experiment import run_sweep

HERE = os.path.dirname(os.path.abspath(__file__))


def _grant(order, desired, pos, cap):
    occ, granted, deferred = {}, {}, set()
    for r in order:
        tgt = desired[r]
        if tgt == pos[r]: granted[r] = pos[r]; continue
        if occ.get(tgt, 0) < cap(tgt):
            swap = any(granted.get(o) == pos[r] and pos[o] == tgt for o in granted)
            if swap: granted[r] = pos[r]; deferred.add(r)
            else: granted[r] = tgt; occ[tgt] = occ.get(tgt, 0) + 1
        else: granted[r] = pos[r]; deferred.add(r)
    return granted, deferred


def eval_predictor(bundle, kind, n_inst=150, N=8, beta=10, base=9, scale=0.0, seed=321):
    """kind in {'gnn','manhattan','gaussian'}. gaussian uses a per-robot-FIXED error ~N(0,scale)
    (the same persistent-error structure as the learned predictor), so all three are measured on
    one pipeline and are directly comparable. Returns (mean|s_hat-s_true|, mean per-round regret, CIs)."""
    fn = gnn_urgency_fn(bundle) if kind == "gnn" else None
    noise_rng = np.random.default_rng(seed)
    cfg = config_for(N, seed=base, beta=beta)
    errs, regs = [], []
    for s in range(n_inst):
        G, m = make_instance(cfg, base * 100003 + s)
        ops = graph_ops(G); size = cfg.grid_rows
        routes = {r: plan_route(G, m.starts[r], m.subgoals[r]) for r in m.starts}
        rzv = {nd for (_, _, nd) in m.handoffs}
        cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
        pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
        prev1 = {r: pos[r] for r in routes}; prev2 = {r: pos[r] for r in routes}
        tok = {r: (hash((r, 7)) % 1000003) / 1000003 for r in routes}
        e_fixed = {r: (float(noise_rng.normal(0, scale)) if scale > 0 else 0.0) for r in routes}
        inst_err, reg_sum, rounds = [], 0.0, 0
        t = 0
        while t < cfg.horizon:
            done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
            if all(done.values()): break
            active = [r for r in routes if not done[r]]
            desired = {r: routes[r][pos_idx[r] + 1] for r in active}
            s_true = {r: len(routes[r]) - 1 - pos_idx[r] for r in active}
            s_hat = {}
            for r in active:
                rs = remaining_subgoals_of(routes[r], m.subgoals[r], pos_idx[r])
                if kind == "gnn":
                    s_hat[r] = fn(G, ops, pos[r], rs, prev1[r], prev2[r], size)
                elif kind == "manhattan":
                    man = [abs(pos[r][0]-g[0]) + abs(pos[r][1]-g[1]) for g in rs] or [0]
                    s_hat[r] = float(sum(man))
                else:  # gaussian: true urgency + persistent per-robot error
                    s_hat[r] = s_true[r] + e_fixed[r]
                inst_err.append(abs(s_hat[r] - s_true[r]))
            order_pred = sorted(active, key=lambda r: (-s_hat[r], tok[r]))
            order_oracle = sorted(active, key=lambda r: (-s_true[r], tok[r]))
            _, def_p = _grant(order_pred, desired, pos, cap)
            _, def_o = _grant(order_oracle, desired, pos, cap)
            if def_p or def_o: rounds += 1
            reg_sum += max(0.0, sum(s_true[r] for r in def_p) - sum(s_true[r] for r in def_o))
            granted, _ = _grant(order_pred, desired, pos, cap)
            for r in active:
                if granted[r] != pos[r]:
                    prev2[r] = prev1[r]; prev1[r] = pos[r]
                    pos[r] = granted[r]; pos_idx[r] += 1
            t += 1
        errs.append(np.mean(inst_err) if inst_err else 0.0)
        regs.append(reg_sum / max(1, t))
    return float(np.mean(errs)), float(np.mean(regs)), \
           float(1.96*np.std(regs,ddof=1)/np.sqrt(len(regs))), \
           float(1.96*np.std(errs,ddof=1)/np.sqrt(len(errs)))


if __name__ == "__main__":
    print("training SGC-style temporal GNN ...")
    bundle = train_gnn(n_train=350, N=8)
    print(f"  train R^2 = {bundle['train_r2']:.3f}")

    print("evaluating operating points ...")
    g_dp, g_eps, g_eci, g_dci = eval_predictor(bundle, "gnn", n_inst=150)
    m_dp, m_eps, m_eci, m_dci = eval_predictor(bundle, "manhattan", n_inst=150)
    print(f"  GNN       : delta_pred={g_dp:.3f}  epsilon={g_eps:.4f}")
    print(f"  Manhattan : delta_pred={m_dp:.3f}  epsilon={m_eps:.4f}")

    # reference curve: SAME pipeline, persistent per-robot Gaussian error of varying scale
    scales = [0.0,0.3,0.6,1.0,1.5,2.0,2.5,3.0,4.0,5.0]
    d, eps, eci = [], [], []
    for sc in scales:
        dp, ep, ec, _ = eval_predictor(bundle, "gaussian", n_inst=150, scale=sc)
        d.append(dp); eps.append(ep); eci.append(ec)
    d = np.array(d); eps = np.array(eps); eci = np.array(eci)
    print("  reference (persistent-error) curve built:", [f"{x:.2f}" for x in d])

    plt.rcParams.update({"font.size": 12, "figure.dpi": 120})
    fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    ax.fill_between(d, eps-eci, eps+eci, color="#2b6cb0", alpha=0.15)
    ax.plot(d, eps, "o-", color="#2b6cb0", lw=2, ms=4,
            label="persistent Gaussian error (reference curve)")
    ax.errorbar([m_dp],[m_eps], yerr=[m_eci], xerr=[m_dci], fmt="s", color="#dd6b20",
                ms=11, capsize=4, label=f"Manhattan predictor  (δ={m_dp:.2f}, ε={m_eps:.3f})", zorder=5)
    ax.errorbar([g_dp],[g_eps], yerr=[g_eci], xerr=[g_dci], fmt="*", color="#c53030",
                ms=20, capsize=4, label=f"temporal GNN predictor  (δ={g_dp:.2f}, ε={g_eps:.3f})", zorder=6)
    ax.set_xlabel(r"prediction error  $\delta_{pred}$  (slots)")
    ax.set_ylabel(r"per-round equilibrium gap  $\epsilon$")
    ax.set_title("Learned predictor operating point on the T3 curve\n(grid, N=8, 95% CI)")
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(HERE, "fig_GNN_operating_point.png"), dpi=300,
                bbox_inches="tight", facecolor="white")
    print("saved fig_GNN_operating_point.png")

    json.dump(dict(train_r2=bundle["train_r2"],
                   gnn=dict(delta=g_dp, eps=g_eps), manhattan=dict(delta=m_dp, eps=m_eps),
                   curve=[dict(delta=float(a), eps=float(b)) for a, b in zip(d, eps)]),
              open(os.path.join(HERE, "gnn_point_results.json"), "w"), indent=2)
    print("saved gnn_point_results.json")
