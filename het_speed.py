"""
Comment 12 (heterogeneous robot speeds): a realism check in which robots traverse an edge at
different rates. Robot r needs speed[r] rounds per edge (speed in {1,2,3}); while traversing it is
in transit and does not contend. The oracle urgency becomes the remaining TIME to completion
(remaining edges x speed), not the remaining length, and the predictor estimates that urgency with
error delta_pred.

We check that the two guarantees that matter survive a heterogeneous-speed team: consistency (the
per-round equilibrium gap vanishes at delta_pred = 0) and graceful degradation (the gap grows
linearly in delta_pred). We compare a homogeneous team (all speed 1) with a heterogeneous team
(mixed speeds) on the same instances.
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance, plan_route
from t3_experiment import _grant

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12.5, "ytick.labelsize": 12.5})


def rollout(G, cfg, mission, speeds, delta_pred, rng):
    """One instance with per-robot edge-traversal speeds. Measures mean per-round regret, where
    priority = remaining time (remaining edges x speed) and the noisy order perturbs it by
    Gaussian error of scale delta_pred."""
    routes = {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts}
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    tok = {r: (hash((r, 999)) % 10_000_019) / 10_000_019.0 for r in routes}
    pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
    busy = {r: 0 for r in routes}                     # rounds remaining in current traversal
    reg_sum, nr = 0.0, 0
    t = 0
    while t < cfg.horizon * 3:
        done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
        if all(done.values()):
            break
        # tick down transit timers; a robot arriving this round advances its position
        for r in routes:
            if busy[r] > 0:
                busy[r] -= 1
        ready = [r for r in routes if not done[r] and busy[r] == 0]
        if not ready:
            t += 1; continue
        desired = {r: routes[r][pos_idx[r] + 1] for r in ready}
        # priority = remaining TIME to finish (edges remaining x own speed)
        rem_time = {r: (len(routes[r]) - 1 - pos_idx[r]) * speeds[r] for r in ready}
        e = {r: float(rng.normal(0.0, delta_pred)) for r in ready} if delta_pred > 0 else {r: 0.0 for r in ready}
        order_noisy = sorted(ready, key=lambda r: (-(rem_time[r] + e[r]), tok[r]))
        order_oracle = sorted(ready, key=lambda r: (-rem_time[r], tok[r]))
        _, dn = _grant(order_noisy, desired, pos, cap)
        _, do = _grant(order_oracle, desired, pos, cap)
        reg = sum(rem_time[r] for r in dn) - sum(rem_time[r] for r in do)
        reg_sum += max(0.0, reg); nr += 1
        # execute the noisy-order grants: a granted robot starts a traversal lasting speed[r] rounds
        granted, _ = _grant(order_noisy, desired, pos, cap)
        for r in ready:
            if granted[r] != pos[r]:
                pos[r] = granted[r]; pos_idx[r] += 1
                busy[r] = speeds[r] - 1                # already used this round to step onto edge
        t += 1
    return reg_sum / max(1, nr)


def assign_speeds(mission, kind, rng):
    if kind == "homogeneous":
        return {r: 1 for r in mission.starts}
    return {r: int(rng.integers(1, 4)) for r in mission.starts}   # {1,2,3}


def run_sweep(kind, deltas, n_inst=150, N=8, base=5):
    cfg = config_for(N, seed=base, beta=10)
    insts = [make_instance(cfg, base * 100003 + s) for s in range(n_inst)]
    out = {}
    for dp in deltas:
        reg = []
        for s, (G, m) in enumerate(insts):
            rng = np.random.default_rng(2024 + s)
            speeds = assign_speeds(m, kind, np.random.default_rng(55 + s))
            reg.append(rollout(G, cfg, m, speeds, dp, rng))
        reg = np.array(reg)
        out[dp] = dict(eps=float(reg.mean()),
                       ci=float(1.96 * reg.std(ddof=1) / np.sqrt(len(reg))))
    return out


def main(n_inst=150, N=8):
    deltas = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    res = {}
    for kind in ["homogeneous", "heterogeneous"]:
        res[kind] = run_sweep(kind, deltas, n_inst=n_inst, N=N)
        xs = np.array(deltas); ys = np.array([res[kind][d]["eps"] for d in deltas])
        m = xs >= 0.5
        slope = float(np.polyfit(xs[m], ys[m], 1)[0])
        print(f"{kind:14s}: eps(0)={res[kind][0.0]['eps']:.4f}  rising-slope={slope:.3f}")
        res[kind]["_slope"] = slope
    json.dump(res, open(os.path.join(HERE, "het_speed_results.json"), "w"), indent=2, default=str)

    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    style = {"homogeneous": ("o-", "#2b6cb0"), "heterogeneous": ("s-", "#c53030")}
    for kind in ["homogeneous", "heterogeneous"]:
        ys = [res[kind][d]["eps"] for d in deltas]; ci = [res[kind][d]["ci"] for d in deltas]
        mk, c = style[kind]
        lbl = "homogeneous (all speed 1)" if kind == "homogeneous" else "heterogeneous (speeds 1--3)"
        ax.errorbar(deltas, ys, yerr=ci, fmt=mk, color=c, lw=2, ms=6, capsize=3, label=lbl)
    ax.set_xlabel(r"prediction error  $\delta_{pred}$  (slots)")
    ax.set_ylabel(r"per-round equilibrium gap  $\epsilon$")
    ax.set_title("Consistency and $O(L\\,\\delta_{pred})$ degradation under heterogeneous speeds")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.savefig(os.path.join(HERE, "fig_het_speed.png"), dpi=300, bbox_inches="tight", facecolor="white")
    print("saved fig_het_speed.png")


if __name__ == "__main__":
    main()
