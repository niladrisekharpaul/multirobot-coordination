"""
T3 validation: the per-round equilibrium gap epsilon scales as O(L * delta_pred).

The priority order in the proposed coordinator is a function of each robot's urgency
(its arrival/remaining-time estimate). With a learned predictor that estimate carries an
error e_r; we model it as e_r ~ N(0, delta_pred) in slot units and sweep delta_pred.

For every decision round we compute, on the SAME state, the allocation under
  - the NOISY order  (sort by  s_r + e_r), the policy actually run, and
  - the ORACLE order (sort by  s_r),       the true-urgency recommendation,
where s_r = remaining route length (LRPT urgency; larger = more urgent). The per-round
regret is  rho = sum_r s_r * [deferred_noisy_r] - sum_r s_r * [deferred_oracle_r] >= 0,
the extra priority-weighted deferral caused by ordering on the noisy estimate. This is
exactly the quantity Theorem T3 bounds by 2*L*delta_pred. We also report the end-to-end
makespan excess of the noisy run over the oracle run.

Reuses env.py (graphs, missions, shortest-path routes); the per-round allocation
faithfully reproduces the capacity/defer semantics of policies.simulate_equilibrium.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env import config_for, make_instance, plan_route

HERE = os.path.dirname(os.path.abspath(__file__))


def _token(r, salt=12345):
    return (hash((r, salt)) % 10_000_019) / 10_000_019.0  # deterministic per-robot tiebreak


def _grant(order, desired, pos, cap):
    """Top-of-order robots get their desired move until the node capacity binds; rest defer.
    Returns the set of ACTIVE robots that are deferred (wanted to move but could not)."""
    occ, deferred, granted = {}, set(), {}
    for r in order:
        tgt = desired[r]
        if tgt == pos[r]:
            granted[r] = pos[r]
            continue
        if occ.get(tgt, 0) < cap(tgt):
            # head-on swap avoidance (as in policies.simulate_equilibrium)
            swap = any(granted.get(o) == pos[r] and pos[o] == tgt for o in granted)
            if swap:
                granted[r] = pos[r]; deferred.add(r)
            else:
                granted[r] = tgt; occ[tgt] = occ.get(tgt, 0) + 1
        else:
            granted[r] = pos[r]; deferred.add(r)
    return granted, deferred


def rollout(G, cfg, mission, delta_pred, rng, measure=True):
    """Run the coordinator with a NOISY priority estimate; optionally measure per-round regret.
    Returns (makespan, mean_round_regret, n_binding_rounds)."""
    routes = {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts}
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    pos_idx = {r: 0 for r in routes}
    pos = {r: routes[r][0] for r in routes}
    tok = {r: _token(r) for r in routes}
    regret_sum, binding = 0.0, 0
    t = 0
    while t < cfg.horizon:
        done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
        if all(done.values()):
            break
        active = [r for r in routes if not done[r]]
        desired = {r: routes[r][pos_idx[r] + 1] for r in active}
        # true urgency s_r = remaining route length (LRPT); higher = more urgent -> earlier
        s = {r: len(routes[r]) - 1 - pos_idx[r] for r in active}
        e = {r: float(rng.normal(0.0, delta_pred)) if delta_pred > 0 else 0.0 for r in active}
        order_noisy  = sorted(active, key=lambda r: (-(s[r] + e[r]), tok[r]))
        order_oracle = sorted(active, key=lambda r: (-s[r], tok[r]))

        if measure:
            # counterfactual on the SAME state: who defers under each order
            _, def_noisy  = _grant(order_noisy,  desired, pos, cap)
            _, def_oracle = _grant(order_oracle, desired, pos, cap)
            if def_noisy or def_oracle:
                binding += 1
            rho = sum(s[r] for r in def_noisy) - sum(s[r] for r in def_oracle)
            regret_sum += max(0.0, rho)   # oracle defers lowest-urgency, so rho >= 0

        # advance the ACTUAL (noisy-order) policy
        granted, _ = _grant(order_noisy, desired, pos, cap)
        for r in active:
            if granted[r] != pos[r]:
                pos[r] = granted[r]; pos_idx[r] += 1
        t += 1
    finished = all(pos_idx[r] >= len(routes[r]) - 1 for r in routes)
    mk = t if finished else cfg.horizon
    nrounds = max(1, t)
    return mk, (regret_sum / nrounds), binding


def run_sweep(deltas, n_inst=400, N=8, beta=10, graph_type="grid", base_seed=1):
    cfg0 = config_for(N, seed=base_seed, beta=beta, graph_type=graph_type)
    # pre-build instances once so every delta sees the SAME missions (paired comparison)
    insts = []
    for s in range(n_inst):
        G, m = make_instance(cfg0, base_seed * 100000 + s)
        insts.append((G, m))
    rows = {}
    for d in deltas:
        reg, mkx = [], []
        for s, (G, m) in enumerate(insts):
            rng_n = np.random.default_rng(777 + s)        # noise stream (same across deltas via same seed)
            mk_noisy, rho, _ = rollout(G, cfg0, m, d, rng_n, measure=True)
            mk_oracle, _, _  = rollout(G, cfg0, m, 0.0, np.random.default_rng(0), measure=False)
            reg.append(rho)
            mkx.append(mk_noisy - mk_oracle)
        reg = np.array(reg); mkx = np.array(mkx)
        ci = 1.96 * reg.std(ddof=1) / np.sqrt(len(reg))
        rows[d] = dict(eps_mean=float(reg.mean()), eps_ci=float(ci),
                       mk_excess=float(mkx.mean()),
                       mk_excess_ci=float(1.96 * mkx.std(ddof=1) / np.sqrt(len(mkx))))
    return rows


if __name__ == "__main__":
    deltas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    R = run_sweep(deltas, n_inst=400, N=8, beta=10)
    print(f"{'delta_pred':>10} {'eps_mean':>10} {'+/-95%CI':>9} {'mk_excess':>10}")
    for d in deltas:
        r = R[d]
        print(f"{d:>10.2f} {r['eps_mean']:>10.4f} {r['eps_ci']:>9.4f} {r['mk_excess']:>10.4f}")
    # linear-regime slope (delta in [0, 1]): epsilon ~ slope * delta  (expected O(L) slope)
    lin = [d for d in deltas if 0 < d <= 1.0]
    sl = np.polyfit(lin, [R[d]['eps_mean'] for d in lin], 1)
    print(f"\nlinear-regime slope (delta<=1): {sl[0]:.4f}  intercept {sl[1]:.4f}")
    json.dump({str(d): R[d] for d in deltas}, open(os.path.join(HERE, "t3_results.json"), "w"), indent=2)
    print("saved t3_results.json")
