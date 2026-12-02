"""policies.py -- coordination policies: Independent, Static, Prioritized Planning, Equilibrium."""
from __future__ import annotations
import hashlib, heapq
from dataclasses import dataclass, field
import numpy as np
from env import Config, plan_route

@dataclass
class RolloutResult:
    makespan: int
    congestion_events: int
    congestion_delay: int
    handoff_success: float
    path_length: int
    finished_all: bool
    clb: int                      # congestion-free makespan lower bound = max route length
    handoff_wait: int = 0         # total slots spent waiting at rendezvous nodes
    trace: dict = field(default_factory=dict)

# ----------------------------------------------------------------------------- helpers
def _h64(x) -> int:
    return int.from_bytes(hashlib.sha256(str(x).encode()).digest()[:8], "big")

def commit_reveal_seed(active, rng) -> int:
    sigma = 0
    for _ in active:
        rho = int(rng.integers(0, 2**62))
        sigma ^= _h64(rho)
    return sigma

def _handoff_success(presence, mission, window):
    good = 0
    for (i, j, node) in mission.handoffs:
        ti, tj = presence[i].get(node, []), presence[j].get(node, [])
        if ti and tj and min(abs(a - b) for a in ti for b in tj) <= window:
            good += 1
    return good / len(mission.handoffs) if mission.handoffs else 1.0

# ----------------------------------------------------------------------------- baselines
def independent_priority(state, t):
    rs = sorted(state["pos"].keys()); k = t % len(rs)
    return rs[k:] + rs[:k]

def static_priority(state, t):
    rem = {r: len(state["routes"][r]) - 1 - state["pos_idx"][r] for r in state["pos"]}
    return sorted(rem, key=lambda r: -rem[r])          # ties: robot index (stable sort)

def simulate_baseline(G, cfg, mission, priority_fn, record=False):
    routes = {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts}
    rzv = {node for (_, _, node) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
    delay = {r: 0 for r in routes}
    presence = {r: {} for r in routes}
    for r in routes: presence[r].setdefault(pos[r], []).append(0)
    events = 0; t = 0
    hist = {r: [pos[r]] for r in routes}; ev_list = []
    while t < cfg.horizon:
        done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
        if all(done.values()): break
        active = [r for r in routes if not done[r]]
        desired = {r: routes[r][pos_idx[r] + 1] for r in active}
        state = {"pos": {r: pos[r] for r in active}, "routes": routes, "pos_idx": pos_idx, "done": done, "desired": desired}
        order = priority_fn(state, t)
        load = {}
        for r in order: load[desired[r]] = load.get(desired[r], 0) + 1
        for v, l in load.items():
            if l > cap(v): events += 1; ev_list.append((t, v))
        granted, occ = {}, {}
        for r in order:
            tgt = desired[r]
            if tgt == pos[r]:
                granted[r] = pos[r]; occ[tgt] = occ.get(tgt, 0) + 1; continue
            cap_ok = occ.get(tgt, 0) < cap(tgt)
            swap = any(granted.get(o) == pos[r] and pos[o] == tgt for o in granted)
            if cap_ok and not swap:
                granted[r] = tgt; occ[tgt] = occ.get(tgt, 0) + 1
            else:
                granted[r] = pos[r]; delay[r] += 1
        for r in routes:
            if r in active and granted[r] != pos[r]:
                pos[r] = granted[r]; pos_idx[r] += 1
            presence[r].setdefault(pos[r], []).append(t + 1)
            hist[r].append(pos[r])
        t += 1
    finished = all(pos_idx[r] >= len(routes[r]) - 1 for r in routes)
    res = RolloutResult(t, events, sum(delay.values()), _handoff_success(presence, mission, cfg.handoff_window),
                        sum(pos_idx.values()), finished, max(len(routes[r]) - 1 for r in routes))
    res.trace = {"per_robot_delay": dict(delay),
                 "finish": {r: max([k for k, v in enumerate(hist[r]) if k == 0 or v != hist[r][k-1]] or [0]) for r in routes}}
    if record: res.trace.update({"hist": hist, "events": ev_list, "routes": routes})
    return res

# ----------------------------------------------------------------------------- equilibrium coordinator
@dataclass
class Opts:
    use_seed: bool = True        # commit-reveal seed (else a fixed public seed)
    use_token: bool = True       # token tie-break (else robot index)
    use_urgency: bool = True     # urgency escalation
    use_work: bool = True        # remaining-route-length key
    use_rendezvous: bool = True  # rendezvous waiting (slack beta)
    target_slot: bool = True     # agreed target slot rule (else: wait beta after own arrival)
    own_slack: bool = False      # additionally wait beta after own arrival (combined rule)
    eta: float = 0.0             # sub-Gaussian (Gaussian) estimate-error magnitude, in slots
    record: bool = False
    demand: bool = False
    claim: dict = None           # robot -> multiplier on its declared remaining route length
    fixed_rank: dict = None      # robot -> static priority rank (overrides token/work keys)
    routes_override: dict = None # robot -> route, e.g. paths produced by prioritized planning

def simulate_equilibrium(G, cfg: Config, mission, rng, opts: Opts = Opts()) -> RolloutResult:
    routes = (dict(opts.routes_override) if opts.routes_override
              else {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts})
    rzv = {node for (_, _, node) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    N = cfg.n_robots; beta = cfg.max_rendezvous_wait
    pos_idx = {r: 0 for r in routes}; pos = {r: routes[r][0] for r in routes}
    delay = {r: 0 for r in routes}; hwait = {r: 0 for r in routes}
    presence = {r: {} for r in routes}
    for r in routes: presence[r].setdefault(pos[r], []).append(0)
    partner_at = {}
    for (i, j, node) in mission.handoffs: partner_at.setdefault(node, set()).update({i, j})
    # --- rendezvous scheduling from the grounding-oracle arrival estimates (Section 3.2, step 5)
    hand_at = {}                  # node -> list of (i, j)
    for (i, j, node) in mission.handoffs: hand_at.setdefault(node, []).append((i, j))
    visit = {}                    # (robot, node) -> planned visit index (last occurrence on the route)
    for r in routes:
        for k, v in enumerate(routes[r]):
            if v in rzv: visit[(r, v)] = k
    est = {}                      # (robot, node) -> estimated arrival slot = planned index + error
    for (r, v), k in visit.items():
        noise = float(rng.normal(0.0, opts.eta)) if opts.eta > 0 else 0.0
        est[(r, v)] = k + noise
    target = {}                   # node -> agreed target slot = max of partners' estimates
    for (i, j, node) in mission.handoffs:
        target[node] = max(target.get(node, -1e9), est[(i, node)], est[(j, node)])
    arrived_at = {}               # (robot, node) -> realised arrival slot at the planned visit
    events = 0; t = 0; sigma_fixed = 0
    hist = {r: [pos[r]] for r in routes}; ev_list = []; defer_list = []
    demand_counts = {}            # node -> total requests (for demand-model check)
    slots_counted = 0
    while t < cfg.horizon:
        done = {r: pos_idx[r] >= len(routes[r]) - 1 for r in routes}
        if all(done.values()): break
        active = [r for r in routes if not done[r]]
        sigma = commit_reveal_seed(active, rng) if opts.use_seed else sigma_fixed
        desired = {}
        for r in routes:
            if done[r]: desired[r] = pos[r]; continue
            if opts.use_rendezvous and pos[r] in partner_at and visit.get((r, pos[r])) == pos_idx[r]:
                partners = partner_at[pos[r]] - {r}
                here = any(pos[p] == pos[r] for p in partners)
                if not here:
                    if opts.target_slot:
                        leave = target[pos[r]] + beta
                        if opts.own_slack: leave = max(leave, arrived_at.get((r, pos[r]), t) + beta)
                        if t < leave:
                            hwait[r] += 1; desired[r] = pos[r]; continue
                    else:
                        if hwait[r] < beta:   # legacy rule
                            hwait[r] += 1; desired[r] = pos[r]; continue
            desired[r] = routes[r][pos_idx[r] + 1]
        def urgency(r):
            tgt = desired[r]
            if opts.use_urgency and tgt in partner_at:
                partners = partner_at[tgt] - {r}
                return 2 if any(pos[p] == tgt for p in partners) else 1
            return 0
        token = {r: (_h64(sigma ^ _h64(r)) if opts.use_token else r) for r in active}
        remaining = {r: ((len(routes[r]) - 1 - pos_idx[r]) * (opts.claim.get(r, 1.0) if opts.claim else 1.0))
                        if opts.use_work else 0 for r in active}
        if opts.fixed_rank is not None:
            order = sorted(active, key=lambda r: (-urgency(r), opts.fixed_rank[r]))
        else:
            order = sorted(active, key=lambda r: (-urgency(r), -remaining[r], token[r]))
        load = {}
        for r in order: load[desired[r]] = load.get(desired[r], 0) + 1
        if opts.demand:
            slots_counted += 1
            for r in active:
                if desired[r] != pos[r]: demand_counts[desired[r]] = demand_counts.get(desired[r], 0) + 1
        for v, l in load.items():
            if l > cap(v): events += 1; ev_list.append((t, v))
        proceed, occ = set(), {}
        for r in order:
            tgt = desired[r]
            if tgt == pos[r]:
                proceed.add(r); occ[tgt] = occ.get(tgt, 0) + 1; continue
            if occ.get(tgt, 0) < cap(tgt):
                proceed.add(r); occ[tgt] = occ.get(tgt, 0) + 1
            else:
                defer_list.append((t, r, tgt))
        granted = {}
        for r in routes:
            if r in proceed and desired[r] != pos[r]:
                swap = any(granted.get(o) == pos[r] and pos[o] == desired[r] for o in granted)
                if swap: granted[r] = pos[r]; delay[r] += 1
                else: granted[r] = desired[r]
            else:
                granted[r] = pos[r]
                if not done[r] and desired[r] != pos[r]: delay[r] += 1
        for r in routes:
            if granted[r] != pos[r]:
                pos[r] = granted[r]; pos_idx[r] += 1
                if pos[r] in rzv and visit.get((r, pos[r])) == pos_idx[r]: arrived_at[(r, pos[r])] = t + 1
            presence[r].setdefault(pos[r], []).append(t + 1)
            hist[r].append(pos[r])
        t += 1
    finished = all(pos_idx[r] >= len(routes[r]) - 1 for r in routes)
    res = RolloutResult(t, events, sum(delay.values()), _handoff_success(presence, mission, cfg.handoff_window),
                        sum(pos_idx.values()), finished, max(len(routes[r]) - 1 for r in routes),
                        handoff_wait=sum(hwait.values()))
    res.trace["per_robot_delay"] = dict(delay)
    res.trace["finish"] = {r: max([k for k, v in enumerate(hist[r]) if k == 0 or v != hist[r][k-1]] or [0]) for r in routes}
    if opts.record:
        res.trace = {"hist": hist, "events": ev_list, "defers": defer_list, "routes": routes,
                     "target": target, "arrived": arrived_at, "visit": visit}
    if opts.demand:
        res.trace["demand"] = demand_counts; res.trace["slots"] = slots_counted
    return res

# ----------------------------------------------------------------------------- prioritized planning
def _st_astar(G, start, goals, reserved, horizon, cap):
    path = [start]; t = 0; cur = start
    for goal in goals:
        h = lambda n: abs(n[0] - goal[0]) + abs(n[1] - goal[1])
        openq = [(h(cur), 0, cur, t, [])]; seen = set(); found = None
        while openq:
            f, g, node, tt, sub = heapq.heappop(openq)
            if (node, tt) in seen: continue
            seen.add((node, tt))
            if node == goal: found = sub; t = tt; cur = node; break
            if tt >= horizon: continue
            for nb in list(G.neighbors(node)) + [node]:
                if reserved.get((nb, tt + 1), 0) >= cap(nb): continue
                if nb != node and reserved.get((node, tt + 1), 0) > 0 and reserved.get((nb, tt), 0) > 0:
                    continue                       # head-on swap avoidance
                heapq.heappush(openq, (g + 1 + h(nb), g + 1, nb, tt + 1, sub + [nb]))
        if found is None: return None
        path += found
    return path

def run_pp(G, cfg, mission, horizon=120):
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    order = sorted(mission.starts, key=lambda r: -len(mission.subgoals[r]))
    reserved, paths = {}, {}
    for r in order:
        p = _st_astar(G, mission.starts[r], mission.subgoals[r], reserved, horizon, cap)
        if p is None: return None
        paths[r] = p
        for t, n in enumerate(p): reserved[(n, t)] = reserved.get((n, t), 0) + 1
    T = max(len(p) for p in paths.values())
    cong = 0
    for t in range(T):
        load = {}
        for r, p in paths.items():
            if t >= len(p): continue
            n = p[t]; load[n] = load.get(n, 0) + 1
        for n, l in load.items():
            if l > cap(n): cong += 1
    good = 0
    ext = {r: p + [p[-1]] * (T - len(p)) for r, p in paths.items()}   # parked at final node
    for (i, j, n) in mission.handoffs:
        ti = [t for t, x in enumerate(ext[i]) if x == n]
        tj = [t for t, x in enumerate(ext[j]) if x == n]
        if ti and tj and min(abs(a - b) for a in ti for b in tj) <= cfg.handoff_window: good += 1
    hs = good / len(mission.handoffs) if mission.handoffs else 1.0
    routes = {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts}
    return RolloutResult(T - 1, cong, 0, hs, sum(len(p) - 1 for p in paths.values()), True,
                         max(len(routes[r]) - 1 for r in routes))


def run_pp_wait(G, cfg, mission, rng, urgency=False, horizon=120):
    """Prioritized planning [20] plus the agreed-slot rendezvous rule of Algorithm 1 step 5.
    PP supplies the routes and the static priority order; execution, capacity resolution and
    rendezvous waiting are identical to the proposed coordinator, so the only difference from
    it is where the routes and the priority come from."""
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    order = sorted(mission.starts, key=lambda r: -len(mission.subgoals[r]))
    reserved, paths = {}, {}
    for r in order:
        p = _st_astar(G, mission.starts[r], mission.subgoals[r], reserved, horizon, cap)
        if p is None: return None
        paths[r] = p
        for t, n in enumerate(p): reserved[(n, t)] = reserved.get((n, t), 0) + 1
    routes = {}
    for r, p in paths.items():                      # drop PP's own stay-in-place steps
        rt = [p[0]]
        for n in p[1:]:
            if n != rt[-1]: rt.append(n)
        routes[r] = rt
    rank = {r: k for k, r in enumerate(order)}
    return simulate_equilibrium(G, cfg, mission, rng,
                                Opts(use_seed=False, use_token=False, use_urgency=urgency,
                                     use_work=False, use_rendezvous=True, target_slot=True,
                                     fixed_rank=rank, routes_override=routes))


def run_static_wait(G, cfg, mission, rng):
    """Static (LRPT) priority plus the same rendezvous rule, on ordinary shortest-path routes."""
    return simulate_equilibrium(G, cfg, mission, rng,
                                Opts(use_seed=False, use_token=False, use_urgency=False,
                                     use_work=True, use_rendezvous=True, target_slot=True))


def run_reactive(G, cfg, mission, rng):
    """Reactive (event-triggered) rendezvous: a robot that reaches a handoff node waits there for
    up to beta slots after ITS OWN arrival, with no slot agreed in advance. This is the
    coordination-layer abstraction of dialogue-triggered re-coordination as described for
    DeCoNav-style systems: the partners react once one of them is present, rather than
    committing to a common target slot beforehand. It is a mechanism stand-in, not a
    reimplementation of any published system."""
    return simulate_equilibrium(G, cfg, mission, rng,
                                Opts(use_seed=False, use_token=False, use_urgency=True,
                                     use_work=True, use_rendezvous=True, target_slot=False))


# ----------------------------------------------------------------------------- strategic priority claims
def run_with_claims(G, cfg, mission, rng, claim, mode):
    """A robot inflates the private quantity that decides priority.
    mode 'work'  : the (urgency, remaining-work, token) rule of Algorithm 1 - remaining work is claimed.
    mode 'token' : token-only ordering - nothing to claim.
    mode 'static': LRPT baseline - remaining work is claimed.
    claim: robot -> multiplier on its declared remaining route length."""
    routes = {r: plan_route(G, mission.starts[r], mission.subgoals[r]) for r in mission.starts}
    if mode == "static":
        def pf(state, t):
            rem = {r: (len(routes[r]) - 1 - state["pos_idx"][r]) * claim.get(r, 1.0) for r in state["pos"]}
            return sorted(rem, key=lambda r: -rem[r])
        return simulate_baseline(G, cfg, mission, pf)
    o = Opts(use_seed=True, use_token=True, use_urgency=True,
             use_work=(mode == "work"), use_rendezvous=True, target_slot=True)
    o.claim = claim
    return simulate_equilibrium(G, cfg, mission, rng, o)


def run_pp_claims(G, cfg, mission, claim, horizon=120):
    """PP with a strategic subgoal-count claim: PP orders robots by declared subgoal count, so a
    robot that inflates the count is planned earlier and reserves the better space-time path."""
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    order = sorted(mission.starts, key=lambda r: -len(mission.subgoals[r]) * claim.get(r, 1.0))
    reserved, paths = {}, {}
    for r in order:
        p = _st_astar(G, mission.starts[r], mission.subgoals[r], reserved, horizon, cap)
        if p is None: return None
        paths[r] = p
        for t, n in enumerate(p): reserved[(n, t)] = reserved.get((n, t), 0) + 1
    return {r: len(p) - 1 for r, p in paths.items()}
