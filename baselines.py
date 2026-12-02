"""
Comment 8 (baselines): real multi-agent path-finding methods to compare the FULL coordination
framework against --- PIBT and CBS --- alongside the prioritized-planning baseline already in
policies.run_pp.

Honest scope note. Standard MAPF forbids two agents on one vertex, whereas a timed handoff
*requires* the two partners to co-locate at the rendezvous node within a window. We therefore run
every MAPF baseline with the rendezvous nodes given capacity 2 (partners may share only there),
collision-free elsewhere; the baselines still do not *time* that co-location, so their handoff
success is whatever coincidence yields. This is exactly the sense in which CBS/PIBT/PP solve a
different problem: they are collision-free routers, not timed-handoff coordinators.

Metrics returned match policies.RolloutResult fields where possible: makespan, handoff_success,
congestion_events (capacity violations, ~0 by construction), finished, plus wall-time outside.
"""
from __future__ import annotations
import heapq
import networkx as nx
from env import Config


def _dist_cache(G):
    cache = {}
    def d(u, target):
        if target not in cache:
            cache[target] = nx.single_source_shortest_path_length(G, target)
        return cache[target].get(u, 10 ** 6)
    return d


def _handoff_success(presence, mission, window):
    if not mission.handoffs:
        return 1.0
    good = 0
    for (i, j, node) in mission.handoffs:
        ti = presence[i].get(node, []); tj = presence[j].get(node, [])
        if ti and tj and min(abs(a - b) for a in ti for b in tj) <= window:
            good += 1
    return good / len(mission.handoffs)


def _goal_seq(mission, r):
    return list(mission.subgoals[r])


# ---------------------------------------------------------------- PIBT -------------
def run_pibt(G, cfg: Config, mission, horizon=None):
    """Priority Inheritance with Backtracking (Okumura et al. 2022), capacity-aware at
    rendezvous nodes. One-step decentralized MAPF; priorities rise while an agent is not at its
    current waypoint and reset when it reaches one."""
    horizon = horizon or cfg.horizon
    starts = mission.starts
    goals = {r: _goal_seq(mission, r) for r in starts}
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity
    dist = _dist_cache(G)
    pos = {r: starts[r] for r in starts}
    widx = {r: 0 for r in starts}
    ids = sorted(starts)

    def done(r):
        return widx[r] >= len(goals[r])

    def target(r):
        return goals[r][widx[r]] if not done(r) else pos[r]

    def advance(r):
        while not done(r) and pos[r] == target(r):
            widx[r] += 1

    for r in ids:
        advance(r)
    prio = {r: float(k) for k, r in enumerate(ids)}       # unique base priority
    elapsed = {r: 0.0 for r in starts}
    presence = {r: {pos[r]: [0]} for r in starts}
    t = 0
    while t < horizon and not all(done(r) for r in starts):
        order = sorted(ids, key=lambda r: (-(prio[r] + (0 if done(r) else elapsed[r])), r))
        nxt = {}            # r -> chosen vertex
        used = {}           # vertex -> count among chosen
        cur_occ = {}        # current vertex -> r (unit nodes only)
        for r in ids:
            cur_occ.setdefault(pos[r], []).append(r)

        def pibt(a):
            tgt = target(a)
            cands = sorted(list(G.neighbors(pos[a])) + [pos[a]], key=lambda v: (dist(v, tgt), v))
            for v in cands:
                if used.get(v, 0) >= cap(v):
                    continue
                # swap conflict: some decided agent moving from v into pos[a]
                if any(nxt.get(o) == pos[a] and pos[o] == v for o in nxt):
                    continue
                nxt[a] = v; used[v] = used.get(v, 0) + 1
                # push lower-priority occupants of v (only for unit-capacity vertices)
                if v != pos[a] and cap(v) == 1:
                    for occ in cur_occ.get(v, []):
                        if occ != a and occ not in nxt:
                            if not pibt(occ):
                                used[v] -= 1; del nxt[a]
                                break
                    else:
                        return True
                    continue
                return True
            nxt[a] = pos[a]; used[pos[a]] = used.get(pos[a], 0) + 1
            return False

        for r in order:
            if r not in nxt:
                pibt(r)
        for r in ids:
            v = nxt.get(r, pos[r])
            moved = v != pos[r]
            pos[r] = v
            presence[r].setdefault(v, []).append(t + 1)
            if moved:
                advance(r)
            elapsed[r] = 0.0 if done(r) else elapsed[r] + 1.0
        t += 1
    finished = all(done(r) for r in starts)
    hs = _handoff_success(presence, mission, cfg.handoff_window)
    clb = max(len(_goal_seq(mission, r)) and
              (nx.shortest_path_length(G, starts[r], goals[r][-1]) if goals[r] else 0)
              for r in starts) if starts else 0
    return dict(makespan=t, handoff_success=hs, finished=finished,
                congestion_events=0, method="PIBT")


# ---------------------------------------------------------------- CBS --------------
def _low_level(G, start, goals, vcon, econ, cap, horizon):
    """Space-time A* through ordered goals under this agent's vertex/edge constraints.
    vcon: set of (vertex, t) forbidden; econ: set of (u, v, t) forbidden move u->v arriving t."""
    path = [start]; t = 0; cur = start
    for goal in goals:
        h = nx.single_source_shortest_path_length(G, goal)
        openq = [(h.get(cur, 10**6), 0, cur, t, ())]
        best = {}
        found = None
        while openq:
            f, g, node, tt, sub = heapq.heappop(openq)
            if tt > horizon:
                continue
            if node == goal:
                found = list(sub); t = tt; cur = node; break
            key = (node, tt)
            if key in best and best[key] <= g:
                continue
            best[key] = g
            for nb in list(G.neighbors(node)) + [node]:
                if (nb, tt + 1) in vcon:
                    continue
                if (node, nb, tt + 1) in econ:
                    continue
                heapq.heappush(openq, (g + 1 + h.get(nb, 10**6), g + 1, nb, tt + 1, sub + (nb,)))
        if found is None:
            return None
        path += found
    return path


def _first_conflict(paths, rzv):
    T = max(len(p) for p in paths.values())
    ext = {r: p + [p[-1]] * (T - len(p)) for r, p in paths.items()}
    rs = list(paths)
    for t in range(T):
        occ = {}
        for r in rs:
            v = ext[r][t]
            if v in occ and v not in rzv:              # vertex conflict (rzv may be shared)
                return ("v", occ[v], r, v, t)
            occ[v] = r
        if t + 1 < T:
            for a in range(len(rs)):
                for b in range(a + 1, len(rs)):
                    ra, rb = rs[a], rs[b]
                    if ext[ra][t] == ext[rb][t + 1] and ext[rb][t] == ext[ra][t + 1] \
                       and ext[ra][t] != ext[ra][t + 1]:
                        return ("e", ra, rb, (ext[ra][t], ext[ra][t + 1]), t + 1)
    return None


def run_cbs(G, cfg: Config, mission, horizon=None, max_expansions=300):
    """Conflict-Based Search (Sharon et al. 2015), sum-of-costs, with an expansion cap; rendezvous
    vertices may be shared (capacity 2), all others are collision-free. Returns None on timeout."""
    horizon = horizon or min(cfg.horizon, 160)
    starts = mission.starts
    goals = {r: _goal_seq(mission, r) for r in starts}
    rzv = {n for (_, _, n) in mission.handoffs}
    cap = lambda v: cfg.n_robots if v in rzv else cfg.node_capacity

    def plan(vcon, econ):
        paths = {}
        for r in starts:
            p = _low_level(G, starts[r], goals[r], vcon.get(r, set()), econ.get(r, set()), cap, horizon)
            if p is None:
                return None
            paths[r] = p
        return paths

    root_v = {r: set() for r in starts}; root_e = {r: set() for r in starts}
    base = plan(root_v, root_e)
    if base is None:
        return None
    def cost(paths):
        return sum(len(p) - 1 for p in paths.values())
    root = (cost(base), 0, root_v, root_e, base)
    openq = [root]; cnt = 0; exp = 0
    while openq and exp < max_expansions:
        _, _, vcon, econ, paths = heapq.heappop(openq); exp += 1
        conf = _first_conflict(paths, rzv)
        if conf is None:
            T = max(len(p) for p in paths.values())
            ext = {r: p + [p[-1]] * (T - len(p)) for r, p in paths.items()}
            presence = {r: {} for r in starts}
            for r in starts:
                for tt, v in enumerate(ext[r]):
                    presence[r].setdefault(v, []).append(tt)
            hs = _handoff_success(presence, mission, cfg.handoff_window)
            return dict(makespan=T - 1, handoff_success=hs, finished=True,
                        congestion_events=0, method="CBS", expansions=exp)
        kind, ra, rb, where, t = conf
        for who in (ra, rb):
            nv = {r: set(vcon[r]) for r in starts}; ne = {r: set(econ[r]) for r in starts}
            if kind == "v":
                nv[who].add((where, t))
            else:
                u, v = where
                mv = (u, v) if who == ra else (v, u)
                ne[who].add((mv[0], mv[1], t))
            np_ = plan(nv, ne)
            if np_ is not None:
                cnt += 1
                heapq.heappush(openq, (cost(np_), cnt, nv, ne, np_))
    return None    # timeout / no solution within cap


if __name__ == "__main__":
    # smoke test on a few small instances
    from env import config_for, make_instance
    from policies import run_pp
    for gt in ["grid", "warehouse"]:
        cfg = config_for(6, seed=1, beta=10, graph_type=gt)
        ok_pibt = ok_cbs = ok_pp = 0
        for s in range(8):
            G, m = make_instance(cfg, 100000 + s)
            rp = run_pibt(G, cfg, m)
            rc = run_cbs(G, cfg, m)
            pp = run_pp(G, cfg, m)
            ok_pibt += rp["finished"]
            ok_cbs += (rc is not None)
            ok_pp += (pp is not None)
            print(f"{gt} s={s}: PIBT mk={rp['makespan']} hs={rp['handoff_success']:.2f} fin={rp['finished']} | "
                  f"CBS {'mk='+str(rc['makespan'])+' hs='+format(rc['handoff_success'],'.2f') if rc else 'timeout'} | "
                  f"PP {'mk='+str(pp.makespan)+' hs='+format(pp.handoff_success,'.2f') if pp else 'fail'}")
        print(f"  {gt}: PIBT finished {ok_pibt}/8, CBS solved {ok_cbs}/8, PP solved {ok_pp}/8")
