"""Extensions for the full report (run after experiments.py):  python3 extensions.py

1. Perturbation bound: for an edit that changes only node i's out-links,
       ||pi_new - pi_old||_1 <= 2 * alpha * pi_old[i] / (1 - alpha)
   (our derivation; Ng, Zheng & Jordan (2001) prove the weaker 2 * pi_old[i] / (1 - alpha)).
2. Crossover network: closed-form pi_X(alpha), pi_Y(alpha) and their crossing point.
3. Full-ranking change: number of node pairs whose order swaps after an edit.
4. Fine alpha grid (0.50, 0.51, ..., 0.99): share of edits that change the top node.
5. Simulation from every starting node with several random seeds.
"""
import csv, itertools, json, os
import numpy as np
from experiments import NETWORKS, ALPHAS, transition, google, stationary, top_set

TOL = 1e-9

def edits(nodes, edges):
    """Every single-link edit between distinct nodes: (label, source node, new edge list)."""
    for s, t in itertools.permutations(nodes, 2):
        if (s, t) in edges: yield f"remove {s}->{t}", s, [e for e in edges if e != (s, t)]
        else:               yield f"add {s}->{t}", s, edges + [(s, t)]

def swapped_pairs(p, q):
    """Pairs (u, v) strictly ordered one way by p and strictly the other way by q."""
    n = len(p); c = 0
    for u in range(n):
        for v in range(u + 1, n):
            a, b = p[u] - p[v], q[u] - q[v]
            if (a > TOL and b < -TOL) or (a < -TOL and b > TOL): c += 1
    return c

def bound_and_swaps():
    rows = []
    for name, (nodes, edges) in NETWORKS.items():
        P = transition(nodes, edges)
        for a in ALPHAS:
            pi = stationary(P, a)
            for lab, s, new in edits(nodes, edges):
                pi2 = stationary(transition(nodes, new), a)
                ch = np.abs(pi2 - pi).sum()
                bd = 2 * a * pi[nodes.index(s)] / (1 - a)
                rows.append(dict(network=name, alpha=a, edit=lab, l1_change=ch, our_bound=bd,
                                 nzj_bound=2 * pi[nodes.index(s)] / (1 - a), ratio=ch / bd,
                                 swapped_pairs=swapped_pairs(pi, pi2), n_pairs=len(nodes) * (len(nodes) - 1) // 2))
    return rows

def crossover_closed_form(a):
    """Leaves 1-4 all receive alpha*pi_X/4 + c; see the report for the derivation."""
    n = 7; c = (1 - a) / n
    piX = c * (1 + 3.5 * a) / (1 - 7 * a * a / 8)
    L = a * piX / 4 + c
    piY = (a * L / 2 + c * (1 + a)) / (1 - a * a)
    return piX, piY, L

def crossover_check():
    nodes, edges = NETWORKS["Crossover"]; P = transition(nodes, edges)
    worst = 0.0
    for a in np.linspace(0.05, 0.99, 95):
        piX, piY, L = crossover_closed_form(a); pi = stationary(P, a)
        worst = max(worst, abs(piX - pi[nodes.index("X")]), abs(piY - pi[nodes.index("Y")]),
                    abs(L - pi[nodes.index("1")]))
    lo, hi = 0.5, 0.99
    for _ in range(80):
        m = (lo + hi) / 2; x, y, _ = crossover_closed_form(m)
        lo, hi = (m, hi) if x > y else (lo, m)
    return dict(max_error_closed_form_vs_solver=worst, crossing_alpha=(lo + hi) / 2)

def fine_grid():
    grid = np.round(np.arange(0.50, 0.995, 0.01), 2)
    out = []
    for name, (nodes, edges) in NETWORKS.items():
        P = transition(nodes, edges)
        for a in grid:
            pi = stationary(P, a); t0 = top_set(pi)
            if len(t0) > 1: continue                   # skip the all-tied cycle
            flips = sum(top_set(stationary(transition(nodes, new), a)) != t0 for _, _, new in edits(nodes, edges))
            total = len(nodes) * (len(nodes) - 1)
            out.append(dict(network=name, alpha=float(a), flips=flips, n_edits=total, top=nodes[next(iter(t0))]))
    return out

def simulations(T=200000, alpha=0.85, seeds=(1, 2, 3)):
    out = []
    for name, (nodes, edges) in NETWORKS.items():
        P = transition(nodes, edges); pi = stationary(P, alpha); n = len(nodes)
        for start in range(n):
            for seed in seeds:
                rng = np.random.default_rng(seed); s = start; cnt = np.zeros(n)
                for _ in range(T):
                    s = rng.choice(n, p=P[s]) if rng.random() < alpha else rng.integers(n); cnt[s] += 1
                out.append(dict(network=name, start=nodes[start], seed=seed, l1_error=np.abs(cnt / T - pi).sum()))
    return out

def write(fname, rows):
    with open(f"results/{fname}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    b = bound_and_swaps(); write("bound_and_swaps.csv", b)
    g = fine_grid(); write("fine_grid_topflips.csv", g)
    s = simulations(); write("simulations.csv", s)
    cx = crossover_check()
    summ = dict(
        bound_holds_all=bool(all(r["l1_change"] <= r["our_bound"] + 1e-12 for r in b)),
        max_ratio=max(r["ratio"] for r in b), median_ratio=float(np.median([r["ratio"] for r in b])),
        n_edits=len(b), crossover=cx,
        sim_max_error=max(r["l1_error"] for r in s), sim_n_runs=len(s))
    json.dump(summ, open("results/extensions_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=1))
