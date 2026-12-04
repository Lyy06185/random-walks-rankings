"""Random walks and network rankings: small-network experiments (Group 30).

For each network and each jump parameter alpha:
  1. settling speed: |lambda_2(G)| and the number of steps until x0 G^t is within 1e-6 of pi
  2. sensitivity: for every single-link edit (add a missing link or remove an existing one),
     the L1 change in pi and whether the top-ranked node changes
  3. distance of pi from the uniform vector (how much the ranking still reflects the links)
Run:  python3 experiments.py      (writes results/*.csv and results/summary.json)
"""
import itertools, json, os
import numpy as np
import networkx as nx

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]
TOL = 1e-9

NETWORKS = {
    "Example": (list("ABCDE"),
                [("A","B"),("A","C"),("B","C"),("C","A"),("D","C"),("D","E"),("E","D")]),
    "Cycle": (list("12345"),
              [("1","2"),("2","3"),("3","4"),("4","5"),("5","1")]),
    "Star": (list("H1234"),
             [("H","1"),("H","2"),("H","3"),("H","4"),("1","H"),("2","H"),("3","H"),("4","H")]),
    "Bridge": (list("123456"),
               [("1","2"),("2","3"),("3","1"),("3","4"),("4","5"),("5","6"),("6","4")]),
    "Dangling": (list("ABCDE"),
                 [("A","B"),("A","C"),("B","C"),("C","A"),("C","D"),("D","E")]),  # E has no out-links
    # Hub X has the most in-links (a star with leaves 1-4); leaf 1 also links into Y,
    # and Y <-> Z is a closed loop that traps the walk in the long run
    "Crossover": (list("1234XYZ"),
                  [("1","X"),("2","X"),("3","X"),("4","X"),("X","1"),("X","2"),("X","3"),("X","4"),
                   ("1","Y"),("Y","Z"),("Z","Y")]),
}

def transition(nodes, edges):
    """Row-stochastic P; a dangling node jumps uniformly (standard PageRank convention)."""
    n = len(nodes); ix = {v: i for i, v in enumerate(nodes)}
    A = np.zeros((n, n))
    for a, b in edges: A[ix[a], ix[b]] = 1
    P = np.zeros((n, n))
    for i in range(n):
        d = A[i].sum()
        P[i] = A[i] / d if d > 0 else 1.0 / n
    return P

def google(P, a):
    n = len(P); return a * P + (1 - a) / n

def stationary(P, a):
    """Solve pi (I - aP) = (1-a)/n 1^T, the linear-system form of pi = pi G."""
    n = len(P)
    return np.linalg.solve((np.eye(n) - a * P).T, np.full(n, (1 - a) / n))

def lambda2(G):
    return sorted(np.abs(np.linalg.eigvals(G)))[-2]

def steps_to_settle(G, pi, eps=1e-6, cap=10000):
    x = np.zeros(len(G)); x[0] = 1.0           # start at the first node
    for t in range(1, cap + 1):
        x = x @ G
        if np.abs(x - pi).sum() < eps: return t
    return None

def top_set(pi):
    return frozenset(np.flatnonzero(pi > pi.max() - TOL))

def run():
    os.makedirs("results", exist_ok=True)
    settle_rows, sens_rows, edit_rows, checks = [], [], [], []
    for name, (nodes, edges) in NETWORKS.items():
        P = transition(nodes, edges)
        Gnx = nx.DiGraph(); Gnx.add_nodes_from(nodes); Gnx.add_edges_from(edges)
        for a in ALPHAS:
            G = google(P, a); pi = stationary(P, a)
            # checks: pi is a probability vector, pi G = pi, agrees with NetworkX, |lambda2| <= alpha
            pr = nx.pagerank(Gnx, alpha=a, tol=1e-13, max_iter=100000)
            nx_err = max(abs(pr[v] - pi[i]) for i, v in enumerate(nodes))
            l2 = lambda2(G)
            checks.append(dict(network=name, alpha=a, sum_pi=pi.sum(), min_pi=pi.min(),
                               fixed_point_err=np.abs(pi @ G - pi).max(), networkx_err=nx_err,
                               lambda2=l2, lambda2_le_alpha=bool(l2 <= a + 1e-12)))
            settle_rows.append(dict(network=name, alpha=a, lambda2=l2, steps=steps_to_settle(G, pi),
                                    dist_from_uniform=np.abs(pi - 1 / len(nodes)).sum(),
                                    pi=" ".join(f"{v}:{p:.4f}" for v, p in zip(nodes, pi)),
                                    top=",".join(nodes[i] for i in sorted(top_set(pi)))))
            # every single-link edit
            changes, flips, unique_top = [], 0, len(top_set(pi)) == 1
            for s, t in itertools.permutations(nodes, 2):
                if (s, t) in edges: new, kind = [e for e in edges if e != (s, t)], "remove"
                else: new, kind = edges + [(s, t)], "add"
                pi2 = stationary(transition(nodes, new), a)
                ch = np.abs(pi2 - pi).sum(); changes.append(ch)
                flip = top_set(pi2) != top_set(pi); flips += flip
                edit_rows.append(dict(network=name, alpha=a, edit=f"{kind} {s}->{t}", l1_change=ch,
                                      top_changes=flip,
                                      new_top=",".join(nodes[i] for i in sorted(top_set(pi2)))))
            sens_rows.append(dict(network=name, alpha=a, n_edits=len(changes),
                                  mean_l1=float(np.mean(changes)), max_l1=float(np.max(changes)),
                                  frac_top_changes=flips / len(changes) if unique_top else None))
    import csv
    for fname, rows in [("settling.csv", settle_rows), ("sensitivity.csv", sens_rows),
                        ("all_edits.csv", edit_rows), ("checks.csv", checks)]:
        with open(f"results/{fname}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    return settle_rows, sens_rows, edit_rows, checks

def one_way_door_test():
    """Bridge network: group {1,2,3} has no incoming links from outside.
    Theorem: editing links inside {4,5,6} leaves pi_1, pi_2, pi_3 unchanged, as long as no edit points
    into {1,2,3} and no node is left without out-links (a dangling node jumps uniformly, i.e. into {1,2,3})."""
    nodes, edges = NETWORKS["Bridge"]
    out = []
    for a in ALPHAS:
        base = stationary(transition(nodes, edges), a)[:3]
        keep, dangle = [], []
        for s, t in itertools.permutations("456", 2):
            new = [e for e in edges if e != (s, t)] if (s, t) in edges else edges + [(s, t)]
            ch = np.abs(stationary(transition(nodes, new), a)[:3] - base).max()
            (keep if all(any(e[0] == v for e in new) for v in nodes) else dangle).append(ch)
        into = np.abs(stationary(transition(nodes, edges + [("5", "1")]), a)[:3] - base).max()
        out.append(dict(alpha=a, n_edits_no_dangling=len(keep), max_change_no_dangling=max(keep),
                        n_edits_making_dangling=len(dangle), max_change_making_dangling=max(dangle),
                        change_after_adding_5_to_1=into))
    return out

def simulation_check(name="Example", a=0.85, T=200000, seed=1):
    nodes, edges = NETWORKS[name]; P = transition(nodes, edges); pi = stationary(P, a)
    rng = np.random.default_rng(seed); n = len(nodes); cnt = np.zeros(n); s = 0
    for _ in range(T):
        s = rng.choice(n, p=P[s]) if rng.random() < a else rng.integers(n); cnt[s] += 1
    return dict(network=name, alpha=a, T=T, l1_error=float(np.abs(cnt / T - pi).sum()))

def crossover_alpha(lo=0.5, hi=0.99):
    """Bisection for the alpha where hub X and loop node Y tie in the Crossover network."""
    nodes, edges = NETWORKS["Crossover"]; P = transition(nodes, edges)
    gap = lambda a: (lambda p: p[nodes.index("X")] - p[nodes.index("Y")])(stationary(P, a))
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return (lo + hi) / 2

if __name__ == "__main__":
    settle, sens, edits, checks = run()
    door = one_way_door_test()
    sims = [simulation_check(nm) for nm in NETWORKS]
    summary = dict(
        all_checks_pass=all(c["sum_pi"] > 1 - 1e-12 and c["sum_pi"] < 1 + 1e-12 and c["min_pi"] > 0
                            and c["fixed_point_err"] < 1e-12 and c["networkx_err"] < 1e-9
                            and c["lambda2_le_alpha"] for c in checks),
        max_networkx_err=max(c["networkx_err"] for c in checks),
        one_way_door=door, simulation=sims, crossover_alpha=crossover_alpha())
    with open("results/summary.json", "w") as f: json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float))
    print("\nSETTLING"); [print(r) for r in settle]
    print("\nSENSITIVITY"); [print(r) for r in sens]
