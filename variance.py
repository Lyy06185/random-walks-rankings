"""Why do the Bridge and Crossover simulations have larger errors?  (Group 30, final report, Section 4)

1. Prediction. For a long walk of T steps, the visit share of node j is approximately normal with mean
   pi_j and variance sigma_j^2 / T, where sigma_j^2 = pi_j (2 Z_jj - 1 - pi_j) and
   Z = (I - G + 1 pi)^(-1) is the fundamental matrix (Kemeny and Snell, 1960). So the expected L1 error
   is about sqrt(2 / (pi T)) * sum_j sigma_j.
2. Check. 300 independent walks of T = 200,000 steps per network (one random seed per walk), all at
   alpha = 0.85, simulated in parallel with NumPy.
Run from the repository folder:  python3 variance.py   (about one minute; writes results/variance.csv)
"""
import csv, numpy as np
from experiments import NETWORKS, transition, google, stationary

A, T, R = 0.85, 200_000, 300

def predicted_error(P, a, T):
    n = len(P); G = google(P, a); pi = stationary(P, a)
    Z = np.linalg.inv(np.eye(n) - G + np.outer(np.ones(n), pi))
    sigma = np.sqrt(pi * (2 * np.diag(Z) - 1 - pi))
    return np.sqrt(2 / (np.pi * T)) * sigma.sum()

def slowest_real_eigenvalue(G):
    ev = np.linalg.eigvals(G)
    real = [e.real for e in ev if abs(e.imag) < 1e-9 and 1e-9 < e.real < 1 - 1e-9]
    return max(real) if real else 0.0

def independent_walks(P, a, T, R, rng):
    n = len(P); C = np.cumsum(P, axis=1); C[:, -1] = 1.0
    state = np.zeros(R, dtype=int); counts = np.zeros((R, n))
    rows = np.arange(R)
    for _ in range(T):
        follow = rng.random(R) < a
        u = rng.random(R)
        nxt = (u[:, None] >= C[state]).sum(axis=1)          # follow a link
        jump = rng.integers(n, size=R)                       # or jump uniformly
        state = np.where(follow, nxt, jump)
        counts[rows, state] += 1
    pi = stationary(P, a)
    return np.abs(counts / T - pi).sum(axis=1)

if __name__ == "__main__":
    rng = np.random.default_rng(2026); out = []
    print(f"{'network':10s} {'predicted':>9s} {'mean':>7s} {'95th pct':>8s} {'max':>7s} {'slow real eigenvalue':>21s}")
    for name, (nodes, edges) in NETWORKS.items():
        P = transition(nodes, edges)
        pred = predicted_error(P, A, T)
        err = independent_walks(P, A, T, R, rng)
        lam = slowest_real_eigenvalue(google(P, A))
        row = dict(network=name, predicted=pred, mean=err.mean(), p95=np.percentile(err, 95),
                   max=err.max(), slow_real_eigenvalue=lam)
        out.append(row)
        print(f"{name:10s} {pred:9.4f} {err.mean():7.4f} {row['p95']:8.4f} {err.max():7.4f} {lam:21.3f}")
    with open("results/variance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
