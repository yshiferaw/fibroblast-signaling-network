import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root

import Zeigler2016_cardiac_fibroblast_ODEs as odes
import Zeigler2016_cardiac_fibroblast_params as params


OUT = Path("analysis_output")
FIG = OUT / "figures"
DATA = OUT / "data"
JAC_TOL = 1e-10


def rhs(y, ymax, tau, w, n, ec50):
    return odes.ODEfunc(0.0, y, ymax, tau, w, n, ec50)


def find_steady_state(y0, ymax, tau, w, n, ec50):
    sol = solve_ivp(
        lambda t, y: rhs(y, ymax, tau, w, n, ec50),
        (0.0, 250.0),
        y0,
        method="LSODA",
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    guess = np.clip(sol.y[:, -1], 0.0, ymax)
    res = root(lambda y: rhs(y, ymax, tau, w, n, ec50), guess, method="hybr")
    y_star = np.clip(res.x if res.success else guess, 0.0, ymax)
    residual = np.linalg.norm(rhs(y_star, ymax, tau, w, n, ec50), ord=np.inf)
    return y_star, residual, sol, res


def finite_difference_jacobian(y_star, ymax, tau, w, n, ec50):
    nvar = y_star.size
    jac = np.zeros((nvar, nvar))
    for j in range(nvar):
        step = 1e-6 * max(1.0, abs(y_star[j]))
        yp = y_star.copy()
        ym = y_star.copy()
        yp[j] += step
        ym[j] -= step
        jac[:, j] = (
            rhs(yp, ymax, tau, w, n, ec50) - rhs(ym, ymax, tau, w, n, ec50)
        ) / (2.0 * step)
    return jac


def eigensystem(jac):
    evals, right = np.linalg.eig(jac)
    order = np.lexsort((np.abs(evals.imag), -evals.real))
    evals = evals[order]
    right = right[:, order]

    left_evals, left_raw = np.linalg.eig(jac.T)
    left = np.zeros_like(right)
    for k, lam in enumerate(evals):
        idx = np.argmin(np.abs(left_evals - lam))
        v = right[:, k]
        u = left_raw[:, idx]
        scale = np.vdot(u, v)
        if abs(scale) < 1e-12:
            continue
        left[:, k] = np.conj(u / scale)
    return evals, right, left


def top_components(vec, species, count=20):
    score = np.abs(vec)
    order = np.argsort(score)[::-1][:count]
    return order, score[order]


def tarjan_scc(adjacency):
    index = 0
    stack = []
    on_stack = set()
    indices = {}
    lowlink = {}
    components = []

    def strongconnect(v):
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)

        for w in adjacency[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            components.append(comp)

    for v in range(len(adjacency)):
        if v not in indices:
            strongconnect(v)
    return components


def enumerate_unique_cycles(jac, tol=JAC_TOL):
    n = jac.shape[0]
    # Graph arrows follow the biological convention: J[target, source] is source -> target.
    adjacency = [[] for _ in range(n)]
    for target in range(n):
        for source in range(n):
            if target != source and abs(jac[target, source]) > tol:
                adjacency[source].append(target)
    for nbrs in adjacency:
        nbrs.sort()

    cycles = []
    for comp in tarjan_scc(adjacency):
        comp_set = set(comp)
        if len(comp) < 2:
            continue
        for start in sorted(comp):
            path = [start]
            visited = {start}

            def dfs(node):
                for nxt in adjacency[node]:
                    if nxt not in comp_set or nxt < start:
                        continue
                    if nxt == start:
                        cycles.append(tuple(path))
                    elif nxt not in visited:
                        visited.add(nxt)
                        path.append(nxt)
                        dfs(nxt)
                        path.pop()
                        visited.remove(nxt)

            dfs(start)
    return cycles


def cycle_gain(jac, cycle):
    gain = 1.0 + 0.0j
    for source, target in zip(cycle, cycle[1:] + cycle[:1]):
        gain *= jac[target, source]
    return gain


def complementary_det(jac, leading, vertices):
    keep = [i for i in range(jac.shape[0]) if i not in set(vertices)]
    if not keep:
        return 1.0 + 0.0j
    sub = jac[np.ix_(keep, keep)]
    return np.linalg.det(leading * np.eye(len(keep)) - sub)


def cycle_decomposition(species, jac, evals, right, left):
    leading = evals[0]
    v = right[:, 0]
    w = left[:, 0]
    delta = np.prod(leading - evals[1:])

    lambda_from_links = np.sum(jac * np.outer(w, v))
    self_rows = []
    for i, name in enumerate(species):
        contribution = jac[i, i] * w[i] * v[i]
        self_rows.append(
            {
                "species": name,
                "index": int(i),
                "contribution": float(np.real_if_close(contribution).real),
                "abs_contribution": float(abs(contribution)),
                "jacobian_entry": float(jac[i, i]),
            }
        )

    cycles = enumerate_unique_cycles(jac)
    cycle_rows = []
    for cycle in cycles:
        gain = cycle_gain(jac, cycle)
        comp_det = complementary_det(jac, leading, cycle)
        edge_level = gain * comp_det / delta
        lambda_contribution = len(cycle) * edge_level
        cycle_rows.append(
            {
                "cycle": [species[i] for i in cycle],
                "indices": [int(i) for i in cycle],
                "length": len(cycle),
                "gain": float(np.real_if_close(gain).real),
                "complementary_determinant": float(np.real_if_close(comp_det).real),
                "edge_level_contribution": float(np.real_if_close(edge_level).real),
                "lambda_contribution": float(np.real_if_close(lambda_contribution).real),
                "abs_lambda_contribution": float(abs(lambda_contribution)),
            }
        )

    cycle_sum = sum(row["lambda_contribution"] for row in cycle_rows)
    self_sum = sum(row["contribution"] for row in self_rows)
    positive_sum = sum(row["lambda_contribution"] for row in cycle_rows if row["lambda_contribution"] > 0)
    negative_sum = sum(row["lambda_contribution"] for row in cycle_rows if row["lambda_contribution"] < 0)
    return {
        "delta": float(np.real_if_close(delta).real),
        "lambda_1": float(np.real_if_close(leading).real),
        "lambda_from_links": float(np.real_if_close(lambda_from_links).real),
        "self_sum": float(self_sum),
        "cycle_sum": float(cycle_sum),
        "positive_cycle_sum": float(positive_sum),
        "negative_cycle_sum": float(negative_sum),
        "reconstructed_lambda": float(self_sum + cycle_sum),
        "link_reconstruction_error": float(abs(lambda_from_links - leading)),
        "cycle_reconstruction_error": float(abs((self_sum + cycle_sum) - leading)),
        "n_unique_cycles": len(cycle_rows),
        "n_positive_cycles": sum(1 for row in cycle_rows if row["lambda_contribution"] > 0),
        "n_negative_cycles": sum(1 for row in cycle_rows if row["lambda_contribution"] < 0),
        "self_cycles": self_rows,
        "cycles": cycle_rows,
    }


