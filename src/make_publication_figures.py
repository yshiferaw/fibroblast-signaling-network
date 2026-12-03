import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

import analyze_zeigler_dynamics as az
import Zeigler2016_cardiac_fibroblast_params as params


JAC_TOL = 1e-10
RED = "#ff0000"
BLUE = "#0000ff"
ORANGE = "#f28c00"
GREEN = "#16a34a"
PURPLE = "#9333ea"


def setup_plot_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.labelsize": 15,
            "axes.titlesize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "savefig.dpi": 450,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def leading_eigenvalue(jac):
    evals = np.linalg.eigvals(jac)
    order = np.lexsort((np.abs(evals.imag), -evals.real))
    return evals[order[0]]


def short_label(source, target):
    return f"{source} -> {target}"


def compute_context():
    species, y0, ymax, tau, w, n, ec50 = params.loadParams()
    y_star, residual, *_ = az.find_steady_state(y0, ymax, tau, w, n, ec50)
    jac = az.finite_difference_jacobian(y_star, ymax, tau, w, n, ec50)
    evals, right, left = az.eigensystem(jac)
    return species, residual, jac, evals, right, left


def link_rows(species, jac, right, left):
    v = right[:, 0]
    u = left[:, 0]
    rows = []
    for target, source in zip(*np.where(np.abs(jac) > JAC_TOL)):
        if target == source:
            continue
        t_value = jac[target, source] * u[target] * v[source]
        rows.append(
            {
                "source": species[source],
                "target": species[target],
                "source_index": int(source),
                "target_index": int(target),
                "J": float(jac[target, source]),
                "T": float(np.real_if_close(t_value).real),
                "abs_T": float(abs(t_value)),
            }
        )
    return rows


def make_spectrum(evals):
    leading = evals[0]
    fig, ax = plt.subplots(figsize=(5.9, 4.35))
    ax.scatter(evals[1:].real, evals[1:].imag, s=26, c="#334155", alpha=0.78, linewidths=0)
    ax.scatter(
        [leading.real],
        [leading.imag],
        s=86,
        c=RED,
        edgecolors="white",
        linewidths=0.9,
        zorder=3,
    )
    ax.axvline(0, color="#111827", lw=0.85, alpha=0.65)
    ax.axhline(0, color="#9ca3af", lw=0.75, alpha=0.7)
    ax.set_xlabel(r"Re($\lambda$)", fontsize=18)
    ax.set_ylabel(r"Im($\lambda$)", fontsize=18)
    ax.grid(True, color="#e5e7eb", lw=0.75)
    fig.tight_layout()
    fig.savefig("spectra.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def make_combined_link_figure(rows):
    stabilizing = sorted([row for row in rows if row["T"] < 0], key=lambda row: row["T"])[:6]
    destabilizing = sorted([row for row in rows if row["T"] > 0], key=lambda row: row["T"], reverse=True)
    destabilizing = [
        row
        for row in destabilizing
        if not (row["source"] == "NFKB" and row["target"] == "JNK")
    ][:15]

    plot_rows = []
    for row in reversed(stabilizing):
        plot_rows.append({**row, "label": short_label(row["source"], row["target"]), "color": BLUE})
    plot_rows.append({"source": "", "target": "", "T": 0.0, "J": 0.0, "label": "", "color": "white"})
    for row in reversed(destabilizing):
        plot_rows.append({**row, "label": short_label(row["source"], row["target"]), "color": RED})

    scale = 1e-4
    labels = [row["label"] for row in plot_rows]
    values = [row["T"] / scale for row in plot_rows]
    colors = [row["color"] for row in plot_rows]

    fig, ax = plt.subplots(figsize=(10.35, 8.15))
    y = np.arange(len(plot_rows))
    ax.barh(y, values, color=colors, alpha=0.94)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=15, fontweight="bold")
    ax.axvline(0, color="#111111", lw=1.1)
    ax.grid(True, axis="x", color="#d9d9d9", lw=0.8)
    ax.set_xlim(-2.2, 2.65)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel(r"Signed link contribution $T_{ij}=J_{ij}w_i v_j$ ($\times 10^{-4}$)", fontsize=18)
    fig.tight_layout()
    fig.savefig("ranked_signed_links_combined_Tij.png", dpi=450, bbox_inches="tight")
    plt.close(fig)






def edge_in_cycle(cycle, source, target):
    return any(a == source and b == target for a, b in zip(cycle, cycle[1:] + cycle[:1]))


def cycle_term(jac, leading, delta, cycle):
    gain = az.cycle_gain(jac, cycle)
    det = az.complementary_det(jac, leading, cycle)
    return gain * det / delta


def overlap_fraction(a, b):
    a = set(a)
    b = set(b)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def assign_cluster(clusters, cycle_indices):
    best_id = None
    best_overlap = 0.0
    for cluster in clusters:
        overlap = overlap_fraction(cluster["representative_indices"], cycle_indices)
        if overlap > best_overlap:
            best_overlap = overlap
            best_id = cluster["id"]
    if best_overlap >= 0.75:
        return best_id
    cluster_id = len(clusters) + 1
    clusters.append({"id": cluster_id, "representative_indices": list(cycle_indices)})
    return cluster_id


def make_cycle_localization_figure(species, jac, evals, rows):
    leading = evals[0]
    delta = np.prod(leading - evals[1:])
    top_links = sorted(rows, key=lambda row: row["abs_T"], reverse=True)[:20]
    cycles = az.enumerate_unique_cycles(jac)

    clusters = []
    plot_source = []
    for rank, link in enumerate(top_links, start=1):
        source = link["source_index"]
        target = link["target_index"]
        terms = []
        for cycle in cycles:
            if not edge_in_cycle(cycle, source, target):
                continue
            ac = cycle_term(jac, leading, delta, cycle)
            terms.append(
                {
                    "indices": [int(i) for i in cycle],
                    "A_C": float(np.real_if_close(ac).real),
                    "abs_A_C": float(abs(ac)),
                }
            )
        terms.sort(key=lambda row: row["abs_A_C"], reverse=True)
        dominant = terms[0]
        cluster_id = assign_cluster(clusters, dominant["indices"])
        plot_source.append({**link, "rank_abs_T": rank, "dominant_cycle_cluster": cluster_id})

    cluster_members = defaultdict(list)
    for row in plot_source:
        cluster_members[row["dominant_cycle_cluster"]].append(row)
    cluster_order = sorted(
        cluster_members,
        key=lambda cluster: sum(row["abs_T"] for row in cluster_members[cluster]),
        reverse=True,
    )
    palette = [RED, BLUE, GREEN, PURPLE]
    cluster_color = {cluster: palette[idx % len(palette)] for idx, cluster in enumerate(cluster_order)}

    plot_rows = list(reversed(plot_source))
    values = [row["abs_T"] / 1e-4 for row in plot_rows]
    labels = [short_label(row["source"], row["target"]) for row in plot_rows]
    colors = [cluster_color[row["dominant_cycle_cluster"]] for row in plot_rows]

    fig, ax = plt.subplots(figsize=(10.55, 7.9))
    y = np.arange(len(plot_rows))
    bars = ax.barh(y, values, color=colors, alpha=0.94)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12.2, fontweight="bold")
    ax.set_xlabel(r"Absolute link contribution $|T_{ij}|$ ($\times 10^{-4}$)")
    ax.set_title(r"Top 20 links by $|T_{ij}|$, colored by dominant cycle family", pad=10)
    ax.grid(True, axis="x", color="#d9d9d9", lw=0.8)
    ax.set_xlim(0, max(values) * 1.23)
    for bar, value, row in zip(bars, values, plot_rows):
        ax.text(
            value + max(values) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"C{row['dominant_cycle_cluster']}",
            va="center",
            ha="left",
            fontsize=12.2,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig("top20_abs_Tij_cycle_localization.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_plot_style()
    species, residual, jac, evals, right, left = compute_context()
    rows = link_rows(species, jac, right, left)
    make_spectrum(evals)
    make_cycle_localization_figure(species, jac, evals, rows)
    print(f"Generated publication figures from steady-state residual {residual:.3e}.")


if __name__ == "__main__":
    main()
