import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import analyze_zeigler_dynamics as az
import Zeigler2016_cardiac_fibroblast_params as params


OUT = Path(".")
DATA = OUT / "zeigler4_link_cycle_analysis.json"
JAC_TOL = 1e-10
RED = "#ff0000"
BLUE = "#0000ff"
ORANGE = "#f28c00"


def setup_plot_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 10,
            "legend.fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 450,
        }
    )


def edge_in_cycle(cycle, source, target):
    return any(a == source and b == target for a, b in zip(cycle, cycle[1:] + cycle[:1]))


def link_cycle_analysis(species, jac, evals, cycles, source_name, target_name, top_n=12):
    source = species.index(source_name)
    target = species.index(target_name)
    leading = evals[0]
    delta = np.prod(leading - evals[1:])
    rows = []
    for cycle in cycles:
        if not edge_in_cycle(cycle, source, target):
            continue
        gain = az.cycle_gain(jac, cycle)
        comp = az.complementary_det(jac, leading, cycle)
        ac = gain * comp / delta
        rows.append(
            {
                "cycle": [species[i] for i in cycle],
                "indices": [int(i) for i in cycle],
                "length": int(len(cycle)),
                "A_C": float(np.real_if_close(ac).real),
                "gain": float(np.real_if_close(gain).real),
                "D_C": float(np.real_if_close(comp).real),
                "relative_to_T": float(np.real_if_close(ac).real / (jac[target, source] * 0 + 1)),
            }
        )
    T = None
    rows_sorted = sorted(rows, key=lambda r: abs(r["A_C"]), reverse=True)
    return {
        "source": source_name,
        "target": target_name,
        "source_index": int(source),
        "target_index": int(target),
        "J": float(jac[target, source]),
        "n_cycles": len(rows),
        "cycle_sum": float(sum(r["A_C"] for r in rows)),
        "positive_sum": float(sum(r["A_C"] for r in rows if r["A_C"] > 0)),
        "negative_sum": float(sum(r["A_C"] for r in rows if r["A_C"] < 0)),
        "top_cycles": rows_sorted[:top_n],
    }


def short_label(source, target):
    return f"{source} -> {target}"


def make_combined_link_figure(top_links):
    stabilizing = top_links["stabilizing"][:6]
    destabilizing = [
        row
        for row in top_links["destabilizing"]
        if not (row["source"] == "NFKB" and row["target"] == "JNK")
    ][:15]
    rows = []
    for row in reversed(stabilizing):
        rows.append({**row, "label": short_label(row["source"], row["target"]), "color": BLUE})
    rows.append({"source": "", "target": "", "T": 0.0, "J": 0.0, "label": "", "color": "white"})
    for row in reversed(destabilizing):
        rows.append({**row, "label": short_label(row["source"], row["target"]), "color": RED})

    labels = [r["label"] for r in rows]
    scale = 1e-4
    values = [r["T"] / scale for r in rows]
    colors = [r["color"] for r in rows]
    fig_h = 8.1
    fig, ax = plt.subplots(figsize=(10.2, fig_h))
    y = np.arange(len(rows))
    bars = ax.barh(y, values, color=colors, alpha=0.94)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11, fontweight="bold")
    ax.axvline(0, color="#111111", lw=1.1)
    ax.grid(True, axis="x", color="#d9d9d9", lw=0.8)
    ax.set_xlim(-2.2, 2.65)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_xlabel(r"Signed link contribution $T_{ij}=J_{ij}w_i v_j$ ($\times 10^{-4}$)")
    ax.set_title("Largest destabilizing and stabilizing links on a common scale", pad=10)
    for bar, value in zip(bars, values):
        if abs(value) < 1e-18:
            continue
        ha = "left" if value > 0 else "right"
        dx = 0.04 if value > 0 else -0.04
        ax.text(value + dx, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", ha=ha, fontsize=10)
    fig.tight_layout()
    fig.savefig("ranked_signed_links_combined_Tij.png", dpi=400, bbox_inches="tight")
    plt.close(fig)


def make_link_cycle_contribution_figure(analysis, filename, title, top_n=10, only_sources=None):
    rows = analysis["top_cycles"]
    if only_sources is not None:
        rows = [row for row in rows if any(node in row["cycle"] for node in only_sources)]
    rows = rows[:top_n]
    plot_rows = list(reversed(rows))
    values = [row["percent_of_T"] for row in plot_rows]
    labels = []
    for row in plot_rows:
        cycle = row["cycle"]
        if len(cycle) > 5:
            split = (len(cycle) + 1) // 2
            first_line = " -> ".join(cycle[:split])
            second_line = " -> ".join(cycle[split:] + [cycle[0]])
            labels.append(first_line + "\n  -> " + second_line)
        else:
            labels.append(" -> ".join(cycle + [cycle[0]]))
    colors = [RED if val > 0 else BLUE for val in values]
    figure_height = 9.0 if filename.startswith("tgfb_") else 7.0
    fig, ax = plt.subplots(figsize=(10.4, figure_height))
    y = np.arange(len(plot_rows))
    bars = ax.barh(y, values, color=colors, alpha=0.94)
    ax.set_yticks(y)
    text_scale = 1.50 if filename.startswith("tgfb_") else 1.0
    ax.set_yticklabels(labels, fontsize=12 * text_scale, fontweight="bold")
    ax.axvline(0, color="#111111", lw=1.1)
    ax.grid(True, axis="x", color="#d9d9d9", lw=0.8)
    ax.set_xlabel("Cycle contribution (% of link total)", fontsize=18 * text_scale)
    if not filename.startswith("tgfb_"):
        ax.set_title(title, pad=10, fontsize=16.8 * text_scale)
    ax.margins(x=0.16)
    for bar, value in zip(bars, values):
        if abs(value) < 1e-12:
            continue
        ha = "left" if value > 0 else "right"
        dx = 0.8 if value > 0 else -0.8
        ax.text(value + dx, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", ha=ha, fontsize=12 * text_scale)
    fig.tight_layout()
    fig.savefig(filename, dpi=450, bbox_inches="tight")
    plt.close(fig)


def make_timp_only_figure(link_analyses):
    selected_names = [
        ("AP1", "TIMP1"),
        ("TIMP1", "MMP9"),
        ("TIMP2", "MMP9"),
        ("AP1", "TIMP2"),
    ]
    by_link = {(a["source"], a["target"]): a for a in link_analyses}
    rows = []
    for source, target in selected_names:
        analysis = by_link[(source, target)]
        rows.append(
            {
                "label": short_label(source, target),
                "T": analysis["T"],
                "color": BLUE if analysis["T"] < 0 else RED,
            }
        )
    stabilizing = list(reversed([row for row in rows if row["T"] < 0]))
    destabilizing = list(reversed([row for row in rows if row["T"] > 0]))
    plot_rows = destabilizing + [{"label": "", "T": 0.0, "color": "white"}] + stabilizing
    values = [row["T"] / 1e-5 for row in plot_rows]
    labels = [row["label"] for row in plot_rows]
    colors = [row["color"] for row in plot_rows]

    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    y = np.arange(len(plot_rows))
    bars = ax.barh(y, values, color=colors, alpha=0.94)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12, fontweight="bold")
    ax.axvline(0, color="#111111", lw=1.1)
    ax.grid(True, axis="x", color="#d9d9d9", lw=0.8)
    ax.set_xlabel(r"Signed link contribution $T_{ij}$ ($\times 10^{-5}$)")
    ax.set_title("Dominant TIMP1/TIMP2 stabilizing links", pad=10)
    ax.margins(x=0.20)
    for bar, value in zip(bars, values):
        if abs(value) < 1e-12:
            continue
        ha = "left" if value > 0 else "right"
        dx = 0.05 if value > 0 else -0.05
        ax.text(value + dx, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", ha=ha, fontsize=10)
    fig.tight_layout()
    fig.savefig("timp_stabilizing_links.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main():
    setup_plot_style()
    species, y0, ymax, tau, w, n, ec50 = params.loadParams()
    y_star, residual, sol, root_res = az.find_steady_state(y0, ymax, tau, w, n, ec50)
    jac = az.finite_difference_jacobian(y_star, ymax, tau, w, n, ec50)
    evals, right, left = az.eigensystem(jac)
    leading = evals[0]
    v = right[:, 0]
    u = left[:, 0]

    link_rows = []
    for target, source in zip(*np.where(np.abs(jac) > JAC_TOL)):
        if target == source:
            continue
        T = jac[target, source] * u[target] * v[source]
        link_rows.append(
            {
                "source": species[source],
                "target": species[target],
                "T": float(np.real_if_close(T).real),
                "J": float(jac[target, source]),
            }
        )
    top_links = {
        "destabilizing": sorted([r for r in link_rows if r["T"] > 0], key=lambda r: r["T"], reverse=True)[:20],
        "stabilizing": sorted([r for r in link_rows if r["T"] < 0], key=lambda r: r["T"])[:20],
    }
    make_combined_link_figure(top_links)

    cycles = az.enumerate_unique_cycles(jac)
    link_analyses = []
    for source, target in [
        ("NOX", "ROS"),
        ("TGFB", "TGFB1R"),
        ("AP1", "TIMP1"),
        ("TIMP1", "MMP9"),
        ("TIMP2", "MMP9"),
        ("AP1", "TIMP2"),
    ]:
        analysis = link_cycle_analysis(species, jac, evals, cycles, source, target)
        source_i = species.index(source)
        target_i = species.index(target)
        T = float(np.real_if_close(jac[target_i, source_i] * u[target_i] * v[source_i]).real)
        analysis["T"] = T
        analysis["reconstruction_error"] = analysis["cycle_sum"] - T
        for row in analysis["top_cycles"]:
            row["percent_of_T"] = 100.0 * row["A_C"] / T if T != 0 else None
        link_analyses.append(analysis)

    by_link = {(analysis["source"], analysis["target"]): analysis for analysis in link_analyses}
    make_link_cycle_contribution_figure(
        by_link[("NOX", "ROS")],
        "nox_ros_cycle_contributions.png",
        r"Largest cycle terms crossing $\mathrm{NOX}\to\mathrm{ROS}$",
        top_n=10,
    )
    make_link_cycle_contribution_figure(
        by_link[("TGFB", "TGFB1R")],
        "tgfb_tgfb1r_cycle_contributions.png",
        r"Largest cycle terms crossing $\mathrm{TGFB}\to\mathrm{TGFB1R}$",
        top_n=10,
    )
    make_timp_only_figure(link_analyses)

    out = {
        "lambda_1": float(np.real_if_close(leading).real),
        "residual_inf": float(residual),
        "top_links": top_links,
        "link_cycle_analyses": link_analyses,
    }
    DATA.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
