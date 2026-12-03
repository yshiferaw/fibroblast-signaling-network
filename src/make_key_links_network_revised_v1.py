import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

import analyze_zeigler_dynamics as az
import Zeigler2016_cardiac_fibroblast_params as params


DATA = Path("zeigler4_link_cycle_analysis.json")
OUT = "key_links_network_revised_v1.pdf"
PNG_OUT = "key_links_network_revised_v1.png"
JAC_TOL = 1e-10

PURPLE = "#7B3294"
TEAL = "#008577"
GRAY = "#A0A0A0"
LINEWIDTH = 2.2


# Original key_links_network layout recovered from archive/key_links_network.svg.
# Coordinates are in the original SVG point frame, with y increasing upward.
POSITIONS = {
    "AngII": (68, 185),
    "AT1R": (163, 185),
    "NOX": (255, 185),
    "ROS": (333, 252),
    "p38": (255, 320),
    "AGT": (163, 320),
    "Ras": (163, 95),
    "ERK": (412, 162),
    "NFKB": (412, 387),
    "JNK": (493, 320),
    "AP1": (563, 252),
    "ET1": (640, 327),
    "ETAR": (337, 342),
    "latentTGFB": (634, 185),
    "TGFB1R": (506, 91),
    "TGFB": (603, 91),
    "proMMP14": (665, 252),
    "MMP14": (754, 252),
    "MMP2": (754, 91),
    "TIMP1": (616, 407),
    "TIMP2": (713, 360),
    "MMP9": (817, 383),
}

CURVES = {
    ("AGT", "AngII"): 0.18,
    ("p38", "AGT"): 0.10,
    ("AT1R", "AGT"): -0.18,
    ("JNK", "AGT"): -0.30,
    ("TGFB1R", "NOX"): 0.10,
    ("ETAR", "ROS"): -0.14,
    ("AP1", "latentTGFB"): 0.08,
    ("AP1", "TIMP1"): 0.08,
    ("AP1", "TIMP2"): -0.08,
    ("TIMP1", "MMP9"): 0.18,
    ("TIMP2", "MMP9"): -0.18,
    ("NFKB", "JNK"): 0.18,
}

END_OFFSETS = {
    ("TIMP1", "MMP9"): (0, 9),
    ("TIMP2", "MMP9"): (0, -9),
}


def node_size(name):
    width = 64
    if len(name) >= 7:
        width = 80
    if len(name) >= 9:
        width = 94
    return width, 30


def selected_edges():
    data = json.load(open(DATA, encoding="utf-8"))
    destabilizing = [
        row
        for row in data["top_links"]["destabilizing"]
        if not (row["source"] == "NFKB" and row["target"] == "JNK")
    ][:15]
    stabilizing = data["top_links"]["stabilizing"][:6]
    rows = destabilizing + stabilizing
    edges = {}
    for row in rows:
        key = (row["source"], row["target"])
        edges.setdefault(key, row)

    required = {("TIMP1", "MMP9"), ("TIMP2", "MMP9")}
    missing = required - set(edges)
    if missing:
        raise RuntimeError(f"Required TIMP inhibitory links are missing: {sorted(missing)}")
    return edges


def jacobian_links_among_displayed_nodes():
    species, y0, ymax, tau, w, n, ec50 = params.loadParams()
    y_star, *_ = az.find_steady_state(y0, ymax, tau, w, n, ec50)
    jac = az.finite_difference_jacobian(y_star, ymax, tau, w, n, ec50)
    name_to_index = {name: i for i, name in enumerate(species)}
    displayed = set(POSITIONS)
    rows = {}
    for source in displayed:
        for target in displayed:
            if source == target:
                continue
            j_value = jac[name_to_index[target], name_to_index[source]]
            if abs(j_value) > JAC_TOL:
                rows[(source, target)] = {
                    "source": source,
                    "target": target,
                    "J": float(j_value),
                    "T": 0.0,
                }
    return rows


def edge_points(src, tgt):
    x1, y1 = POSITIONS[src]
    x2, y2 = POSITIONS[tgt]
    dx = x2 - x1
    dy = y2 - y1
    dist = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / dist, dy / dist

    sw, sh = node_size(src)
    tw, th = node_size(tgt)
    start_r = min(sw / 2 / max(abs(ux), 1e-6), sh / 2 / max(abs(uy), 1e-6))
    end_r = min(tw / 2 / max(abs(ux), 1e-6), th / 2 / max(abs(uy), 1e-6))
    start = (x1 + ux * (start_r + 4), y1 + uy * (start_r + 4))
    end = (x2 - ux * (end_r + 4), y2 - uy * (end_r + 4))
    ox, oy = END_OFFSETS.get((src, tgt), (0, 0))
    end = (end[0] + ox, end[1] + oy)
    return start, end


def draw_inhibition_bar(ax, start, end, color, zorder):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / dist, dx / dist
    half = 12
    ax.plot(
        [end[0] - nx * half, end[0] + nx * half],
        [end[1] - ny * half, end[1] + ny * half],
        color=color,
        linewidth=(2.0 + 0.7) * 1.1,
        solid_capstyle="butt",
        zorder=zorder,
    )


def draw_edge(ax, src, tgt, j_value, selected):
    start, end = edge_points(src, tgt)
    positive = j_value > 0
    color = (PURPLE if positive else TEAL) if selected else GRAY
    rad = CURVES.get((src, tgt), 0.0)
    zorder = 3 if selected else 2
    if positive:
        arrowstyle = "-|>"
        mutation_scale = 22
    else:
        arrowstyle = "-"
        mutation_scale = 1
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=arrowstyle,
        mutation_scale=mutation_scale,
        linewidth=LINEWIDTH,
        color=color,
        alpha=0.95 if selected else 0.85,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(patch)
    if not positive:
        draw_inhibition_bar(ax, start, end, color, zorder + 3)


def draw_node(ax, name):
    x, y = POSITIONS[name]
    width, height = node_size(name)
    ax.add_patch(
        Rectangle(
            (x - width / 2, y - height / 2),
            width,
            height,
            facecolor="#ffffff",
            edgecolor="#4a4a4a",
            linewidth=1.1,
            zorder=4,
        )
    )
    ax.text(x, y, name, ha="center", va="center", fontsize=11.0, color="#111827", zorder=5)


def main():
    selected = selected_edges()
    all_displayed = jacobian_links_among_displayed_nodes()

    fig, ax = plt.subplots(figsize=(12.0, 6.15))
    ax.set_xlim(0, 868)
    ax.set_ylim(50, 446)
    ax.axis("off")

    for key, edge in all_displayed.items():
        if key not in selected:
            draw_edge(ax, edge["source"], edge["target"], edge["J"], selected=False)
    for key, edge in selected.items():
        draw_edge(ax, edge["source"], edge["target"], edge["J"], selected=True)
    for node in sorted(POSITIONS):
        draw_node(ax, node)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(PNG_OUT, dpi=450, bbox_inches="tight")


if __name__ == "__main__":
    main()
