"""Reproducible perturbation-response analysis for the Zeigler manuscript.

All sources receive the same small, short current pulse.  The script recomputes
the physiological fixed point and Jacobian, quantifies non-normality, screens
all 91 sources, and writes the figures and data used in the manuscript.
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import Zeigler2016_cardiac_fibroblast_ODEs as odes
import Zeigler2016_cardiac_fibroblast_params as params


PULSE_DURATION = 0.20
PRIMARY_AMPLITUDE = 0.10
AMPLITUDES = (0.05, 0.10, 0.20)
POST_PULSE_END = 12.0
SAMPLE_STEP = 0.005
DEVIATION_THRESHOLD = 0.002
MIN_RESPONSE_DURATION = 0.10
MIN_CASCADE_RESPONDERS = 3
PROPAGATOR_TIME = 0.5
RTOL = 1e-10
ATOL = 1e-12
OUT = Path("perturbation_response_output")

EXAMPLES = {
    "TGFB": ("NFKB", "ROS", "p38", "JNK", "NOX"),
}
COLORS = {
    "TGFB": "#b91c1c", "IL1": "#7c3aed", "NOX": "#b45309", "calcineurin": "#0f766e",
    "NFKB": "#1d4ed8", "ROS": "#dc2626", "p38": "#059669", "JNK": "#7c3aed",
    "NOX_readout": "#b45309", "AP1": "#0f766e", "NFAT": "#0891b2",
}


def rhs(y, ymax, tau, w, n, ec50):
    return odes.ODEfunc(0.0, np.clip(y, 0.0, ymax), ymax, tau, w, n, ec50)


def find_fixed_point(y0, ymax, tau, w, n, ec50):
    solution = solve_ivp(
        lambda t, y: rhs(y, ymax, tau, w, n, ec50), (0.0, 300.0), y0,
        method="LSODA", rtol=RTOL, atol=ATOL,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    y_star = np.clip(solution.y[:, -1], 0.0, ymax)
    residual = float(np.max(np.abs(rhs(y_star, ymax, tau, w, n, ec50))))
    if residual > 1e-8:
        raise RuntimeError(f"Fixed point residual too large: {residual:.3e}")
    return y_star, residual


def jacobian(y_star, ymax, tau, w, n, ec50):
    size = y_star.size
    result = np.zeros((size, size))
    for column in range(size):
        step = 1e-6 * max(1.0, abs(y_star[column]))
        plus = y_star.copy()
        minus = y_star.copy()
        plus[column] += step
        minus[column] -= step
        result[:, column] = (rhs(plus, ymax, tau, w, n, ec50) - rhs(minus, ymax, tau, w, n, ec50)) / (2.0 * step)
    return result


def simulate_pulse(y_star, source, amplitude, ymax, tau, w, n, ec50):
    def forced(_t, y):
        derivative = rhs(y, ymax, tau, w, n, ec50)
        derivative[source] += amplitude
        return derivative

    pulse_time = np.arange(0.0, PULSE_DURATION + 0.5 * SAMPLE_STEP, SAMPLE_STEP)
    pulse = solve_ivp(forced, (0.0, PULSE_DURATION), y_star, t_eval=pulse_time, method="LSODA", rtol=RTOL, atol=ATOL)
    if not pulse.success:
        raise RuntimeError(pulse.message)
    post_time = np.linspace(PULSE_DURATION, POST_PULSE_END, int(round((POST_PULSE_END - PULSE_DURATION) / SAMPLE_STEP)) + 1)
    release = solve_ivp(
        lambda t, y: rhs(y, ymax, tau, w, n, ec50), (PULSE_DURATION, POST_PULSE_END), pulse.y[:, -1],
        t_eval=post_time, method="LSODA", rtol=RTOL, atol=ATOL,
    )
    if not release.success:
        raise RuntimeError(release.message)
    time = np.concatenate((pulse_time, post_time[1:]))
    trajectory = np.vstack((pulse.y.T, release.y.T[1:]))
    return time, np.clip(trajectory, 0.0, ymax)


def longest_run(mask):
    longest = 0
    run = 0
    for active in mask:
        run = run + 1 if active else 0
        longest = max(longest, run)
    return longest * SAMPLE_STEP


def score_trajectory(time, trajectory, y_star, source):
    release_index = int(round(PULSE_DURATION / SAMPLE_STEP))
    post_time = time[release_index:]
    deviation = np.abs(trajectory[release_index:] - y_star)
    responder = deviation >= DEVIATION_THRESHOLD
    responder[:, source] = False
    durations = np.array([longest_run(responder[:, index]) for index in range(y_star.size)])
    persistent = durations >= MIN_RESPONSE_DURATION
    breadth = int(np.sum(persistent))
    active_breadth = np.sum(responder, axis=1)
    cascade = active_breadth >= MIN_CASCADE_RESPONDERS
    return {
        "breadth": breadth,
        "persistence": float(longest_run(cascade)),
        "responder_time": float(np.trapezoid(active_breadth, post_time)),
        "post_release_gain": float(np.max(np.linalg.norm(trajectory[release_index:] - y_star, axis=1)) / np.linalg.norm(trajectory[release_index] - y_star)),
        "post_release_peak_time": float(post_time[np.argmax(np.linalg.norm(trajectory[release_index:] - y_star, axis=1))]),
        "persistent_targets": persistent,
    }


def make_examples(species, y_star, examples):
    source = "TGFB"
    time, trajectory = examples[source]
    deviation = trajectory - y_star
    source_index = species.index(source)
    nox_index = species.index("NOX")
    ros_index = species.index("ROS")
    shown = time <= 5.0

    fig, (axis, phase_axis) = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"wspace": 0.32})
    axis.plot(time[shown], deviation[shown, source_index], color=COLORS[source], lw=2.2, label=source)
    for target in EXAMPLES[source]:
        color = COLORS.get(target, COLORS.get(f"{target}_readout", "#334155"))
        axis.plot(time[shown], deviation[shown, species.index(target)], color=color, lw=1.5, label=target)
    axis.axvspan(0.0, PULSE_DURATION, color="#d1d5db", alpha=0.7, lw=0)
    axis.axhline(0.0, color="#9ca3af", lw=0.7)
    axis.set_xlim(0.0, 5.0)
    axis.set_xlabel("Time (hours)", fontsize=11.5)
    axis.set_ylabel(r"Deviation from $y^*$", fontsize=11.5)
    axis.grid(axis="y", color="#e5e7eb", lw=0.6)
    axis.legend(frameon=False, fontsize=9.8, ncol=3, loc="upper right")
    axis.set_title("(A) TGFB-pulse response", fontsize=12, fontweight="bold", pad=8)
    axis.tick_params(labelsize=11)
    axis.spines[["top", "right"]].set_visible(False)

    phase_color = "#c62828"
    nox_deviation = deviation[shown, nox_index]
    ros_deviation = deviation[shown, ros_index]
    phase_axis.plot(
        nox_deviation, ros_deviation, color=phase_color,
        lw=2.4, solid_capstyle="round", zorder=2,
    )
    release_index = int(round(PULSE_DURATION / SAMPLE_STEP))
    phase_axis.scatter(
        deviation[release_index, nox_index], deviation[release_index, ros_index],
        s=58, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7, zorder=5,
        label="Pulse ends (0.2 h)",
    )
    for arrow_end in (130, 260, 540):
        arrow_start = arrow_end - 18
        phase_axis.annotate(
            "", xy=(nox_deviation[arrow_end], ros_deviation[arrow_end]),
            xytext=(nox_deviation[arrow_start], ros_deviation[arrow_start]),
            arrowprops={"arrowstyle": "->", "color": phase_color, "lw": 1.6,
                        "mutation_scale": 14},
            zorder=4,
        )
    phase_axis.set_xlabel(r"NOX$-$NOX$^*$", fontsize=11.5)
    phase_axis.set_ylabel(r"ROS$-$ROS$^*$", fontsize=11.5)
    phase_axis.set_title("(B) NOX--ROS trajectory", fontsize=12, fontweight="bold", pad=8)
    phase_axis.grid(color="#e5e7eb", lw=0.6)
    phase_axis.spines[["top", "right"]].set_visible(False)
    phase_axis.tick_params(labelsize=11)
    phase_axis.legend(frameon=False, fontsize=9.2, loc="best")
    fig.tight_layout()
    fig.savefig("perturbation_examples.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def make_combined_rank_figure(rows, linear_scores, species):
    """Compare nonlinear cascade measures with the linearized transient ranking.

    Display the fifteen highest-ranked species by nonlinear cascade duration.  Ordering all panels by nonlinear duration makes agreement
    and small rank differences directly visible without implying that the
    three metrics have common units.
    """
    selected = sorted(
        rows,
        key=lambda row: (-row["persistence_primary"], -row["responder_time_primary"]),
    )[:15]
    shown = list(reversed(selected))
    y = np.arange(len(shown))
    linear_values = [linear_scores[species.index(row["species"])] for row in shown]

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 7.0), sharey=True)
    panels = (
        (axes[0], [row["breadth_primary"] for row in shown], "#2563eb",
         "(A) Breadth\nfull nonlinear model", "Post-pulse responders"),
        (axes[1], [row["persistence_primary"] for row in shown], "#b91c1c",
         "(B) Duration\nfull nonlinear model", "Transient-cascade duration (h)"),
        (axes[2], linear_values, "#7c3aed",
         "(C) Amplification\nlinearized model", r"Deviation norm at 0.5 h"),
    )
    for axis, values, color, title, xlabel in panels:
        axis.barh(y, values, color=color, height=0.68)
        axis.set_title(title, fontsize=10, fontweight="bold", pad=8)
        axis.set_xlabel(xlabel)
        axis.grid(axis="x", color="#d1d5db", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [row["species"] for row in shown])
    axes[0].set_ylabel("Perturbed species")
    axes[2].axvline(1.0, color="#6b7280", linewidth=0.9, zorder=0)
    axes[2].text(1.0, -0.85, "initial norm", ha="center", va="top", fontsize=8, color="#4b5563")
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.15, top=0.88, wspace=0.34)
    fig.savefig("transient_cascade_rankings_comparison_revised_v1.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def screen_linearized_single_node_responses(jac, species):
    final_states = np.zeros((len(species), len(species)))
    for source in range(len(species)):
        initial = np.zeros(len(species))
        initial[source] = 1.0
        solution = solve_ivp(
            lambda _t, state: jac @ state,
            (0.0, PROPAGATOR_TIME), initial, t_eval=[PROPAGATOR_TIME],
            method="DOP853", rtol=RTOL, atol=ATOL,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        final_states[:, source] = solution.y[:, -1]
    scores = np.linalg.norm(final_states, axis=0)
    order = np.argsort(scores)[::-1]

    top = order[:10]
    fig, axis = plt.subplots(figsize=(6.7, 4.5))
    shown = top[::-1]
    axis.barh(np.arange(len(shown)), scores[shown], color="#7c3aed", height=0.70)
    axis.axvline(1.0, color="#9ca3af", lw=0.9)
    axis.set_yticks(np.arange(len(shown)), [species[index] for index in shown])
    axis.set_xlabel(r"$\|\delta\mathbf{y}(0.5)\|$ for $\delta\mathbf{y}(0)=\mathbf{e}_i$")
    axis.grid(axis="x", color="#d1d5db", lw=0.7)
    axis.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("linearized_single_node_ranking.png", dpi=450, bbox_inches="tight")
    plt.close(fig)
    return final_states, scores, order


def main():
    OUT.mkdir(exist_ok=True)
    species, y0, ymax, tau, w, n, ec50 = params.loadParams()
    y_star, residual = find_fixed_point(y0, ymax, tau, w, n, ec50)
    jac = jacobian(y_star, ymax, tau, w, n, ec50)
    commutator = jac @ jac.T - jac.T @ jac
    symmetric = 0.5 * (jac + jac.T)
    eigenvalues = np.linalg.eigvals(jac)

    amplitude_scores = {amplitude: [] for amplitude in AMPLITUDES}
    examples = {}
    for source, name in enumerate(species):
        for amplitude in AMPLITUDES:
            time, trajectory = simulate_pulse(y_star, source, amplitude, ymax, tau, w, n, ec50)
            amplitude_scores[amplitude].append(score_trajectory(time, trajectory, y_star, source))
            if amplitude == PRIMARY_AMPLITUDE and name in EXAMPLES:
                examples[name] = (time, trajectory)
        primary = amplitude_scores[PRIMARY_AMPLITUDE][source]
        print(f"{source + 1:2d}/{len(species)} {name:12s} breadth={primary['breadth']:2d} persistence={primary['persistence']:.3f} gain={primary['post_release_gain']:.3f}", flush=True)

    rows = []
    for source, name in enumerate(species):
        primary = amplitude_scores[PRIMARY_AMPLITUDE][source]
        row = {
            "rank_breadth": None, "rank_persistence": None, "species_index": source, "species": name,
            "breadth_primary": primary["breadth"], "persistence_primary": primary["persistence"],
            "responder_time_primary": primary["responder_time"], "post_release_gain_primary": primary["post_release_gain"],
            "post_release_peak_time_primary": primary["post_release_peak_time"],
            "persistent_targets_primary": ";".join(species[index] for index in np.flatnonzero(primary["persistent_targets"])),
        }
        for amplitude in AMPLITUDES:
            tag = f"{amplitude:.2f}".replace(".", "p")
            row[f"breadth_A_{tag}"] = amplitude_scores[amplitude][source]["breadth"]
            row[f"persistence_A_{tag}"] = amplitude_scores[amplitude][source]["persistence"]
        rows.append(row)
    breadth_order = sorted(range(len(rows)), key=lambda index: (-rows[index]["breadth_primary"], -rows[index]["responder_time_primary"]))
    persistence_order = sorted(range(len(rows)), key=lambda index: (-rows[index]["persistence_primary"], -rows[index]["responder_time_primary"]))
    for rank, index in enumerate(breadth_order, start=1):
        rows[index]["rank_breadth"] = rank
    for rank, index in enumerate(persistence_order, start=1):
        rows[index]["rank_persistence"] = rank

    with (OUT / "all_species_pulse_response.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    make_examples(species, y_star, examples)
    linear_final_states, linear_scores, linear_order = screen_linearized_single_node_responses(jac, species)
    make_combined_rank_figure(rows, linear_scores, species)

    diagnostics = {
        "fixed_point_residual_inf_norm": residual,
        "leading_eigenvalue_real": float(np.max(eigenvalues.real)),
        "commutator_frobenius_norm": float(np.linalg.norm(commutator, "fro")),
        "commutator_relative_norm": float(np.linalg.norm(commutator, "fro") / np.linalg.norm(jac, "fro") ** 2),
        "numerical_abscissa": float(np.max(np.linalg.eigvalsh(symmetric))),
        "pulse_amplitude": PRIMARY_AMPLITUDE,
        "pulse_duration": PULSE_DURATION,
        "deviation_threshold": DEVIATION_THRESHOLD,
        "minimum_response_duration": MIN_RESPONSE_DURATION,
        "minimum_cascade_responders": MIN_CASCADE_RESPONDERS,
        "linearized_screen_time": PROPAGATOR_TIME,
        "top_ten_linearized_single_node_responses": [
            {"species": species[index], "response_norm": float(linear_scores[index])}
            for index in linear_order[:10]
        ],
        "top_ten_breadth": [rows[index] for index in breadth_order[:10]],
        "top_ten_persistence": [rows[index] for index in persistence_order[:10]],
        "n_sources_post_release_gain_gt_1p01": int(sum(row["post_release_gain_primary"] > 1.01 for row in rows)),
    }
    (OUT / "summary.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    np.savez(OUT / "linear_analysis.npz", y_star=y_star, jacobian=jac, linear_final_states=linear_final_states, linear_scores=linear_scores)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
