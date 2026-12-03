"""Check cascade-source rankings across response thresholds."""

import analyze_perturbation_response as response
import Zeigler2016_cardiac_fibroblast_params as params


THRESHOLDS = (0.001, 0.002, 0.004)


def main():
    species, y0, ymax, tau, w, n, ec50 = params.loadParams()
    y_star, _ = response.find_fixed_point(y0, ymax, tau, w, n, ec50)
    scores = {threshold: [] for threshold in THRESHOLDS}

    for source, name in enumerate(species):
        time, trajectory = response.simulate_pulse(
            y_star, source, response.PRIMARY_AMPLITUDE, ymax, tau, w, n, ec50
        )
        for threshold in THRESHOLDS:
            response.DEVIATION_THRESHOLD = threshold
            score = response.score_trajectory(time, trajectory, y_star, source)
            scores[threshold].append((name, score))

    for threshold in THRESHOLDS:
        breadth = sorted(
            scores[threshold],
            key=lambda item: (-item[1]["breadth"], -item[1]["responder_time"]),
        )[:10]
        lifetime = sorted(
            scores[threshold],
            key=lambda item: (-item[1]["persistence"], -item[1]["responder_time"]),
        )[:10]
        print(f"threshold={threshold:.3f}")
        print("breadth:", ", ".join(name for name, _ in breadth))
        print("lifetime:", ", ".join(name for name, _ in lifetime))


if __name__ == "__main__":
    main()
