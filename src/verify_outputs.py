"""Verify regenerated analysis against manuscript reference data."""
from pathlib import Path
import csv
import json
import platform
import numpy as np
import scipy
import matplotlib
import matplotlib.image as mpimg
import analyze_zeigler_dynamics as az
import Zeigler2016_cardiac_fibroblast_params as params

ROOT = Path(__file__).resolve().parents[1]

def main():
    output = Path.cwd()
    reference = ROOT / "reference"
    figures = json.loads((reference / "figure_files.json").read_text())
    checks = {"eight_figures": all((output / f).is_file() and (output / f).stat().st_size > 0 for f in figures)}
    actual = json.loads((output / "perturbation_response_output/summary.json").read_text())
    expected = json.loads((reference / "data/summary.json").read_text())
    for key in ("pulse_amplitude", "pulse_duration", "deviation_threshold", "minimum_response_duration", "minimum_cascade_responders", "linearized_screen_time"):
        checks[key] = actual[key] == expected[key]
    for key in ("leading_eigenvalue_real", "numerical_abscissa"):
        checks[key] = bool(np.isclose(actual[key], expected[key], rtol=1e-7, atol=1e-9))
    checks["fixed_point_residual"] = actual["fixed_point_residual_inf_norm"] < 1e-8
    z = np.load(output / "perturbation_response_output/linear_analysis.npz")
    ref = np.load(reference / "data/linear_analysis.npz")
    checks["linear_response_norms"] = bool(np.allclose(z["linear_scores"], ref["linear_scores"], rtol=1e-6, atol=1e-8))
    rows = list(csv.DictReader((output / "perturbation_response_output/all_species_pulse_response.csv").open()))
    refrows = list(csv.DictReader((reference / "data/all_species_pulse_response.csv").open()))
    checks["all_91_sources"] = len(rows) == len(refrows) == 91
    checks["source_order"] = [r["species"] for r in rows] == [r["species"] for r in refrows]
    for key in [k for k in rows[0] if k.startswith(("breadth_", "persistence_"))]:
        checks[key] = bool(np.allclose([float(r[key]) for r in rows], [float(r[key]) for r in refrows], rtol=0, atol=0.005001))
    species,y0,ymax,tau,w,n,ec50 = params.loadParams()
    state,*_ = az.find_steady_state(y0,ymax,tau,w,n,ec50)
    jac = az.finite_difference_jacobian(state,ymax,tau,w,n,ec50)
    cycles = az.enumerate_unique_cycles(jac)
    checks["2487_cycles"] = len(cycles) == 2487
    data = json.loads((output / "zeigler4_link_cycle_analysis.json").read_text())
    checks["cycle_sum_reconstruction"] = all(abs(r["reconstruction_error"]) < 1e-9 for r in data["link_cycle_analyses"])
    comparisons = {}
    for name in figures:
        if name.endswith(".png"):
            a,b = mpimg.imread(output / name),mpimg.imread(reference / "figures" / name)
            comparisons[name] = {"same_shape": a.shape == b.shape, "identical_pixels": bool(a.shape == b.shape and np.array_equal(a,b))}
    report = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__, "checks": checks, "figure_comparisons": comparisons, "all_checks_passed": all(checks.values()), "simple_cycles": len(cycles)}
    (output / "verification_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if not all(checks.values()):
        raise RuntimeError("Numerical verification failed; see verification_report.json")

if __name__ == "__main__":
    main()
