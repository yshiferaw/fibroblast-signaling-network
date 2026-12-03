"""Recompute all eight manuscript figures from the included model."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent

def run(label, code):
    print(label, flush=True)
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", PYTHONPATH=str(ROOT / "src"))
    start = time.monotonic()
    log = ROOT / "logs" / (label + ".log")
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run([sys.executable, "-u", "-c", code], cwd=ROOT / "output",
                                env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label} failed; see {log}")
    print(f"  finished in {time.monotonic()-start:.1f} s", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold-check", action="store_true")
    args = parser.parse_args()
    for folder in ("output", "logs"):
        (ROOT / folder).mkdir(exist_ok=True)
    run("01_cycle_analysis", "import make_cycle_figures as m; m.main()")
    run("02_spectrum_links_localization", "import make_publication_figures as m; m.setup_plot_style(); species,residual,jac,evals,right,left=m.compute_context(); rows=m.link_rows(species,jac,right,left); m.make_spectrum(evals); m.make_cycle_localization_figure(species,jac,evals,rows)")
    run("03_network", "import make_key_links_network_revised_v1 as m; m.main()")
    run("04_nonlinear_linear_transients", "import analyze_perturbation_response as m; m.main()")
    if args.threshold_check:
        run("05_threshold_robustness", "import check_cascade_threshold_robustness as m; m.main()")
    run("06_verification", "import verify_outputs as m; m.main()")
    print("All eight figures regenerated. See output/verification_report.json.", flush=True)

if __name__ == "__main__":
    main()
