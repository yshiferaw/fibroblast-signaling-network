# Verification

The full figure workflow was executed using Python 3.14.6, NumPy 2.5.2, SciPy 1.18.0, and Matplotlib 3.11.1. The bundled Python was inspected first but lacked Matplotlib, so the installed Python was used. The requirements file records the versions actually used. Installation in a fresh virtual environment has not been tested.

All eight manuscript figure assets were recomputed from the included model. Reference data are used only during verification, not to generate analysis results. All seven PNG figures matched the current manuscript references pixel for pixel in the first complete run. The network PDF was separately rendered at a common 1,400-pixel scale and visually inspected. Its comparison showed a single pixel differing by one grayscale/color level (mean absolute difference approximately 3.86e-9 on a 0–1 channel scale), with matching dimensions and appearance. PDF file bytes can differ because of creation metadata. See `logs/network_pdf_comparison.json` and the two rendered previews.

`output/verification_report.json` records checks of the forcing protocol, responses of all 91 species at amplitudes 0.05, 0.10, and 0.20, cascade breadth and duration, fixed-point residual, leading eigenvalue, numerical abscissa, linearized response norms, 2,487 simple cycles, and reconstruction of selected link sensitivities from cycle sums. Duration comparisons allow one 0.005-hour sampling interval. Norm tolerances are recorded in the verification source.

The optional threshold screen was also executed. Its full output is in `logs/05_threshold_robustness.log`. The dominant initiating species largely persist across thresholds, but exact top-ten membership and order are not invariant. Lifetime top-ten membership changes at threshold 0.004, and breadth rankings vary. Threshold robustness should therefore be interpreted as persistence of the principal initiators rather than invariance of the entire ranking. This does not change the primary-threshold figures.

Two legacy scripts generate Figure 2 with different formatting. The package uses `make_cycle_figures.py` for Figure 2, matching the manuscript image. The spectrum/localization stage does not overwrite that figure.

The package keeps full numerical logs and a SHA-256 source/reference manifest. The optional LaTeX compilation instructions are in README. The requested verification here concerns execution of the computational figure workflow.

The final assembled workflow was rerun successfully. All numerical checks passed and all seven PNGs again matched their references pixel for pixel. The included manuscript snapshot was compiled with latexmk/pdfLaTeX/BibTeX using the regenerated figure assets; the resulting PDF is `output/zeigler-revised-v1.pdf`, with the build log at `logs/07_manuscript_compile.log`.
