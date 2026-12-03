# Zeigler revised manuscript: reproducibility package

Local preparation for the revised manuscript. Nothing has been published.

This package recomputes all eight figures from the included 91-species model. It has no dependency on the parent workspace or archive folders. Reference figures and numerical data are included for comparison, but are not used as inputs to the analysis. The model equations and parameters are the computational inputs.

## Installation

Python 3.14 was used for the verified run. Create an isolated environment and install the recorded dependency versions:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py --threshold-check
```

On macOS/Linux use `.venv/bin/python` instead. The script works from any working directory. A normal run uses `python reproduce.py`; `--threshold-check` also recomputes rankings at response thresholds 0.001, 0.002, and 0.004. The full workflow performs 273 nonlinear pulse simulations plus the optional threshold screen. Progress and elapsed times appear in the terminal; detailed output goes to `logs/`. Re-running replaces generated files in `output/`, without modifying the source manuscript or reference files. No network access is used by the analysis.

## Contents

- `src/`: model equations, parameters, analysis and figure generators.
- `reproduce.py`: one entry point for the complete workflow.
- `requirements.txt`: exact numerical and plotting versions used in verification.
- `CITATION.cff`: citation metadata for the manuscript analysis.
- `reference/figures/`: figure assets from the revised manuscript at packaging time.
- `reference/data/`: saved numerical outputs used only to verify the recomputed results.
- `manuscript/`: snapshot of the revised LaTeX source and bibliography.
- `output/`: regenerated figures, numerical results, and verification report.
- `logs/`: complete execution logs, including optional threshold robustness results.
- `PROVENANCE.md`: model attribution and source history.
- `VERIFICATION.md`: verification scope and interpretation.

## Figure map

| Figure | Output in `output/` | Generator in `src/` |
|---|---|---|
| 1 | `spectra.png` | `make_publication_figures.py` |
| 2 | `ranked_signed_links_combined_Tij.png` | `make_cycle_figures.py` |
| 3 | `key_links_network_revised_v1.pdf` | `make_key_links_network_revised_v1.py` |
| 4 | `nox_ros_cycle_contributions.png` | `make_cycle_figures.py` |
| 5 | `tgfb_tgfb1r_cycle_contributions.png` | `make_cycle_figures.py` |
| 6 | `top20_abs_Tij_cycle_localization.png` | `make_publication_figures.py` |
| 7 | `perturbation_examples.png` | `analyze_perturbation_response.py` |
| 8 | `transient_cascade_rankings_comparison_revised_v1.png` | `analyze_perturbation_response.py` |

Figure 3 uses purple activating links, teal inhibitory links, and gray context links, with 10% thicker edges. Figure 8 shows 15 species ordered by nonlinear cascade duration, with integrated responder time resolving ties. Extra diagnostic plots are also generated.

## Methods and parameters

The model uses normalized activities and hours. The parameters are explicitly recorded in `Zeigler2016_cardiac_fibroblast_params.py`, including species-specific maximal activities and time constants. Figure generators for the spectrum, links, and cycles use `analyze_zeigler_dynamics.py`: integration from zero initial activity, root refinement, centered finite differences, eigenanalysis, strongly connected components, and simple directed cycle enumeration. Cycle terms use the cycle gain and complementary principal determinant; full cycle enumeration has no length cutoff.

The transient workflow independently integrates to the steady state for 300 hours, clips model inputs to the specified activity bounds, and computes a centered finite-difference Jacobian. Pulse forcing rates are 0.05, 0.10, and 0.20 normalized activity units/hour, with 0.10 primary; pulse duration is 0.20 hours. The post-pulse observation ends at simulation time 12 hours, sampled every 0.005 hours. Persistent responders exceed deviation 0.002 for at least 0.10 hours. Cascade duration requires at least three simultaneous downstream responders, excluding the perturbed source. The linearized screen uses a unit coordinate initial condition and evaluates the deviation norm after 0.5 hours. A unit initial condition is a normalization in the linear model, not a claim of a small physical displacement of one full activity unit. Integration tolerances are rtol=1e-10 and atol=1e-12. See the functions for the exact conventions.

## Numerical results and verification

`output/perturbation_response_output/` contains all 91 source responses at all three amplitudes, a JSON summary, and an NPZ file with the fixed point, Jacobian, and linearized results. `output/zeigler4_link_cycle_analysis.json` contains selected link rankings and cycle contributions. Verification checks the current protocol, all-source response measures against the manuscript reference within one sampling interval, linear response norms, fixed-point residual, leading eigenvalue, numerical abscissa, 2,487 simple cycles, and cycle-sum reconstruction. PNG pixel comparisons are reported separately because plotting versions and platforms can affect rendering.

## Optional manuscript compilation

After running the workflow, a TeX installation with `latexmk`, pdfLaTeX, BibTeX, REVTeX 4.2, and the packages named in the source is required. From `output/`, copy `../manuscript/zeigler-revised-v1.tex` and `../manuscript/zeigler-references.bib` into that folder, then run:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error zeigler-revised-v1.tex
```

The analysis itself does not require LaTeX.

## Applying the analysis to another network

Provide a parameter module returning species labels, initial activities, maximal activities, time constants, and reaction parameters, and an ODE module with the same `ODEfunc` signature. Update the imports in the analysis modules. General eigenvalue and cycle routines operate on the resulting Jacobian; the named-link cycle plots, manually arranged Figure 3 coordinates, and TGFB example must be adapted to the new network. This release reproduces the Zeigler case and is not a universal network-import interface.

## Attribution and licensing

Please cite Zeigler et al. (2016), the Netflux framework, and the present manuscript when using this analysis. See `PROVENANCE.md`. An open-source license has not been selected for this local draft, and upstream redistribution terms have not been established from the local files. No new permission grant for third-party model material is asserted here. Resolve licensing before public release.
