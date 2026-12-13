# 1D quasiperiodic pairing: Fourier analysis and finite-size scaling

Generalized Aubry–André–Harper BdG model (project 10), with periodic boundaries, (t=1), (g=1), (T=0). The three configurations use (V1,V2) = (1,0.5), (3,0.5), (1,2). The Fourier comparison uses N=2584; the size dependence is recorded in data/fss.csv.

## Main files

- `solve_fields.py`: self-consistent field generation using the solver from project 10.
- `pairing_ipr.py`: full BdG diagonalization of saved fields, pairing IPR, BdG MIPR, Fourier and spectral checks.
- `plot_results.py`: redraws Fourier and scaling plots using saved data.
- `qp_pairing_fss.pbs`: PBS submission template for analysis of archived fields or a fresh field solve.
- `data/summary.csv`: archived N=2584 run summary.
- `data/fss.csv`: finite-size numerical results.
- `data/checks.csv`: numerical validation checks and tolerances.
- `figures/fig2_1d.png`: archived single-eigenvector Fourier figure.
- `figures/ipr_fss.png`: finite-size scaling figure.

The supplementary directory retains the original PDF report, numerical fields, spectral vectors, parity and harmonic diagnostics, additional figures and the optional C++ acceleration source. These files are retained for reproducibility; they are not required reading for the main figures. In particular, `fields.npz` contains the input for the archived-field analysis and `parity.csv` is used when redrawing the scaling plot. The original files have been moved without changing their bytes.

## Reproduction

Run from this directory in a clone of the full repository (project 10 and its dependencies must remain available). Python with NumPy, SciPy and Matplotlib is required.

Redraw from archived numerical data, without diagonalization:

```bash
python3 plot_results.py --data data --out replotted
```

This produces the centered Fourier view (`centered_linear.png`), harmonic and critical-state diagnostics, and `ipr_fss.png`. The original `fig2_1d.png` is retained unchanged for the literature comparison.

Reanalyse archived self-consistent fields (requires full diagonalization):

```bash
python3 pairing_ipr.py --out results
```

This checks the residual, spectral symmetry, direct DFT, Parseval identity and other analytical references, compares against the archived HPC summary and localized Fourier data, and writes fresh scaling data and plots. Choose a new output directory if results already exists.

For a new small run:

```bash
python3 solve_fields.py --sizes 34 55 89 --out recomputed.npz
python3 pairing_ipr.py --fields recomputed.npz --no-reference --out fresh_results
```

The optional accelerated solver can be built from `supplementary/green.cpp`; pass the compiled shared library to `solve_fields.py --library`. Full BdG diagonalization is still used to check the resulting fields.

## PBS

Submit from this directory using the site's project/queue options if required. The template defaults to analysing the archived fields and writes to a new run directory. To regenerate fields first, set MODE=solve. Set PYTHON_BIN to a Python interpreter with the dependencies installed when necessary. Resource and walltime requests are starting values and may be overridden at submission. This new submission template has not been run on Padobran.

```bash
qsub qp_pairing_fss.pbs
qsub -v MODE=solve qp_pairing_fss.pbs
```

The numerical data and the two main figures are unchanged from the archived run. Degenerate-eigenspace averages and reflection parity diagnostics supplement the individual-state Fourier analysis; they are distinct observables and do not replace the original figure.
