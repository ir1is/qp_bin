# Clean-lattice BdG benchmarks

Three focused calculations on a clean square lattice connect real-space
Bogoliubov–de Gennes diagonalization with independent momentum-space BCS
references. Python scripts, figures and data labels are in English.

All three projects use periodic boundaries, nearest-neighbour hopping
\(-t\), zero onsite potential and \(\mu=0\), with \(t=a=1\) and \(T=0\).
The DOS is normalized per site and per spin. Project 3 uses pairing-only
mean field, without a separate Hartree term.

| Project | Pairing field | Main result |
|---|---|---|
| [1. Clean normal-state DOS](01_clean_dos/) | \(\Delta=0\) | Real-space electron DOS matches the exact finite momentum grid. |
| [2. Homogeneous finite-gap DOS](02_homogeneous_dos/) | Prescribed uniform \(\Delta_0\) | BdG/BCS comparison with Gaussian and Lorentzian broadening at equal FWHM. |
| [3. Self-consistent gap and finite sizes](03_gap_fss/) | Every \(\Delta_i\) is updated | Gap versus attraction, independent BCS checks, and a diagnostic \(1/L\) fit. |

## Setup and local commands

Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
python 01_clean_dos/clean_square_bdg_dos.py --size 20 --eta 0.12
python 02_homogeneous_dos/homogeneous_bdg_dos.py --size 20 --tc-energy 0.10 --fwhm 0.04
cd 03_gap_fss
python clean_gap_fss.py prepare --preset local --run-dir runs/local-001
python clean_gap_fss.py run --run-dir runs/local-001
python clean_gap_fss.py analyze --run-dir runs/local-001
```

DOS output paths are relative to the terminal's current directory. Each new
DOS calculation requires a new output directory; use `--out` to choose one.
Project 3's [README](03_gap_fss/README.md) includes Padobran/PBS commands.
Enter `03_gap_fss/` before using `bash hpc/submit.sh ...`.

## Included figures

### 1. Normal limit

![Clean normal-state electron DOS](01_clean_dos/example_L20/clean_bdg_dos.png)

### 2. Prescribed homogeneous gap

![Gaussian and Lorentzian finite-gap electron DOS](02_homogeneous_dos/example_L20/homogeneous_bdg_dos.png)

### 3. Self-consistent pairing

![Self-consistent gap versus attraction](03_gap_fss/runs/verified-hpc/analysis/gap_vs_U.png)

![Finite-size analysis](03_gap_fss/runs/verified-hpc/analysis/finite_size.png)

## Numerical checks and interpretation

Projects 1 and 2 include `checks.json` alongside their figures. Project 3
contains the supplied 20-case HPC records, their original plan, a
[summary table](03_gap_fss/runs/verified-hpc/analysis/summary.csv) and
[checks and fits](03_gap_fss/runs/verified-hpc/analysis/checks_and_fits.json).
The two project-3 PNGs were redrawn from those saved results; no HPC values
were changed for the new presentation.

The real-space self-consistent gaps agree with independent finite-system BCS
roots to approximately \(1.30\times10^{-9}t\) across the supplied run.
The thermodynamic reference is a separate BCS integral over the exact square-lattice
DOS. The requested fit \(\Delta_L=\Delta_\infty^{\rm fit}+a/L\) is a
diagnostic extrapolation. Its deviation from that reference is largest at
weak attraction; it must not be treated as an established scaling law.

Run the existing physical regression checks:

```bash
cd 03_gap_fss
python -m unittest discover -s tests -v
```

To regenerate only the archived HPC figures with the current plot styling:

```bash
python clean_gap_fss.py replot --run-dir runs/verified-hpc
```

The project READMEs give the equations, conventions and source references,
including Zhu, Annett, Arovas, and Langmann & Lenells.
