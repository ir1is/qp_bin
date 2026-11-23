# Project 3 — Self-consistent pairing and finite-size analysis

This project has one purpose: verify that the real-space self-consistency
algorithm reproduces the homogeneous BCS solution for the same finite square
lattice, then examine its approach to the infinite-lattice result.

All scripts, figure labels and numerical records are in English. The analysis
creates **two PNG figures**. There are no DOS plots, pairing maps or phase sweeps.

## Fixed physical setup

- Clean square lattice, one orbital and two spin states per site.
- Periodic boundaries; even side length L; N_s = L^2 sites.
- Nearest-neighbour hopping -t; t = 1; lattice spacing a = 1.
- Onsite energy W_i = 0, chemical potential mu = 0, temperature T = 0.
- Local attractive interaction -U n_up n_down; **U is a positive attraction strength**.
- Pairing-only mean field. There is no separate Hartree density channel.
- A positive uniform initial field selects the real homogeneous pairing branch.
  The solver updates every Delta_i independently; it does not impose the spatial
  mean after an iteration.

Here mu=0 is the chemical potential in the stated pairing-only Hamiltonian.
If a Hartree term is retained, the relation to the physical chemical potential
changes. This code does not compute competing charge order or phase stiffness.
The purpose is validation of the specified BdG mean-field algorithm.

## Run locally first (VS Code terminal)

Python >= 3.10 is required. Reuse a working BdG environment if available.
Otherwise, on Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe clean_gap_fss.py check-env
.\.venv\Scripts\python.exe clean_gap_fss.py prepare --preset local --run-dir runs/local-001
.\.venv\Scripts\python.exe clean_gap_fss.py run --run-dir runs/local-001
.\.venv\Scripts\python.exe clean_gap_fss.py analyze --run-dir runs/local-001
```

Linux/macOS, with the desired environment activated:

```bash
python clean_gap_fss.py prepare --preset local --run-dir runs/local-001
python clean_gap_fss.py run --run-dir runs/local-001
python clean_gap_fss.py analyze --run-dir runs/local-001
```

The local preset uses L = [4, 6, 8, 12] and U/t = [0.5, 1, 2, 3].
It is a small validation run. The larger preset extends the size range.

## Run on Padobran (PuTTY / SSH)

Upload and unpack this project as, for example,
`/beegfs/home/imatkovi/projects/bdg-gap-fss`. Reuse the **existing** working BdG
virtual environment. No new bootstrap job or compute-node pip installation
is needed when that environment is available.

```bash
cd /beegfs/home/imatkovi/projects/bdg-gap-fss
module load utils/python/3.12.2
export BDG_PYTHON=/beegfs/home/imatkovi/projects/bdg-aa-hpc/.venv/bin/python
"$BDG_PYTHON" clean_gap_fss.py check-env
bash hpc/submit.sh run gap-fss-001
qstat -t -u "$USER"
bash hpc/submit.sh status gap-fss-001
```

The hpc preset uses L = [8, 12, 16, 24, 32] and U/t = [0.5, 1, 2, 3]:
**20 independent real-space self-consistency jobs**. Each job receives four
CPU cores and 8 GB, with at most two cases running concurrently by default.
The two-hour walltime is a resource request, not a runtime prediction.

When status reports `Verified: 20/20; missing: 0; failed: 0`:

```bash
bash hpc/submit.sh analyze gap-fss-001
qstat -u "$USER"
ls -lh runs/gap-fss-001/analysis/
```

The analysis is a queued job. Its directory appears when that job runs and
finishes successfully. Its log is `logs/analyze-JOBID.log`.
Individual worker logs are `logs/case-JOBID.log`.

If the existing Python environment is elsewhere, change only BDG_PYTHON to
its actual absolute path. The submission script checks the interpreter and
dependencies **before** submitting a job.

Custom example, keeping the same small U set:

```bash
bash hpc/submit.sh run gap-fss-002 --sizes 8 12 16 24 32 40 --fit-last 4
```

To retry missing/failed cases after the previous array has ended:

```bash
bash hpc/submit.sh submit gap-fss-001
```

Verified cases are skipped. A run plan is immutable: changing the Python
script or physical parameters requires a new run ID. This prevents mixing
results from different algorithms in one scaling plot.

Optional resource settings, before submission:

```bash
export BDG_CONCURRENCY=2
export BDG_THREADS=4
```

## The calculation on paper

### 1. Normal-state matrix

Number the sites using i = x + L y. The normal matrix is

\[
h_{ij}=-t\,\mathbf{1}_{\{i,j\text{ nearest neighbours}\}},\qquad h_{ii}=0.
\]

The attractive interaction is

\[
\hat H_{\rm int}=-U\sum_i n_{i\uparrow}n_{i\downarrow},\qquad U>0.
\]

With P_i=c_{i down} c_{i up} and the convention
Delta_i=-U <P_i>, pairing-channel mean-field decoupling gives the off-diagonal
pair field used below. References: Zhu (2016), Eq. (2.37) for the interaction,
Eqs. (2.42), (2.44) for the normal block and reduced lattice BdG equations.

### 2. Guess a field, solve BdG, and calculate the field again

For a trial real field, build and diagonalize

\[
\mathcal B[\Delta]=
\begin{pmatrix}h&D\\D&-h\end{pmatrix},\qquad
D_{ij}=\Delta_i\delta_{ij},\qquad
\mathcal B\binom{u_n}{v_n}=E_n\binom{u_n}{v_n}.
\]

The matrix has 2L^2 rows. Every eigenvector describes the whole lattice.
The self-consistency equation, using the entire signed spectrum of this one
reduced spin block, is

\[
\Delta_i^{\rm rhs}=
\frac U2\sum_{n=1}^{2N_s}u_{in}v_{in}^{*}
\tanh\!\left(\frac{E_n}{2k_BT}\right).
\]

At T=0 it becomes

\[
\boxed{\Delta_i^{\rm rhs}=
\frac U2\sum_{n=1}^{2N_s}u_{in}v_{in}^{*}\operatorname{sgn}(E_n).}
\]

Equivalently, for the gapped solution:

\[
\Delta_i^{\rm rhs}=U\sum_{E_n>0}u_{in}v_{in}^{*}.
\]

Source: Zhu, printed p. 43, Eqs. (2.44) and (2.46), followed by the explicit
T->0 limit. Our real matrices permit direct multiplication of real u and v.
The two equivalent sums are compared numerically as a factor-of-two check.

Use a mixed update to approach the fixed point:

\[
\Delta_i^{(m+1)}=(1-\alpha)\Delta_i^{(m)}
+\alpha\Delta_i^{\rm rhs},\qquad\alpha=0.8.
\]

The stopping test uses the **unmixed** difference:

\[
r=\max_i|\Delta_i^{\rm rhs}-\Delta_i|
\leq\text{atol}+\text{rtol}\max_i|\Delta_i|.
\]

Mixing and tolerances are numerical choices. The field in the result is the
same field that generated the returned eigenpairs.

### 3. An independent finite-system BCS reference

For the homogeneous clean system, the Fourier basis gives

\[
\xi_{\boldsymbol q}=-2t(\cos q_x+\cos q_y),\qquad
q_x,q_y=\frac{2\pi m}{L},\quad m=0,\ldots,L-1,
\]

\[
E_{\boldsymbol q}=\sqrt{\xi_{\boldsymbol q}^{\,2}+\Delta^2},\qquad
u_{\boldsymbol q}v_{\boldsymbol q}^{*}=\frac{\Delta}{2E_{\boldsymbol q}}.
\]

Substitution into self-consistency, including the Fourier normalization
1/N_s and cancelling the nonzero Delta, gives

\[
\boxed{1=\frac{U}{2L^2}\sum_{q_x,q_y}
\frac{1}{\sqrt{\xi_{\boldsymbol q}^{\,2}+\Delta^2}}.}
\]

This is the BCS gap equation for the **same finite lattice**. It is solved by
scalar root finding in `finite_bcs_gap()`. Its solution is never used as the
initial field or target in the real-space solver.

References: Annett, printed pp. 138-139, Eqs. (6.57)-(6.63): the 2x2 matrix,
quasiparticle energy, coherence product and BCS gap equation. These equations
are adapted to the onsite interaction U/N_s on our entire lattice band.
Annett subsequently uses a phonon-shell interaction and a constant DOS;
those further approximations are different from this project's band model.

In the clean homogeneous branch, Delta_i is uniform. We save its spatial
mean as Delta(U,L) and explicitly verify the small spatial spread.

### 4. The infinite-system reference and a closed-form BCS asymptote

Taking L to infinity changes the finite sum into a Brillouin-zone integral:

\[
\frac1U=\frac{1}{(2\pi)^2}\int_{-\pi}^{\pi}\!dq_x
\int_{-\pi}^{\pi}\!dq_y\,
\frac{1}{2\sqrt{\xi_{\boldsymbol q}^{\,2}+\Delta_\infty^2}}.
\]

Equivalently, use the exact square-lattice DOS per site, per spin:

\[
\rho_0(\epsilon)=\frac{1}{2\pi^2t}
K\!\left(1-\frac{\epsilon^2}{16t^2}\right),\qquad |\epsilon|<4t,
\]

where K is written with the elliptic **parameter** m, not the modulus sqrt(m).
The implemented integral, using the even DOS and t=1, is

\[
\boxed{\frac1U=\int_0^4
\frac{\rho_0(\epsilon)}{\sqrt{\epsilon^2+\Delta_\infty^2}}\,d\epsilon.}
\]

`bulk_bcs_gap()` evaluates this integral and finds its root. It does not replace
infinity by a particular large finite L. The substitution
epsilon = Delta sinh(s) handles the integrable logarithmic DOS singularity.

Sources: Arovas, *Electronic Band Structure of Crystals*, Sec. 4.2.1,
Eqs. (4.40)-(4.42), printed p. 12, for the square-lattice DOS. His K uses
the modulus; the code explicitly converts to SciPy's parameter convention.
Langmann & Lenells (2026), Eqs. (1.2)-(1.3), (2.1)-(2.2), give exactly the
half-filled square-band gap integral. Their Sec. 1.2 explicitly states that
the same equation determines the attractive-model BCS superconducting gap.

For this band at half filling, the weak-coupling closed-form asymptote is

\[
\boxed{\frac{\Delta_\infty}{t}\sim
32\exp\!\left[-2\pi\sqrt{\frac{t}{U}}\right],\qquad U/t\to0^+.}
\]

Source: Langmann & Lenells, Theorem 1.1, restoring t using their stated
scaling Delta(U,t)=t Delta(U/t,1). A grey dash-dot line shows this formula only
over the sampled low-coupling range U/t <= 1. Its asymptotic nature matters;
the numerical BCS integral remains the reference across the full U range.

The familiar constant-DOS expression Delta=2 E_c exp[-1/(rho(0)U)] assumes
a finite approximately constant rho near mu and a specified interaction
cutoff E_c. At mu=0 our square-lattice DOS has a van Hove singularity, so this
project uses the appropriate lattice equation and asymptote instead.
Likewise, Delta(0)=1.764 k_B T_c does not determine Delta(U) without a separate
calculation or input for T_c.

## Finite-size analysis: what the fit can establish

At each fixed U, the first panel of `finite_size.png` shows

\[
\ln[\Delta(U,L)/t]\quad\text{against}\quad\ln L.
\]

If Delta approached a positive bulk limit, this curve would eventually flatten
to ln(Delta_inf/t). A straight segment over a few small sizes can also reflect
finite-spectrum structure; it does not by itself establish critical scaling.

The second panel fits the requested ansatz using the three largest sizes:

\[
\boxed{\Delta(U,L)=\Delta_\infty^{\rm fit}(U)+\frac{a(U)}{L}.}
\]

At x=1/L=0, the fitted line gives Delta_inf_fit. Compare its square marker
with the independently computed infinite-lattice BCS star. The fit has no
statistical error bars. The JSON records the fit residual and, when possible,
the intercept obtained by adding one more size to the fit.

This 1/L correction is a **diagnostic ansatz requested for this experiment**,
not a scaling law assumed from BdG or from a textbook. Periodic boundaries do
not guarantee a leading 1/L correction.

There is a useful analytic explanation of strong finite-size effects here.
For even L, exactly M_0=2L-2 momenta satisfy xi_q=0. Their gap-equation
contribution is

\[
1=\frac{UM_0}{2L^2\Delta}
+\frac{U}{2L^2}\sum_{\xi_q\ne0}
\frac{1}{\sqrt{\xi_q^2+\Delta^2}}.
\]

In the limit U->0 at **fixed L**, the first term dominates and

\[
\Delta(U,L)\simeq\frac{UM_0}{2L^2}
=\frac{U(L-1)}{L^2}\sim\frac{U}{L}.
\]

This counting argument follows directly from the finite dispersion and gap
equation above; it is our derivation, rather than a quoted universal law.
It explains why small systems can appear to have a 1/L gap even though the
infinite-system mean-field gap is positive and exponentially small in weak U.
The limits U->0 at fixed L and L->infinity at fixed U must be distinguished.

## Exactly what is plotted and saved

The analysis folder has:

1. **gap_vs_U.png**: Delta vs U for every L. Filled points are real-space
   self-consistency; open circles are independent finite-k BCS roots.
   Black dashes show infinite-lattice BCS. Grey dash-dots show the low-U
   analytic asymptote where that comparison is displayed.
2. **finite_size.png**: the requested log plot and 1/L extrapolation in two
   panels, with one colour per U. Dotted horizontal lines in panel A are the
   corresponding infinite-lattice BCS values.
3. **summary.csv**: numerical gaps and fitted coefficients in one table.
4. **checks_and_fits.json**: validation errors, fit residuals, intercept stability
   and bulk-reference comparisons. These two data files support the figures.

Per-case JSON records live in a separate `cases/` directory for restart and
verification. Eigenvectors, large matrices and intermediate pairing maps are
not saved. U=0, if included, is checked but omitted from the logarithmic plot.

The bundled results in `runs/verified-hpc/` are the uploaded 20-case HPC run.
Its original plan, case records, CSV and checks are preserved. The two PNGs
were redrawn from those records using the current plot layout.

## Functions and the physical reasoning they implement

| Function | Role |
|---|---|
| normal_matrix | Real-space hopping matrix and periodic connectivity |
| bdg_eigenpairs | Full real-space electron-hole eigenproblem for a trial field |
| gap_rhs | Pair expectation from eigenstates; signed-spectrum factor 1/2 |
| solve_gap | Self-consistency loop and unmixed residual test |
| momentum_energies | Allowed finite-system momenta and normal dispersion |
| finite_bcs_gap | Independent BCS root for the same finite L |
| bulk_bcs_gap | Thermodynamic BCS reference from the exact lattice DOS |
| weak_coupling_gap | Closed-form low-U asymptote for this band |
| numerical_checks | Gap, spectrum, density, normalization and partner checks |
| inverse_L_fit | Requested deterministic extrapolation ansatz |
| prepare / case / status / analyze | Plan, individual jobs, completion, two figures |

## Checks and computational cost

Every case must pass the following before it can appear in a final figure:

- SCF residual meets atol + rtol max|Delta|.
- Delta agrees with the independent finite-k BCS root.
- The clean pairing field is homogeneous.
- The entire BdG spectrum matches +/-sqrt(xi_k^2+Delta^2).
- Particle-hole symmetry and sampled real-space eigenpair residuals hold.
- Electron spectral weights sum to one at every site.
- Density is one electron per site including both spins.
- Positive-energy and full-signed-spectrum gap sums agree.

The tests include the exact atomic solution Delta=U/2 at xi=0, the zero-U
limit, known L=4 degeneracies, a nonuniform initial field, a site-basis
permutation, exact zero-level counts, DOS moments and the weak-coupling
asymptote:

```bash
python -m unittest discover -s tests -v
```

For this homogeneous problem the scalar BCS method is inexpensive. The more
costly real-space calculation is intentional: it validates the matrix and
self-consistency code used later for inhomogeneous systems. Dense diagonalization
of a 2L^2 matrix costs O(L^6) per iteration and uses O(L^4) memory. At L=32
the matrix is 2048 x 2048; many such diagonalizations are required per case.
HPC distributes the independent (U,L) cases and keeps this work off the login
node. The local preset is enough to start understanding and checking the code.

## Verified references

- J.-X. Zhu, *Bogoliubov-de Gennes Method and Its Applications* (2016),
  printed p. 43, Eqs. (2.37), (2.42), (2.44), (2.46).
  DOI: https://doi.org/10.1007/978-3-319-31314-6
- J. F. Annett, *Superconductivity, Superfluids and Condensates* (2004),
  printed pp. 138-139, Eqs. (6.57)-(6.67). The finite lattice normalization
  and full-band onsite interaction are stated explicitly above.
- D. Arovas, *Electronic Band Structure of Crystals*, Sec. 4.2.1, printed
  p. 12, Eqs. (4.40)-(4.42):
  https://courses.physics.ucsd.edu/2020/Winter/physics211b/LECTURES/C04.pdf
- E. Langmann and J. Lenells, *On the mean-field antiferromagnetic gap for the
  half-filled 2D Hubbard model at zero temperature*, Letters in Mathematical
  Physics **116**, 50 (2026). Eqs. (1.2)-(1.3), Theorem 1.1, Sec. 1.2,
  Eqs. (2.1)-(2.2): https://doi.org/10.1007/s11005-026-02085-5
  Their explicit equivalence of gap equations supports the attractive BCS
  comparison; this project does not simulate an antiferromagnetic state.

## Bundled HPC results and updated figures

`runs/verified-hpc/` contains the completed run supplied for this project:
L = [8, 12, 16, 24, 32], U/t = [0.5, 1, 2, 3]. All 20 cases passed the
saved numerical checks. The original plan and per-case records retain their
original fingerprints. They have not been relabelled as a new SCF calculation.

The current script is the user's edited version, with one indentation error
in `bulk_bcs_gap()` corrected. The long figure footnotes were removed and the
second figure was retitled **Clean square lattice | finite-size analysis**.
The numerical SCF and BCS functions are unchanged from the run's source.

Open the results directly:

- [Gap versus attraction](runs/verified-hpc/analysis/gap_vs_U.png)
- [Finite-size analysis](runs/verified-hpc/analysis/finite_size.png)
- [Numerical table](runs/verified-hpc/analysis/summary.csv)
- [Checks and fitted coefficients](runs/verified-hpc/analysis/checks_and_fits.json)

To redraw only the two figures from the archived results:

```bash
python clean_gap_fss.py replot --run-dir runs/verified-hpc
```

This explicit plotting-only command accepts an archive made before comment or
plot edits, while checking that each case belongs to its saved plan. It keeps
the numerical records and CSV/JSON analysis unchanged. `status`, `run`, `case`
and `analyze` still require the script hash recorded at preparation. For new
SCF calculations with the current script, prepare a new run directory.

The maximum saved real-space/finite-BCS gap discrepancy is approximately
1.30e-9 t. This agreement validates the specified finite-system calculation.
It does not establish the accuracy of the 1/L extrapolation. The fitted bulk
gap differs from the independent infinite-lattice BCS value by about 73.3%,
18.6%, 2.11% and 0.0335% for U/t = 0.5, 1, 2 and 3 respectively. Small fit
residuals over three sizes alone therefore do not establish the bulk limit.

## Wording for the derivation notes

The factor of one half is removed by combining the equal contributions from
the particle-hole partners at +E and -E. The remaining sum runs over positive
energies only, for which sign(E) = +1. This is more precise than saying that
the factor disappears by "combining u and v".

For the finite-system BCS comparison, translation symmetry permits a uniform
pairing branch, Delta_i = Delta_L. The positive uniform initial field selects
that branch; the real-space solver nevertheless updates every site separately
and checks the resulting field's spatial spread. Pairing-only mean field is
used throughout, without a separate Hartree term.
