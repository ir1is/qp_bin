# Clean square lattice: normal-limit BdG DOS check

This is a small real-space control experiment for the elementary matrix and
spectral-weight functions used in the AA BdG projects. There is one DOS figure.

Fixed physics: t=a=1, mu=0, g=0, Delta=0, W_i=0, T=0. The boundaries are
periodic, with an even number L of sites per direction. One orbital has two
spin states. The displayed electron DOS is per site and per spin.

## Run locally

Open a terminal in the extracted directory, with the existing Python environment
active, and run:

```bash
python clean_square_bdg_dos.py --size 20 --eta 0.12
```

Dependencies, if needed:

```bash
python -m pip install numpy scipy matplotlib
```

The result is `output/clean_bdg_L20/clean_bdg_dos.png`, accompanied by
`checks.json`. The output directory must be new. To repeat a run:

```bash
python clean_square_bdg_dos.py --size 20 --eta 0.12 --out output/check_again
```

The supplied `example_L20/` is a completed reference run. There is no HPC
requirement for the default 400-site, 800-dimensional BdG calculation.

## 1. Real-space input

Sites are indexed by i=x+L*y. The clean onsite potential is the zero array:

```python
W = np.zeros((L, L))
```

The normal matrix has h_ii=W_i-mu=0. Off-diagonal matrix elements are -t for
four nearest neighbours and zero otherwise. Each +x and +y bond is entered
once together with its Hermitian reverse. L>=4 keeps the neighbours distinct.

The real-space single-particle equation is

\[
(h\psi)_{x,y}=-t(\psi_{x+1,y}+\psi_{x-1,y}
                          +\psi_{x,y+1}+\psi_{x,y-1}).
\]

No quasiperiodic phase angles are needed; no additional landscape is generated
from hopping. W=0 is the chosen onsite input.

## 2. Normal state in the BdG representation

We retain the Nambu matrix structure to check its normal limit:

\[
\mathcal B=\begin{pmatrix}h&0\\0&-h^*\end{pmatrix}.
\]

The upper block contains electron-up amplitudes and the lower block hole-down
amplitudes. With Delta=0 they do not couple. Diagonalization returns the signed
energies E_alpha and the upper/lower amplitudes u_ialpha,v_ialpha. There is no
gap-equation iteration, no interaction and no phase twist.

## 3. Electron DOS from real-space eigenvectors

For each signed BdG eigenvector, its electron spectral weight is

\[
w_\alpha=\frac1{N_s}\sum_i|u_{i\alpha}|^2,
\qquad N_s=L^2,\qquad \sum_\alpha w_\alpha=1.
\]

The electron DOS is

\[
\rho_e(\omega)=\sum_{\alpha=1}^{2N_s}
w_\alpha\,\delta(\omega-E_\alpha).
\]

The code sums over both signs using these electron-block weights. Each delta
peak is plotted as a normalized Gaussian:

\[
G_\eta(z)=\frac{e^{-z^2/(2\eta^2)}}{\sqrt{2\pi}\eta},\qquad
\rho_e^{(\eta)}(\omega)=\sum_\alpha w_\alpha G_\eta(\omega-E_\alpha).
\]

Eta is an energy-resolution parameter (the Gaussian standard deviation).
Temperature remains zero. The plotted DOS includes both occupied and unoccupied
electron levels. Applying a Fermi occupation factor would instead produce an
occupied spectral density.

## 4. Independent analytical reference: BCS at Delta=0

The exact periodic square-lattice dispersion is

\[
\xi_{\mathbf k}=-2t(\cos q_x+\cos q_y)-\mu,
\qquad q_\nu=\frac{2\pi m_\nu}{L},\quad m_\nu=0,\ldots,L-1.
\]

At general uniform Delta, the positive BCS energy and coherence factors are

\[
E_{\mathbf k}=\sqrt{\xi_{\mathbf k}^2+|\Delta|^2},\qquad
u_{\mathbf k}^2=\frac12(1+\xi_{\mathbf k}/E_{\mathbf k}),\quad
v_{\mathbf k}^2=\frac12(1-\xi_{\mathbf k}/E_{\mathbf k}).
\]

The normal limit gives E_k=|xi_k|, u_k^2=1 for xi_k>0 and zero for xi_k<0,
and v_k^2=1-u_k^2. Therefore

\[
\frac1{N_s}\sum_{\mathbf k}
[u_{\mathbf k}^2\delta(\omega-E_{\mathbf k})
+v_{\mathbf k}^2\delta(\omega+E_{\mathbf k})]
=\frac1{N_s}\sum_{\mathbf k}\delta(\omega-\xi_{\mathbf k}).
\]

At xi=Delta=0, the code uses the limiting convention u^2=v^2=1/2. The two
coincident peaks then add to one electron state. This is important for an even
finite square lattice, which has exact zero-energy states.

The analytical curve uses precisely the same LxL momentum grid and the same
Gaussian broadening as the real-space result. It is a finite-system identity,
not a thermodynamic-limit DOS approximation. No input plane waves or Fourier
transform are used in the real-space numerical diagonalization.

## 5. How to read the one figure

The solid curve is the independent BCS-normal-limit reference. The open circles
are the electron DOS from real-space BdG eigenpairs. They should overlap.
Raw electronic energies lie in [-4t,4t]; Gaussian tails extend beyond the band.
The DOS is symmetric around zero and has no superconducting gap.

In an infinite square lattice the band centre has a logarithmic van Hove
singularity. At finite L the DOS is discrete. The displayed central peak is
affected by finite degeneracies and eta: it is not a superconducting coherence
peak. For L=20, 38 normal levels lie exactly at zero; their normalized electron
weight is 38/400=0.095.

## 6. Function map and checks

| Function | Purpose |
|---|---|
| `onsite_potential` | Return the clean zero onsite map. |
| `normal_matrix` | Add the real-space NN hopping and the onsite diagonal. |
| `bdg_matrix` | Construct the uncoupled electron and hole blocks. |
| `diagonalize_bdg` | Return energies and u,v amplitudes. |
| `electron_weights` | Select physical electron spectral weights. |
| `finite_k_spectrum` | Build the exact analytical finite-grid reference. |
| `bcs_normal_limit` | Apply the BCS coherence-factor limit Delta->0. |
| `gaussian_dos` | Broaden and sum weighted spectral peaks. |
| `zero_temperature_density` | Apply T=0 occupations as a separate density check. |
| `numerical_checks` | Check eigenvalues, eigenvectors, moments and DOS. |

Checks include Hermiticity; four neighbours; zero onsite and pairing blocks;
exact k-grid spectrum; electron weight sum 1; raw first moment 0 and second
moment 4t^2; band edges +/-4t; DOS integral 1; and uniform half filling.
T=0 occupations use f(E)=1 below zero, 0 above, and 1/2 in the zero-energy shell.

At mu=0 and even periodic L, normal-state particle-hole symmetry can make an
incorrect equally weighted Nambu DOS appear to have the right shape. During
development the electron projector was additionally checked against an
asymmetric spectrum, where this mistake becomes visible.

## Sources and conventions

* Ivanov, *BCS theory of superconductivity*, (5.3.3), (5.3.4), (5.3.11):
  https://people.phys.ethz.ch/~ivanov/cmt/1415/ssth-lectureBC.pdf
  — homogeneous BdG spectrum and coherence factors. The square-lattice
  dispersion is inserted into the general expressions.
* Leggett, PHYS598 Lecture 11, (7)-(8):
  https://people.physics.illinois.edu/Leggett/courses/fa2015/Lectures_Part_1/Lecture11.pdf
  — real-space BdG equations; Delta=0 decouples the components.
* Ghosal, Randeria, Trivedi, PRB 65, 014501, Eq. (7):
  https://arxiv.org/abs/cond-mat/0012304
  — electron DOS expressed in positive-energy BdG amplitudes. The code uses
  the equivalent full-signed-spectrum electron-projector representation.
* UCSD Physics 211B, Chapter 4, Eq. (4.41), printed p.12:
  https://courses.physics.ucsd.edu/2020/Winter/physics211b/LECTURES/C04.pdf
  — thermodynamic square-lattice DOS and its logarithmic band-centre singularity.
  This limiting curve is not used for the finite-system comparison.
