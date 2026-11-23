# Project 2 — Homogeneous finite-gap electron DOS

One prescribed uniform pairing field, one real-space diagonalization, and
one figure with two panels. This project compares Gaussian and Lorentzian
broadening while checking real-space BdG against the exact finite-grid BCS
solution. There is no self-consistency loop.

## Run

From this directory, with Python >= 3.10:

```bash
python -m pip install -r requirements.txt
python homogeneous_bdg_dos.py --size 20 --tc-energy 0.10 --fwhm 0.04
```

The default output directory is `output/homogeneous_bdg_L20/`. It contains
`homogeneous_bdg_dos.png` and `checks.json`. For another run, choose a new
directory using `--out output/another-run`. The bundled example is in
[`example_L20/`](example_L20/).

## Model and prescribed gap

There are \(N_s=L^2\) sites, one orbital and two possible spin states per
site, with periodic boundaries and nearest-neighbour hopping \(-t\).
Here \(t=a=1\), \(W_i=\mu=0\), and \(T=0\).

The input `--tc-energy` means \(k_BT_c/t\). It prescribes

\[
\Delta_0=\frac{3.52}{2}k_BT_c.
\]

The default is \(\Delta_0/t=0.176\). The weak-coupling BCS ratio is taken
from Annett, *Superconductivity, Superfluids and Condensates* (2004),
printed p. 143, Eq. (6.93). It is an explicit parameter choice here:
the script does not determine a microscopic attraction, a self-consistent
gap, or the transition temperature of this finite square lattice.

The real-space matrix is

\[
B=\begin{pmatrix}h&\Delta_0 I\\\Delta_0 I&-h^*\end{pmatrix},
\qquad h_{ij}=-t\,\mathbf1_{\{i,j\;\mathrm{NN}\}}.
\]

Source: Zhu, *Bogoliubov–de Gennes Method and Its Applications* (2016),
Eq. (2.44), printed p. 43. The matrix is real in this calculation.

## Independent finite-grid BCS reference

For \(q_\nu=2\pi m_\nu/L\), \(m_\nu=0,\ldots,L-1\):

\[
\xi_{\mathbf q}=-2t(\cos q_x+\cos q_y),\qquad
E_{\mathbf q}=\sqrt{\xi_{\mathbf q}^2+\Delta_0^2},
\]

\[
|u_{\mathbf q}|^2=\frac12\left(1+\frac{\xi_{\mathbf q}}{E_{\mathbf q}}\right),
\qquad
|v_{\mathbf q}|^2=\frac12\left(1-\frac{\xi_{\mathbf q}}{E_{\mathbf q}}\right).
\]

Sources: Zhu, Eqs. (2.126), (2.130)–(2.137); Annett,
printed p. 138, Eqs. (6.57)–(6.60). Both approaches use the same finite
\(L\times L\) system.

## Electron DOS and broadening

The reference electron DOS per site and per spin is

\[
\rho_e(\omega)=\frac1{N_s}\sum_{\mathbf q}
\left[|u_{\mathbf q}|^2\delta_D(\omega-E_{\mathbf q})
+|v_{\mathbf q}|^2\delta_D(\omega+E_{\mathbf q})\right].
\]

Source of the local spectral expression: Zhu, Eq. (1.77), printed p. 21,
or its lattice version, Eq. (2.47). The expression above is its spatial
average. The real-space implementation equivalently sums the electron-block
weights over the full signed BdG spectrum, including both particle-hole
partners. The full-axis integral is one.

The numerical kernels are

\[
G_\sigma(z)=\frac{e^{-z^2/(2\sigma^2)}}{\sqrt{2\pi}\sigma},
\qquad
L_\Gamma(z)=\frac1\pi\frac{\Gamma}{z^2+\Gamma^2}.
\]

The Lorentzian appears explicitly in Zhu, Eq. (1.76). An identical normalized
Gaussian kernel is implemented in the official
[ASE DOS source](https://docs.ase-lib.org/_modules/ase/spectrum/dosdata.html).

For a common full width at half maximum \(w\):

\[
\sigma=\frac{w}{2\sqrt{2\ln2}},\qquad\Gamma=\frac w2.
\]

At \(w/t=0.04\), \(\sigma/t\simeq0.01699\) and \(\Gamma/t=0.02000\).
The kernels have the same central width and different tails. Their widths
are numerical plotting choices; the unbroadened eigenenergies stay fixed.

## Reading the figure

- Each panel compares real-space electron DOS with the BCS reference.
- The grey curve is the normal state at \(\Delta=0\).
- The Gaussian and Lorentzian panels use the same FWHM.
- Lorentzian tails produce visible weight inside the true spectral gap.
  Such tails do not establish physical in-gap eigenstates.
- The plot is a zoom around zero. Its finite-window area is generally less
  than the full-axis spectral weight of one.

`checks.json` records spectrum agreement, particle-hole symmetry,
eigenpair residuals, spectral-weight normalization, both-spin filling, the
actual spectral gap, and the two broadened DOS comparisons.
