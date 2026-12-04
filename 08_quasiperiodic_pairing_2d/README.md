# On-site quasiperiodic pairing in two directions

Each pixel represents one site of a periodic square lattice. The left panel is the imposed one-electron potential; the right panel is the magnitude of the converged on-site pairing field divided by the clean value at the same size and attraction. Both hopping amplitudes are $t$, and $U>0$ denotes the strength of the attraction. The calculation uses $\mu=T=0$ and omits the Hartree term.

![On-site potential and self-consistent pairing for L=13, U/t=3, V/t=2](L13_U3_V2.png)

## What changes from the column model?

Write $c_j=\cos(2\pi\beta_Lj)$, with $\beta_L=F_{n-1}/F_n$ and $L=F_n$. The earlier potential was $W_x(x,y)=-V c_x$. In this example it is

$$
W_{xy}(x,y)=-\frac{V}{\sqrt{2}}(c_x+c_y).
$$

A step along $x$ changes the first term; a step along $y$ changes the second. For $L=13$ we use $\beta_L=8/13$: a periodic approximant to an irrational modulation. Over these sites $\langle c_x\rangle=\langle c_y\rangle=0$, $\langle c_x^2\rangle=\langle c_y^2\rangle=1/2$, and the cross term averages to zero. Both geometries therefore have the same root-mean-square potential, $V/\sqrt{2}$. The amplitude **per direction** in the two-cosine model is also $V/\sqrt{2}$. With nearest-neighbour hopping $t$, the self-dual point of each infinite irrational **normal-state** chain is reached when $V/\sqrt{2}=2t$, i.e. $V/t=2\sqrt{2}$. The example at $V/t=2$ is below this value.

## What the real-space solver does

For site $i=x+Ly$, the normal matrix has $h_{ii}=W(x,y)-\mu$ and $h_{ij}=-t$ on nearest-neighbour bonds including the periodic boundaries. For a real trial field, $D=\mathrm{diag}(\Delta_i)$, the solver diagonalizes

$$
\mathcal H=\begin{pmatrix}h&D\\D&-h\end{pmatrix}.
$$

With 169 sites this is a $338\times338$ matrix. Starting from $\Delta_i=0.2t$, the eigenvectors supply $F_i=\sum_{E_n>0}u_{in}v_{in}^{*}$ at zero temperature. The implementation uses the equivalent full-spectrum sign sum with a factor of $1/2$. The new right-hand side is $U F_i$; the default update mixes 80% of it with 20% of the previous field. The convergence test uses the *unmixed* maximum residual. Iteration count is a numerical property, not physical time.

## Reading the example

The raw input and final field are in [L13_U3_V2.json](L13_U3_V2.json), indexed as `[y][x]`. It records the original run, including its timing.

| Quantity | Value |
|---|---:|
| Clean reference $\Delta_{\rm clean}/t$ | 0.8480343 |
| Minimum, mean, maximum of $|\Delta_i|/t$ | 0.4242337, 0.7526284, 1.0915416 |
| Mean / clean reference $R_\Delta$ | 0.8874976 |
| Effective site fraction $f_\Delta$ | 0.8135391 |
| Lowest positive BdG energy $E_{\min}/t$ | 0.68004365 |
| Iterations; maximum residual in units of $t$ | 35; $8.51\times10^{-10}$ |

Of 169 sites, 56 exceed the clean pairing amplitude and 113 lie below it. For example, $(0,0)$ has $W/t=-2.8284$ and $|\Delta|/\Delta_{\rm clean}=0.5003$. At $(4,0)$ the two cosines nearly cancel, $W/t=-0.0411$, and the pairing ratio is 1.2871. Thus local enhancement coexists with an 11.25% reduction in the spatial mean. Hopping couples neighbouring sites, so the gap equation does not reduce to a pointwise function of the on-site potential.

To measure variation of the field, define $p_i=|\Delta_i|^2/\sum_j|\Delta_j|^2$. The effective number of sites is $N_{\rm eff}=1/\sum_i p_i^2=137.49$, and $f_\Delta=N_{\rm eff}/169$. It quantifies how evenly the squared pairing amplitude is distributed; every site in the example has nonzero pairing. The energy $E_{\min}$ is the cost of the lowest single-quasiparticle excitation of the full system. It is not defined by the site with the weakest pairing.

A same-size comparison at $U/t=3$, $V/t=2$, and the same RMS potential gives $(R_\Delta,f_\Delta,E_{\min}/t)=(0.72722,0.87805,0.61851)$ for `--geometry x` versus $(0.88750,0.81354,0.68004)$ for `xy`. The two-direction case has a larger mean field and a less even distribution in this finite system. Neither geometry comparison nor a single heat map determines a bulk transition.

## Analytical and numerical checks

- **Clean finite lattice.** For $V=0$, $\xi_{\mathbf k}=-2t(\cos k_x+\cos k_y)$ with $k_j=2\pi m_j/L$. The homogeneous field solves $1/U=L^{-2}\sum_{\bf k}[2\sqrt{\xi_{\bf k}^2+\Delta_{\rm clean}^2}]^{-1}$. The built-in `validate` command recovers this result on $L=8$ (maximum error $9.0\times10^{-10}t$), compares the full and transverse-momentum solvers for an $x$-only potential, and checks transpose symmetry and RMS for $xy$.
- **Two-dimensional spectrum.** With this *additive* potential the normal Hamiltonian is separable: $h=I\otimes A+A\otimes I$, where $A$ is a one-dimensional ring with potential $-Vc_j/\sqrt2$. If its eigenvalues are $\epsilon_a$, the two-dimensional energies are $\epsilon_a+\epsilon_b$. For a uniform trial field $d$, the positive BdG energies are exactly $\sqrt{(\epsilon_a+\epsilon_b)^2+d^2}$. Independent checks at $L=13$ agreed with the respective full spectra within $3\times10^{-14}t$. The converged inhomogeneous field does not commute with $h$, so this uniform-field formula does not determine it.
- **Saved nonuniform solution.** Reconstructing the matrix from the JSON, the positive-energy eigenvectors give $\max_i|UF_i-\Delta_i|/t=8.51\times10^{-10}$. For real $h,D$ the positive BdG energies are also the singular values of $h+iD$; the smallest is $0.6800436479353t$. These two independent checks test the local fixed point and the excitation spectrum, respectively.

For an eigenstate $\psi(x,y)$, localization in both directions means that its spatial extent stays finite along both axes as the system grows. The wave-function participation ratio, or those of the two marginal probabilities $\sum_y|\psi(x,y)|^2$ and $\sum_x|\psi(x,y)|^2$, should be followed across sizes. The plotted field combines all positive BdG modes, so its participation fraction cannot by itself diagnose localization of an electron or of a quasiparticle.

## Reproduce

From this directory, with Python, NumPy, SciPy and Matplotlib installed and the adjacent `07_quasiperiodic_pairing_fss` directory present:

```sh
python qp_pairing_2d.py validate
python qp_pairing_2d.py run --L 13 --U 3 --V 2 --geometry xy --output runs/qp_2d/L13_U3_V2.json --plot
```

The run refuses to overwrite an existing output. Use a new path when repeating it.

## References

- A. Štrkalj, E. V. H. Doggen and C. Castelnovo, [Phys. Rev. B 106, 184209 (2022)](https://doi.org/10.1103/PhysRevB.106.184209), Eq. (2) and Fig. 2: separable two-dimensional Aubry–André potential and single-particle localization. Compare thresholds using the coefficient of each cosine and the hopping matrix element in the respective convention.
- M. Modugno, [New J. Phys. 11, 033023 (2009)](https://doi.org/10.1088/1367-2630/11/3/033023), Sec. 2: one-dimensional Aubry–André duality, the localization threshold and exponential decay.
- A. Ghosal, M. Randeria and N. Trivedi, [Phys. Rev. B 65, 014501](https://doi.org/10.1103/PhysRevB.65.014501), Eqs. (5)–(6): real-space BdG equations and local self-consistency. Their calculation uses random disorder and includes a density-dependent Hartree contribution.
