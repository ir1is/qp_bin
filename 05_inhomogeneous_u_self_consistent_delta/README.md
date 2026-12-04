# Local pair amplitude at a step in the attractive interaction

The periodic square lattice in example 05 has the same hopping on every bond,
zero site energies and a constant chemical potential. At zero temperature the
attraction is $U_i/t=3$ in columns 0–7 and 2 in columns 8–15. The pairing field
is updated independently at all 256 sites. Averaging over a column is a
measurement **after** convergence.

## What is compared

For the real onsite BdG convention used here, the directly measured amplitude
is $F_i=\sum_{E_n>0}u_{in}v_{in}$ (use $v^*_{in}$ for complex eigenvectors).
The right-hand side of the gap equation is $U_i F_i$; the stopping criterion
uses the unmixed residual $\max_i |U_i F_i-\Delta_i|$. The original JSON already
stores every site's amplitude as `iterations[k].sites.pair_amplitude`.
The printout and the plot compare the final column mean to the independent
finite-lattice control $F_{\rm hom}(U)=\Delta_{\rm BCS}(L,U)/U$. This asks what
the whole lattice would give at the attraction of that column. The reference
is obtained by a scalar root of the clean momentum-space gap equation in 03.

![Measured pair amplitude and deviation from its homogeneous reference](example_L16/F_profile.png)

At the 7–8 interface the measured amplitudes are 0.268385 and 0.212546,
versus 0.283101 and 0.191743 in the two homogeneous systems. In the middle
of each half the corresponding amplitudes are 0.282782 and 0.192964. The
second interface is across the periodic 15–0 bond. With the step reduced to
2.6/2.4 at the same mean interaction 2.5, the maximum absolute difference
from the appropriate homogeneous reference drops from 0.020803 to 0.003836.
Setting the attraction constant everywhere instead reproduces the BCS
pair amplitude at every site to within 2.0e-10 in the two L=16 controls.

## Repeat the test

From this directory, using the same NumPy/SciPy/Matplotlib environment as
example 03:

```sh
python -B self_consistent_u_step.py --initial signed --rng-seed 17 --print-f --output step_signed_17.png
python -B check_pair_amplitude.py --out runs/seed_check_01
```

In PowerShell use `py -3 -B` in place of `python -B`. Choose new output paths
on each run. The first command saves the signed fields at every iteration; a
single global sign is chosen for display. The second runs the multistart and
stability checks; the default single-thread settings are sufficient at L=16.
`--seeds 17 23` selects a smaller ensemble and `--skip-curvature` skips the
energy-curvature calculation. The published uniform-start trace is also
compared with the new run when present and its parameters match.

Outputs for the default L=16 run:

- [F_sites.csv](example_L16/F_sites.csv) gives the measured signed $F_i$ in the
  positive global gauge at every site, and [F_columns.csv](example_L16/F_columns.csv)
  gives the column means for the physical step, reduced contrast and clean controls.
- [multistart.csv](example_L16/multistart.csv) records PCG64 seeds, initial sample
  correlations with $U_i$ and nearest neighbours, mixing, residuals, final
  differences, and grand potentials. A blank correlation is undefined for a
  constant input. `energy_vs_normal_per_site_t` is $(\Omega-\Omega_N)/(N_s t)$.
- [curvature.csv](example_L16/curvature.csv) gives the least curvature and the
  direct finite-difference energy check at two stationary profiles.
  [fields.npz](example_L16/fields.npz) contains `[initial_delta, final_delta, F]`
  with raw signs for each converged start. Flattened site index: $i=x+Ly$.

## Does a random start find the same state?

Six positive and six signed initial fields are sampled independently across
sites without using their coordinates or interactions. The distributions are
uniform on [0.02,0.38] and [-0.4,0.4] in units of t, respectively; both have
mean absolute amplitude 0.2. The random generator uses a separate PCG64
stream for each distribution and seed. All twelve converge in 39–62 steps.
After aligning one global sign their maximum differences from the uniform-start
solution are 1.15e-9 in $\Delta/t$ and 2.8e-10 in $F$. For signed seed 17,
reducing the mixing fraction from 0.8 to 0.4 gives 108 rather than 52 steps
and recovers the same profile.

A separate stress test imposes opposite signs on the two halves along **y**.
It converges to a different solution, even with small independent real noise
added to the initial wall. This solution lies 0.0285160 t per site above the
same-sign profile. A small fixed-point residual alone would mark both runs as
successful.

## Why the higher-energy solution persists

At fixed $\mu$ and $T=0$, the grand potential in this reduced spin convention,
up to a field-independent constant, is

$$\Omega[d]=\sum_i |d_i|^2/U_i-\sum_{E_n>0} E_n[d].$$

For real $d$, the gradient is $2(d_i/U_i-F_i)$. A self-consistent solution
is stationary. To test its local stability we allow both real and imaginary
perturbations of the onsite field at all 256 sites. At a real solution the
mixed real/imaginary Hessian block vanishes by complex conjugation symmetry.
For each remaining block the matrix is

$$H_{ij}=2\delta_{ij}/U_i-2\sum_{a>0,b<0}M_{i,ab}M_{j,ab}/(E_a-E_b).$$

Here $a,b$ label positive and negative eigenenergies. In a real eigenbasis,
$M_{i,ab}=u_{ia}v_{ib}+v_{ia}u_{ib}$ for real-amplitude variations; the minus
sign replaces the plus for imaginary variations. The formula follows by
differentiating the sum of positive eigenenergies: terms coupling two positive
modes cancel in pairs. A global phase rotation costs no energy; its tangent
$i d$ is removed before evaluating the lowest phase curvature. A centred
finite difference of the energy from an independent complex Hermitian BdG
matrix verifies each reported minimum curvature.

For the same-sign solution the least nontrivial curvatures are +0.36724
(real) and +0.04307 (imaginary). For the wall the real block stays positive
(+0.07180) while the imaginary block has 13 negative directions, the lowest
at -1.33034. These are curvatures of $\Omega/t$ with respect to normalized
variations of $d/t$. The wall is a minimum within the real-field solver and a
saddle when local phases can vary. The tests establish local stability of the
lower branch for these parameters within this pairing model; they are not a
proof of a unique global ground state or of stability in an added density channel.

For the distinction between local pair amplitude and attraction times that
amplitude, see Aryanpour et al., *Phys. Rev. B* **73**, 104518 (2006),
[Eq. (2)](https://doi.org/10.1103/PhysRevB.73.104518). Their site-dependent
Hartree treatment and choice of interactions differ from this exercise.
