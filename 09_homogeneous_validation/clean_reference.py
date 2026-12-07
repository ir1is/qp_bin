"""Two independent references. All energies in units of t; mu=T=0."""
import numpy as np


def dispersion(L):
    a = -2 * np.cos(2 * np.pi * np.arange(L) / L)
    return a[:, None] + a[None, :]


def uniform_update(xi, d, U):
    """Pair field returned by one homogeneous step, excitation gap, and filling."""
    E = np.hypot(xi, d)
    return U * np.mean(d / (2 * E)), np.min(E), np.mean(1 - xi / E)


def positive_branch(L, delta):
    """One real-space diagonalization for an arbitrary REAL field.

    Construct h using tensor products, independently of solve_full's bond
    assignments. Return F at each site, the gap, filling, and sum(|E|)/2.
    """
    ident = np.eye(L)
    hop = -(np.roll(ident, 1, axis=0) + np.roll(ident, -1, axis=0))
    h = np.kron(ident, hop) + np.kron(hop, ident)
    D = np.diag(delta)
    E, states = np.linalg.eigh(np.block([[h, D], [D, -h]]))
    cutoff = 32 * np.finfo(float).eps * max(1.0, np.max(np.abs(E)))
    positive = E > cutoff
    u, v = states[:L*L, positive], states[L*L:, positive]
    F = np.sum(u * v, axis=1)
    # Half occupation at exact zero, as in the production sign(E) convention.
    zero = np.abs(E) <= cutoff
    filling = (2 * np.sum(v*v) + np.sum(states[:L*L, zero]**2)) / (L*L)
    return F, np.min(np.abs(E)), filling, 0.5 * np.sum(np.abs(E))
