"""Random-feature force field shared by model.py and train.py.

Descriptor: inverse interatomic distances D_p = 1 / r_ij over all pairs p = (i, j) (invariant to rotation and
translation; atoms keep the dataset's fixed order), standardised with the training mean and standard deviation.
Energy: E(x) = c + w · φ(D(x)) with random Fourier features φ_k = sqrt(2 / F) cos(W_k · D + b_k) of a Gaussian kernel
(Rahimi & Recht 2007), plus fitted quadratic features in standardised inverse distances. Those unconstrained
quadratic coefficients do not guarantee stable extrapolation. A nonnegative conservative prior therefore adds
short-range repulsion for every pair and long-range confinement for covalent bonds, outside four standard
deviations of the public training distances. Its range and stiffness use training geometry, not evaluation
trajectories. Forces are the analytic F = -∂E/∂x of this complete energy. The fitted feature coefficients and offset
are fitted to energies and forces
jointly by regularised least squares (normal equations accumulated over configurations), so that the force labels —
3N numbers per configuration — shape the fit as in gradient-domain learning (Chmiela et al. 2017).
"""
from __future__ import annotations

import numpy as np

QUAD = 0.1                    # scale of the quadratic pair features relative to the Fourier features
KB, TEMPERATURE = 0.0019872041, 500.0   # kcal/mol/K; target dynamics temperature
SUPPORT_SIGMAS, DISTANCE_STD_FLOOR = 4.0, 0.01
COVALENT = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}


def pairs(n: int):
    return np.triu_indices(n, 1)


def descriptor_and_jacobian(pos: np.ndarray):
    """pos (B, N, 3) -> D (B, P) and dD/dx as (B, P, N, 3) (sparse in structure; dense here)."""
    B, N, _ = pos.shape
    i, j = pairs(N)
    dv = pos[:, i] - pos[:, j]                                   # (B, P, 3)
    r = np.linalg.norm(dv, axis=-1)
    D = 1.0 / r
    g = -dv / r[..., None] ** 3                                  # dD/dx_i ; dD/dx_j = -g
    J = np.zeros((B, len(i), N, 3))
    P = np.arange(len(i))
    J[:, P, i] = g
    J[:, P, j] = -g
    return D, J


class Model:
    def __init__(self, W, b, w, c, mu, sd, pair_lower=None, pair_upper=None, bond_stiffness=None):
        self.W, self.b, self.w, self.c, self.mu, self.sd = W, b, w, c, mu, sd
        self.pair_lower, self.pair_upper, self.bond_stiffness = pair_lower, pair_upper, bond_stiffness

    def features(self, pos: np.ndarray):
        """phi (B, F) and dphi/dx (B, F, N, 3)."""
        D, J = descriptor_and_jacobian(pos)
        Ds = (D - self.mu) / self.sd
        a = Ds @ self.W.T + self.b                               # (B, F)
        F = self.W.shape[0]
        phi = np.concatenate([np.sqrt(2.0 / F) * np.cos(a), QUAD * Ds ** 2], 1)
        dphi_dD = np.concatenate([-np.sqrt(2.0 / F) * np.sin(a)[..., None] * (self.W / self.sd)[None],
                                  QUAD * np.einsum("bp,pq->bpq", 2 * Ds / self.sd, np.eye(len(self.sd)))], 1)
        dphi_dx = np.einsum("bfp,bpnc->bfnc", dphi_dD, J)
        return phi, dphi_dx

    def predict(self, pos: np.ndarray):
        """Contract feature weights before differentiating positions; avoid (B,F,N,3) MD intermediates."""
        i, j = pairs(pos.shape[1])
        dv = pos[:, i] - pos[:, j]
        r = np.linalg.norm(dv, axis=-1)
        Ds = (1.0 / r - self.mu) / self.sd
        a = Ds @ self.W.T + self.b
        scale, nf = np.sqrt(2.0 / len(self.W)), len(self.W)
        wf, wq = self.w[:nf], self.w[nf:]
        energy = self.c + scale * np.cos(a) @ wf + (QUAD * Ds ** 2) @ wq
        dE_dD = ((-scale * np.sin(a) * wf) @ self.W + 2 * QUAD * Ds * wq) / self.sd
        pair_gradient = dE_dD[..., None] * (-dv / r[..., None] ** 3)
        if self.pair_lower is not None:
            # E_rep = kBT/2 * [(lower/r)^6 - 1]_+^2, which dominates negative inverse-quadratic tails.
            rho = np.maximum(self.pair_lower / r, 1.0)
            u = rho ** 6 - 1.0
            energy += 0.5 * KB * TEMPERATURE * (u * u).sum(1)
            dE_dr = -6 * KB * TEMPERATURE * u * rho ** 6 / r
            # E_bond = k/2 * [r-upper]_+^2; bonded atoms cannot dissociate at finite tail energy.
            long = np.maximum(r - self.pair_upper, 0.0)
            energy += 0.5 * (self.bond_stiffness * long ** 2).sum(1)
            dE_dr += self.bond_stiffness * long
            pair_gradient += (dE_dr / r)[..., None] * dv
        forces = np.zeros_like(pos)
        np.add.at(forces, (slice(None), i), -pair_gradient)
        np.add.at(forces, (slice(None), j), pair_gradient)
        return energy, forces


def fit(pos, energy, forces, n_features=2000, length_scale=None, reg=1e-6, energy_weight=1.0, seed=0, chunk=50, z=None):
    rng = np.random.default_rng(seed)
    D_all = np.concatenate([descriptor_and_jacobian(pos[s:s + 200])[0] for s in range(0, len(pos), 200)])
    mu, sd = D_all.mean(0), D_all.std(0) + 1e-8
    Ds = (D_all - mu) / sd
    if length_scale is None:
        idx = rng.choice(len(Ds), size=min(300, len(Ds)), replace=False)
        dd = np.linalg.norm(Ds[idx, None] - Ds[None, idx], axis=-1)
        length_scale = float(np.median(dd[dd > 0]))
    P = Ds.shape[1]
    W = rng.normal(0, 1.0 / length_scale, (n_features, P))
    b = rng.uniform(0, 2 * np.pi, n_features)
    m = Model(W, b, np.zeros(n_features + P), 0.0, mu, sd)
    c = float(energy.mean())
    n_features = n_features + P
    G = np.zeros((n_features, n_features))
    h = np.zeros(n_features)
    for s in range(0, len(pos), chunk):
        phi, dphi = m.features(pos[s:s + chunk])
        Bc = len(phi)
        Af = -dphi.reshape(Bc, n_features, -1).transpose(0, 2, 1).reshape(-1, n_features)   # force rows
        yf = forces[s:s + chunk].reshape(-1)
        Ae = phi * energy_weight
        ye = (energy[s:s + chunk] - c) * energy_weight
        G += Af.T @ Af + Ae.T @ Ae
        h += Af.T @ yf + Ae.T @ ye
    w = np.linalg.solve(G + reg * np.trace(G) / n_features * np.eye(n_features), h)
    m.w, m.c = w, c
    i, j = pairs(pos.shape[1])
    distances = np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
    mean_r = distances.mean(0)
    std_r = np.maximum(distances.std(0), DISTANCE_STD_FLOOR)
    m.pair_lower = np.maximum(0.5 * mean_r, mean_r - SUPPORT_SIGMAS * std_r)
    m.pair_upper = mean_r + SUPPORT_SIGMAS * std_r
    if z is not None:
        radii = np.asarray([COVALENT[int(atomic_number)] for atomic_number in z])
        bonded = mean_r < 1.25 * (radii[i] + radii[j])
        m.bond_stiffness = np.where(bonded, KB * TEMPERATURE / std_r ** 2, 0.0)
    else:
        m.bond_stiffness = np.zeros_like(mean_r)
    return m
