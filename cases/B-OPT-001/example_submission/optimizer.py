"""Example submission: RankGate, which gates between an "quintic-filtered momentum update" and a "factored adaptive update" according to the stable rank of the momentum.

(This is an example method constructed to exercise the pipeline; it has not been validated by real training.)

Design points (see report/index.html for details)
  - 2D parameters: compute both a single-step quintic polynomial preconditioned update O and an Adafactor-style update normalized by the factored second moment A,
    using Muon dimension scaling for O and exact0.2 RMS normalization for A, then sigmoid-gated on a log scale by the normalized stable rank r of the momentum matrix:
        delta = -lr * ( a(r)·O + (1-a(r))·A + wd·p ),  a(r) = sigmoid(kappa·(ln r - ln tau))
    Motivation: when the momentum is low-rank, orthogonalization flattens all singular directions and amplifies noise-dominated small ones; in that case fall back to the element-wise adaptive update.
  - Stable rank r = ||M||_F^2 / ||M||_2^2 / min(m, n); the spectral norm is estimated by a persistent single-vector power iteration (1 per step).
  - State: momentum m (1×) + row/column second moments (m+n) + power-iteration vector (n), far below the 3× cap.
  - Routing follows the original interface: all 2D parameters (including the tied embedding) use RankGate;
    non-2D parameters (norm, bias) use AdamW. No parameter roles, names or model inspection are required.
"""
from __future__ import annotations

from optim_api import FunctionalRule, newton_schulz5


class RankGate(FunctionalRule):
    def __init__(self, mu=0.95, b2=0.95, tau=0.02, kappa=3.0, wd=0.1, eps=1e-30, ns_steps=1):
        super().__init__(name="rankgate",
                         hp=dict(mu=mu, b2=b2, tau=tau, kappa=kappa, wd=wd, eps=eps, ns_steps=ns_steps))

    # ---------------- state
    def init_state(self, p, ops):
        if ops.ndim(p) == 2:
            r, c = ops.shape(p)
            return {
                "m": ops.zeros_like(p),
                "vr": ops.zeros((r, 1), p),
                "vc": ops.zeros((1, c), p),
                "u": ops.ones((c, 1), p) / c ** 0.5,   # power-iteration vector
                "gate": ops.zeros((1,), p),            # most recent gate value, kept for analysis
            }
        return {"m": ops.zeros_like(p), "v": ops.zeros_like(p)}

    # ---------------- update
    def update(self, p, g, s, step, lr, ops):
        h = self.hp
        if ops.ndim(p) != 2:
            return self._adamw(p, g, s, step, lr, ops)

        # 1) Nesterov momentum
        s["m"] = h["mu"] * s["m"] + g
        M = g + h["mu"] * s["m"]

        # 2) One quintic polynomial step with Muon dimension scaling (not an exact polar factor)
        rows, cols = ops.shape(p)
        O = newton_schulz5(M, ops, steps=h["ns_steps"]) * (0.2 * max(rows, cols) ** 0.5)

        # 3) factored adaptive branch (Adafactor-style row/column second moments), RMS-matched to 0.2
        g2 = g * g + h["eps"]
        s["vr"] = h["b2"] * s["vr"] + (1 - h["b2"]) * ops.mean(g2, axis=1, keepdims=True)
        s["vc"] = h["b2"] * s["vc"] + (1 - h["b2"]) * ops.mean(g2, axis=0, keepdims=True)
        bc = 1 - h["b2"] ** step
        # Normalize rows before multiplying: vr*vc underflows to zero for small
        # fp32 moments (including all-zero gradients), yielding 0/0 in A.
        vr, vc = s["vr"] / bc, s["vc"] / bc
        v = (vr / (ops.mean(vr) + h["eps"])) * vc
        A = M / (ops.sqrt(v) + h["eps"])
        A = A * (0.2 / (ops.rms(A) + 1e-12))

        # 4) stable-rank gate: spectral norm estimated by a persistent one-step power iteration
        w = ops.matmul(M, s["u"])
        u_new = ops.matmul(ops.T(M), w)
        u_norm = ops.norm(u_new)
        s["u"] = ops.where(u_norm > 1e-12, u_new / (u_norm + 1e-12), s["u"])
        sigma_max_sq = ops.sum(w * w)                    # old u is normalized, so ||M u||^2 ≈ sigma_max^2
        fro_sq = ops.sum(M * M)
        r_norm = fro_sq / (sigma_max_sq + 1e-12) / min(rows, cols)
        # sigmoid(k*(log(r)-log(tau))) = r**k/(r**k+tau**k).
        # Map both bases into [0,1] before powers so the original Ops API is
        # enough and large/small ranks cannot overflow either power.
        rank = r_norm + 1e-12
        q = rank / (rank + h["tau"])
        rank_power, threshold_power = q ** h["kappa"], (1 - q) ** h["kappa"]
        a = rank_power / (rank_power + threshold_power)
        s["gate"] = s["gate"] * 0 + a

        return -lr * (a * O + (1 - a) * A + h["wd"] * p)

    def _adamw(self, p, g, s, step, lr, ops, b1=0.9, eps=1e-8):
        h = self.hp
        s["m"] = b1 * s["m"] + (1 - b1) * g
        s["v"] = h["b2"] * s["v"] + (1 - h["b2"]) * g * g
        mh = s["m"] / (1 - b1 ** step)
        vh = s["v"] / (1 - h["b2"] ** step)
        return -lr * (mh / (ops.sqrt(vh) + eps) + h["wd"] * p)


RULE = RankGate   # the training framework loads by this name
