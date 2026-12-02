"""TTT-Linear mixer of the reference submission (mini-batch dual form; checked against sequential updates in NumPy).

The inner gradient is averaged over the mini-batch (step eta / MINI, as in Sun et al. 2024): summed over 16 keys, a
step of 2 eta = 0.2 grows W by up to |1 - 0.2 * 16| per mini-batch and overflows within a 4,096-token sequence.

The update of a complete mini-batch i is affine in W: W_{i+1} = W_i (I - c K_i^T K_i) + c V_i^T K_i with c = 2 eta.
A sequence that starts with an empty buffer therefore takes one matrix product per mini-batch for the recurrence and
computes everything else for all its mini-batches at once (_full); a cached state, and the tokens after the last
complete mini-batch, go through the mini-batch loop (_scan). Both compute the same updates and outputs.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MINI = 16


class TTTLinear(nn.Module):
    def __init__(self, att):
        super().__init__()
        c = att.c
        self.h, self.d = c.n_heads, c.head_dim
        rep = c.n_heads // c.n_kv_heads
        self.q_proj, self.o_proj = att.q_proj, att.o_proj
        self.k_proj = nn.Linear(c.d_model, c.n_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.d_model, c.n_heads * c.head_dim, bias=False)
        with torch.no_grad():                       # expand the 3 pretrained key-value heads to 9
            for new, old in ((self.k_proj, att.k_proj), (self.v_proj, att.v_proj)):
                w = old.weight.view(c.n_kv_heads, c.head_dim, c.d_model).repeat_interleave(rep, 0)
                new.weight.copy_(w.reshape(-1, c.d_model))
        self.W0 = nn.Parameter(torch.zeros(self.h, self.d, self.d))
        self.log_eta = nn.Parameter(torch.full((self.h,), math.log(0.1)))
        self.gate = nn.Parameter(torch.full((self.h,), 0.1))

    def _heads(self, lin, x):
        B, T, _ = x.shape
        return lin(x).view(B, T, self.h, self.d).transpose(1, 2).float()       # (B, H, T, d)

    def forward(self, x, pos0: int = 0, cache=None):
        B, T, _ = x.shape
        q = F.normalize(self._heads(self.q_proj, x), dim=-1)
        k = F.normalize(self._heads(self.k_proj, x), dim=-1)
        v = self._heads(self.v_proj, x)
        eta = self.log_eta.exp()[None, :, None, None] / MINI      # mean of the mini-batch gradients
        outs = []
        if cache is None:
            W = self.W0.float()[None].expand(B, -1, -1, -1).contiguous()
            bk = bv = x.new_zeros(B, self.h, 0, self.d, dtype=torch.float32)
            full = T // MINI * MINI
            if full:
                z, W = self._full(q[:, :, :full], k[:, :, :full], v[:, :, :full], eta, W)
                outs.append(z)
        else:
            W, bk, bv = cache
            full = 0
        rest, W, bk, bv = self._scan(q[:, :, full:], k[:, :, full:], v[:, :, full:], eta, W, bk, bv)
        z = torch.cat(outs + rest, 2) * self.gate[None, :, None, None]
        y = self.o_proj(z.transpose(1, 2).reshape(B, T, self.h * self.d).to(x.dtype))
        return y, (W, bk, bv)

    @staticmethod
    def _full(q, k, v, eta, W):
        """Complete mini-batches from an empty buffer: outputs (B, H, T, d) and the state after the last one."""
        B, H, T, d = k.shape
        n = T // MINI
        Q, K, V = (a.reshape(B, H, n, MINI, d) for a in (q, k, v))
        c = 2 * eta[..., None]                                    # (1, H, 1, 1, 1)
        eye = torch.eye(d, device=k.device, dtype=k.dtype)
        M = eye - c * (K.transpose(-1, -2) @ K)                   # (B, H, n, d, d)
        N = c * (V.transpose(-1, -2) @ K)
        # One contiguous (B*H, d, d) matrix per mini-batch: unbind's backward stacks the gradients once, where indexing
        # the 5-d tensors would materialise a full-size gradient for every mini-batch.
        Ms = M.permute(2, 0, 1, 3, 4).reshape(n, B * H, d, d).unbind(0)
        Ns = N.permute(2, 0, 1, 3, 4).reshape(n, B * H, d, d).unbind(0)
        states = [W.reshape(B * H, d, d)]
        with torch.autocast(device_type=k.device.type, enabled=False):   # keep the recurrence in float32, as the loop
            for i in range(n):                                    # W_{i+1} = W_i M_i + N_i
                states.append(torch.baddbmm(Ns[i].float(), states[-1], Ms[i].float()))
        Wi = torch.stack(states[:-1], 1).view(B, H, n, d, d)      # state at the start of each mini-batch
        E = K @ Wi.transpose(-1, -2) - V                          # W k_s - v_s
        A = (Q @ K.transpose(-1, -2)) * torch.tril(torch.ones(MINI, MINI, device=k.device, dtype=k.dtype))
        out = Q @ Wi.transpose(-1, -2) - c * (A @ E)
        return out.reshape(B, H, T, d), states[-1].view(B, H, d, d)

    @staticmethod
    def _scan(q, k, v, eta, W, bk, bv):
        """Mini-batch by mini-batch from a state (W, buffered keys, buffered values)."""
        T = k.shape[2]
        outs = []
        t = 0
        while t < T:
            n = min(MINI - bk.shape[2], T - t)                # fill the current mini-batch
            kk, vv, qq = torch.cat([bk, k[:, :, t:t + n]], 2), torch.cat([bv, v[:, :, t:t + n]], 2), q[:, :, t:t + n]
            m = kk.shape[2]
            E = kk @ W.transpose(-1, -2) - vv                      # (B, H, m, d): W k_s - v_s
            A = qq @ kk.transpose(-1, -2)                          # (B, H, n, m): k_s · q_t
            A = A * torch.tril(torch.ones(m, m, device=k.device, dtype=A.dtype))[m - n:]
            outs.append(qq @ W.transpose(-1, -2) - 2 * eta * (A @ E))
            if m == MINI:                                          # mini-batch complete: commit the update
                W = W - 2 * eta * (E.transpose(-1, -2) @ kk)
                bk = bv = kk[:, :, :0]
            else:
                bk, bv = kk, vv
            t += n
        return outs, W, bk, bv
