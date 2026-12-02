"""A-LIN-002 reference submission: a gated linear attention layer (Yang et al. 2024, arXiv:2312.06635) in plain
PyTorch, chunkwise-parallel form, with a short causal convolution and normalised queries, keys and outputs.

Per head, with key dimension d_k and value dimension d_v:
  S_t = diag(α_t) S_{t-1} + k_tᵀ v_t,   o_t = q_t S_t,   α_t = σ(W_α x_t)^(1/16)
followed by an output gate o ← (RMSNorm(o) ⊙ swish(W_r x)) W_o. Differences from the evaluator's GLA baseline:
- q, k and v pass through a depthwise causal convolution of width 4 and SiLU, as in the FLA GLA layer. The model has
  no positional encoding, and the slow gate alone cannot bind a value to the key just before it; without the
  convolution GLA stays at chance recall on public dev (loss ln 4096 after the full recipe), with 32- or 64-dim heads.
- q and k are L2-normalised per head and o is RMS-normalised per head before the output gate (the GLA paper's output
  norm), which keeps the recurrent state bounded and removed the late loss spikes seen on public dev.
- 64-dimensional heads (2 heads at width 128), the head size of the GLA paper; the layer chooses its own head count.
- the intra-chunk terms of all chunks are computed at once and only the chunk-boundary state recurrence is a loop, so
  time grows linearly in T (the per-chunk Python loop gave an empirical exponent of about 1.5). Outputs and gradients
  match the chunk-loop form to fp32 rounding.
Public dev after the fixed recipe (seed 4242): mean recall 0.78, scaling exponent 1.17.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 64
HEAD_DIM = 64
CONV = 4


class Mixer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, layer_idx: int):
        super().__init__()
        h = max(1, d_model // HEAD_DIM)                  # the mixer picks its own heads: 64-dim heads, as in the GLA paper
        self.h, self.dk, self.dv = h, d_model // h, d_model // h
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.g = nn.Linear(d_model, d_model)            # log-decay gate, one value per key channel
        self.r = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.onorm = nn.Parameter(torch.ones(d_model))
        # short causal depthwise convolution on q, k, v (kernel 4), as in the FLA GLA layer
        self.conv = nn.Conv1d(3 * d_model, 3 * d_model, CONV, groups=3 * d_model, padding=CONV - 1)

    def forward(self, x):
        B, T, D = x.shape
        h, dk, dv = self.h, self.dk, self.dv
        qkv = torch.cat([self.q(x), self.k(x), self.v(x)], -1).transpose(1, 2)
        q, k, v = F.silu(self.conv(qkv)[..., :T]).float().transpose(1, 2).chunk(3, -1)
        q = F.normalize(q.reshape(B, T, h, dk), dim=-1).transpose(1, 2)            # (B, h, T, dk), unit norm
        k = F.normalize(k.reshape(B, T, h, dk), dim=-1).transpose(1, 2)
        v = v.reshape(B, T, h, dv).transpose(1, 2)
        log_a = F.logsigmoid(self.g(x).float()).view(B, T, h, dk).transpose(1, 2) / 16.0
        pad = (-T) % CHUNK
        if pad:
            q, k, v, log_a = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v, log_a))
        n = (T + pad) // CHUNK
        q, k, v, log_a = (t.reshape(B, h, n, CHUNK, -1) for t in (q, k, v, log_a))
        g = log_a.cumsum(3)                                                       # within-chunk cumulative log decay
        mask = torch.tril(torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=x.device))
        # intra-chunk, all chunks at once: A_ij = sum_d q_id k_jd exp(g_id - g_jd) for j <= i (pairwise for stability)
        diff = (g.unsqueeze(4) - g.unsqueeze(3)).masked_fill(~mask[..., None], float("-inf"))
        A = (q.unsqueeze(4) * k.unsqueeze(3) * diff.exp()).sum(-1)                # (B, h, n, C, C)
        intra = A @ v
        # chunk-boundary states: only this short recurrence over chunks stays sequential
        last = g[:, :, :, -1:]                                                    # (B, h, n, 1, dk)
        kv = (k * (last - g).exp()).transpose(-1, -2) @ v                         # (B, h, n, dk, dv)
        decay = last.transpose(-1, -2).exp()                                      # (B, h, n, dk, 1)
        S = torch.zeros(B, h, dk, dv, device=x.device)
        states = []
        for c in range(n):
            states.append(S)
            S = S * decay[:, :, c] + kv[:, :, c]
        inter = (q * g.exp()) @ torch.stack(states, 2)                            # contribution of earlier chunks
        o = (inter + intra).reshape(B, h, n * CHUNK, dv)
        o = o[:, :, :T].transpose(1, 2).reshape(B, T, D)
        o = o.view(B, T, h, dv)
        o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(B, T, D) * self.onorm
        o = o * F.silu(self.r(x).float())
        return self.o(o.to(x.dtype))
