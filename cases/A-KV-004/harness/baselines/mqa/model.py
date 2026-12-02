"""Baseline: SmolLM2-135M converted to multi-query attention (one key-value head per layer) by mean-pooling the key and
value projections of its three key-value heads, as in GQA uptraining (Ainslie et al. 2023); the cache shrinks from
23,040 to 7,680 bytes per token. Each pooled output row is rescaled to the heads' average row norm: averaging partly
cancels the heads and shrinks the values, and the plain mean left continued training with this recipe at loss 3.42
or 3.70 depending only on the data order (public dev, two seeds), against 3.221 for both seeds with the rescaling."""
from __future__ import annotations

import torch

import smol_lm


def pool(w: torch.Tensor, c: smol_lm.Config) -> torch.Tensor:
    heads = w.view(c.n_kv_heads, c.head_dim, c.d_model)
    mean = heads.mean(0)
    target = heads.norm(dim=-1).mean(0, keepdim=True).T          # (head_dim, 1): average norm of each output row
    return mean * (target / mean.norm(dim=-1, keepdim=True).clamp(min=1e-8))


def build(base_dir: str, device: str):
    model = smol_lm.load_base(base_dir, device)
    c = model.c
    for layer in model.layers:
        att = layer.mixer
        with torch.no_grad():
            for name in ("k_proj", "v_proj"):
                lin = torch.nn.Linear(c.d_model, c.head_dim, bias=False).to(device)
                lin.weight.copy_(pool(getattr(att, name).weight, c))
                setattr(att, name, lin)
        att.c = smol_lm.Config(n_kv_heads=1)
    return model
