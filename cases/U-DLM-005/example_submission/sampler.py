"""U-DLM-005 reference: random-order unmasking with a cosine schedule.

Choose a random position order independently of token draws, then reveal tokens
according to round(n * cos(pi/2 * (k+1)/K)) remaining masks. Draw at temperature
one from the current denoiser conditional. Choosing which draws to keep by their
probability would bias those draws toward common tokens and can collapse entropy.
"""
import math

MASK = 50257


def sample(denoiser, prefix, length, nfe, gen):
    import torch
    B = prefix.shape[0] if prefix is not None else gen.batch
    x = torch.full((B, length), MASK, dtype=torch.long, device=gen.device)
    if prefix is not None:
        x[:, :prefix.shape[1]] = prefix.to(gen.device)
    masked = x == MASK
    if not masked.any():
        return x
    if nfe < 1:
        raise ValueError("nfe must be positive when tokens remain masked")
    n0 = masked.sum(1)
    priority = torch.rand(B, length, device=x.device, generator=gen.torch)
    order = priority.masked_fill(~masked, math.inf).argsort(1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(length, device=x.device).expand(B, -1))
    for k in range(nfe):
        masked = x == MASK
        if not masked.any():
            break
        lp = denoiser(x)
        draw = torch.multinomial(lp.exp().view(-1, lp.shape[-1]), 1, generator=gen.torch).view(B, length)
        remain = 0 if k == nfe - 1 else torch.round(n0 * math.cos(math.pi / 2 * (k + 1) / nfe)).long()
        commit = masked & (rank < (n0 - remain).unsqueeze(1))
        x = torch.where(commit, draw, x)
        # Assignment to lp in the next iteration would keep this dense tensor
        # alive until the next denoiser call returns. Free it before that call.
        del lp, draw
    return x
