"""Reference submission: asymmetric low-bit quantisation of the key-value cache after KIVI (Liu et al. 2024).

Keys are quantised per channel: each group of G = 128 consecutive tokens of one head shares, per channel, a minimum
and a scale in fp16 (0.25 bits of overhead per element). Per-channel groups keep the few large-magnitude key channels
of Qwen2.5 from setting the range of every other channel, which per-token key quantisation does (it loses retrieval
completely on public dev even at 4 bits). Values are quantised per token, each 128-number vector with its own minimum
and scale. Codes are bit-packed in uint8 along the head dimension; the prompt's whole key groups are stored and
dequantised as one block, so each decoding step costs a few tensor operations per layer. Budgets map to bit widths:
4.5 -> keys 4 / values 4 bits (about 4.26 stored bits), 2.5 -> 2 / 2 (2.26), 2.0 -> keys 2 / values 1 (1.76).
The prompt (prefill) is quantised in full, its last partial key group included. As in KIVI, keys of generated tokens
stay in full precision until G of them have accumulated and are then quantised as one group.
On public dev (4,096-token prompts) this matches the uncompressed cache at 4.5 bits; at 2.5 and 2.0 bits retrieval
still fails, also with full-precision sink and recent-token windows, so those budgets need more than uniform
quantisation.
Written against the transformers DynamicCache interface (update / get_seq_length); the operator checks it against the
frozen transformers version at activation.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache

BITS = {4.5: (4, 4), 2.5: (2, 2), 2.0: (2, 1)}
G = 128                                          # tokens per key quantisation group


def quantize(x: torch.Tensor, bits: int, dim: int):
    """Quantise x (..., T, D) with a minimum and scale taken over `dim`; codes packed along D into uint8."""
    lo = x.amin(dim, keepdim=True)
    hi = x.amax(dim, keepdim=True)
    scale = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-8)
    q = ((x - lo) / scale).round().clamp(0, 2 ** bits - 1).to(torch.uint8)
    per = 8 // bits
    q = q.view(*q.shape[:-1], -1, per)
    packed = torch.zeros(q.shape[:-1], dtype=torch.uint8, device=x.device)
    for i in range(per):
        packed |= q[..., i] << (bits * i)
    return packed, lo.half(), scale.half()


def dequantize(packed, lo, scale, bits: int, dtype):
    per = 8 // bits
    mask = 2 ** bits - 1
    q = torch.stack([(packed >> (bits * i)) & mask for i in range(per)], -1).flatten(-2)
    return (q.to(torch.float32) * scale.float() + lo.float()).to(dtype)


def quantize_keys(k: torch.Tensor, bits: int) -> list:
    """Keys (B, H, T, D) -> blocks: whole groups of G tokens as one (B, H, n, G, ...) block, then the partial tail."""
    B, H, T, D = k.shape
    n = T // G
    blocks = []
    if n:
        blocks.append(quantize(k[..., :n * G, :].reshape(B, H, n, G, D), bits, -2))
    if T > n * G:
        blocks.append(quantize(k[..., n * G:, :].unsqueeze(2), bits, -2))
    return blocks


def dequantize_keys(blocks: list, bits: int, dtype) -> list:
    out = []
    for packed, lo, scale in blocks:
        x = dequantize(packed, lo, scale, bits, dtype)              # (B, H, n, g, D)
        out.append(x.flatten(2, 3))
    return out


class QuantCache(DynamicCache):
    def __init__(self, kbits: int, vbits: int):
        super().__init__()
        self.kbits, self.vbits = kbits, vbits
        self.keys: list = []                     # per layer: quantised key blocks
        self.recent: list = []                   # per layer: generated-token keys not yet grouped (full precision)
        self.values: list = []                   # per layer: quantised value blocks
        self._len = 0

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        while len(self.keys) <= layer_idx:
            self.keys.append([]), self.recent.append(None), self.values.append([])
        prefill = key_states.shape[-2] > 1
        recent = self.recent[layer_idx]
        pending = key_states if recent is None else torch.cat([recent, key_states], -2)
        if prefill or pending.shape[-2] >= G:
            self.keys[layer_idx].extend(quantize_keys(pending, self.kbits))
            self.recent[layer_idx] = None
        else:
            self.recent[layer_idx] = pending
        self.values[layer_idx].append(quantize(value_states, self.vbits, -1))
        if layer_idx == 0:
            self._len += key_states.shape[-2]
        parts = dequantize_keys(self.keys[layer_idx], self.kbits, key_states.dtype)
        if self.recent[layer_idx] is not None:
            parts.append(self.recent[layer_idx])
        k = torch.cat(parts, -2)
        v = torch.cat([dequantize(*p, self.vbits, value_states.dtype) for p in self.values[layer_idx]], -2)
        return k, v

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._len


def make_cache(budget_bits: float, config):
    kb, vb = BITS[budget_bits]
    return QuantCache(kb, vb)
