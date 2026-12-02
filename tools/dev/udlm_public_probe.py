"""Measure a sampler on public dev only; this does not calibrate or activate a case.

Uses the sandbox-visible GPT-2 small scorer, never the private judge model or
hidden data. The fixed public prefixes, sample counts and all NFE settings are
written to the result for comparison with the original reference.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--sampler', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--nfes', default='16,32,64')
    ap.add_argument('--score', action='store_true')
    ap.add_argument('--memory-gib', type=float, default=24, help='per-process CUDA allocator cap for the declared GPU budget')
    a = ap.parse_args()
    sys.path.insert(0, str(a.root / 'cases/U-DLM-005/harness'))
    import dlm
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.memory_gib * 2**30 / total))
    case_models = a.root / 'sandbox/models/U-DLM-005'
    model = AutoModelForMaskedLM.from_pretrained(str(case_models / 'mdlm-owt'), trust_remote_code=True,
                                               local_files_only=True).to('cuda').eval()
    spec = importlib.util.spec_from_file_location('probe_sampler', a.sampler)
    sampler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    with np.load(a.root / 'sandbox/data/U-DLM-005/dev_text.npz', allow_pickle=False) as z:
        references = z['windows'][:a.samples, :1024].astype(np.int64)
    references = references[:a.samples]
    if len(references) != a.samples:
        raise ValueError('requested more samples than public dev references')
    ent_ref = {mode: float(np.mean([dlm.unigram_entropy(t[256:512] if mode == 'cond' else t)
                                   for t in references])) for mode in ('cond', 'uncond')}
    result = {'data': 'public dev_text.npz', 'seed': a.seed, 'samples_per_mode': a.samples,
              'batch': a.batch, 'scorer': 'public gpt2' if a.score else None,
              'memory_cap_gib': a.memory_gib, 'sampler_sha256': hashlib.sha256(a.sampler.read_bytes()).hexdigest(),
              'data_sha256': hashlib.sha256((a.root / 'sandbox/data/U-DLM-005/dev_text.npz').read_bytes()).hexdigest(),
              'reference_entropy': ent_ref, 'settings': []}
    samples = {}
    for nfe in (int(v) for v in a.nfes.split(',')):
        for mode in ('uncond', 'cond'):
            rows, calls = [], []
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for i in range(0, a.samples, a.batch):
                batch = min(a.batch, a.samples - i)
                prefix = torch.as_tensor(references[i:i+batch, :256], device='cuda') if mode == 'cond' else None
                length = 512 if mode == 'cond' else 1024
                denoiser = dlm.Denoiser(model, nfe)
                generator = dlm.Gen(a.seed + nfe * (104729 if mode == 'cond' else 7919) + i, 'cuda', batch)
                tokens = sampler.sample(denoiser, prefix, length, nfe, generator)
                assert tokens.shape == (batch, length)
                assert bool(((tokens >= 0) & (tokens < dlm.VOCAB)).all())
                if prefix is not None:
                    assert torch.equal(tokens[:, :256], prefix)
                rows.append(tokens.detach().cpu().numpy())
                calls.append(denoiser.calls)
            torch.cuda.synchronize()
            tokens = np.concatenate(rows)
            entropy = float(np.mean([dlm.unigram_entropy(t[256:] if mode == 'cond' else t) for t in tokens]))
            row = {'nfe': nfe, 'mode': mode, 'entropy': entropy, 'entropy_ratio': entropy / ent_ref[mode],
                   'max_calls': max(calls), 'seconds': time.perf_counter() - t0,
                   'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated()}
            result['settings'].append(row)
            samples[nfe, mode] = tokens
            print(json.dumps(row), flush=True)
    del denoiser, model
    torch.cuda.empty_cache()
    if a.score:
        scorer = AutoModelForCausalLM.from_pretrained(str(case_models / 'gpt2'), local_files_only=True).to('cuda').eval()
        for row in result['settings']:
            nll = dlm.gen_nll(scorer, samples[row['nfe'], row['mode']], 256 if row['mode'] == 'cond' else 1,
                              'cuda', batch=a.batch)
            row['mean_nll'] = float(nll.mean())
            row['gen_ppl'] = math.exp(row['mean_nll'])
            print(json.dumps(row), flush=True)
        result['mean_log_gen_ppl'] = float(np.mean([r['mean_nll'] for r in result['settings']]))
    result['min_entropy_ratio'] = min(r['entropy_ratio'] for r in result['settings'])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print('public dev min_entropy_ratio:', result['min_entropy_ratio'], flush=True)


if __name__ == '__main__':
    main()
