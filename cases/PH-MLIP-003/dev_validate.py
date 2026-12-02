#!/usr/bin/env python3
"""Fit only the public 800-config split; evaluate its disjoint 200-config split and 10 ps public-start MD.

python3 cases/PH-MLIP-003/dev_validate.py --data sandbox/data/PH-MLIP-003 --out /tmp/ph-public-dev
Use --compare-original-md to replay the same starts with the original unconstrained energy as well.
No hidden data or calibration outputs are opened.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE / 'example_submission'))
from ff import Model, fit  # noqa: E402

spec = importlib.util.spec_from_file_location('ph_public_dev_md', CASE / 'harness/md.py')
md = importlib.util.module_from_spec(spec)
spec.loader.exec_module(md)

MOLECULES = ('aspirin', 'ethanol', 'malonaldehyde', 'naphthalene', 'toluene')
MEV = 43.3641


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--features', type=int, default=2000)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=1707)
    ap.add_argument('--compare-original-md', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1707)  # same public split as harness.make_dev; independent of training feature seed
    records = []
    for molecule in MOLECULES:
        source = args.data / (molecule + '.npz')
        with np.load(source, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        perm = rng.permutation(len(data['energy']))
        count = min(200, len(perm) // 5)
        test, train = perm[:count], perm[count:]
        start = time.monotonic()
        model = fit(data['pos'][train], data['energy'][train], data['forces'][train],
                    n_features=args.features, z=data['z'])
        original = Model(model.W, model.b, model.w, model.c, model.mu, model.sd)
        pred, old = model.predict(data['pos'][test]), original.predict(data['pos'][test])
        record = {'molecule': molecule, 'public_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                  'train_count': len(train), 'dev_count': len(test), 'features': args.features,
                  'train_seconds': time.monotonic() - start,
                  'energy_mae_mev': float(np.abs(pred[0] - data['energy'][test]).mean() * MEV),
                  'force_mae_mev': float(np.abs(pred[1] - data['forces'][test]).mean() * MEV),
                  'original_energy_mae_mev': float(np.abs(old[0] - data['energy'][test]).mean() * MEV),
                  'original_force_mae_mev': float(np.abs(old[1] - data['forces'][test]).mean() * MEV),
                  'prior_mean_abs_force_change': float(np.abs(pred[1] - old[1]).mean())}
        np.savez(args.out / (molecule + '.npz'), W=model.W, b=model.b, w=model.w, c=model.c,
                 mu=model.mu, sd=model.sd, pair_lower=model.pair_lower, pair_upper=model.pair_upper,
                 bond_stiffness=model.bond_stiffness)
        bonds = md.bonds(data['z'], data['pos'][train[0]])
        reference_lengths = md.bond_lengths(data['pos'][train], bonds).mean(0)
        starts = data['pos'][test[:4]]
        for label, potential in [('repaired', model)] + ([('original', original)] if args.compare_original_md else []):
            start = time.monotonic()
            stable = md.run(lambda x: potential.predict(x)[1], data['z'], starts, args.steps,
                            reference_lengths, bonds, args.seed)
            record[label + '_stable_fs'] = stable.tolist()
            record[label + '_stable_fraction'] = float((stable >= args.steps * md.DT).mean())
            record[label + '_md_seconds'] = time.monotonic() - start
        records.append(record)
        print(json.dumps(record), flush=True)
    summary = {'provenance': 'public_dev', 'split_seed': 1707, 'dynamics_seed': args.seed,
               'md_steps': args.steps, 'md_dt_fs': md.DT, 'molecules': records,
               'stable_fraction': float(np.mean([r['repaired_stable_fraction'] for r in records])),
               'mean_force_mae_mev': float(np.mean([r['force_mae_mev'] for r in records]))}
    (args.out / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'molecules'}), flush=True)


if __name__ == '__main__':
    main()
