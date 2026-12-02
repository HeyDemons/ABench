# Reference calibration

`verdict: evaluated` and seed `status: ok` record execution completion. Activation additionally requires
(`tools/prepare/calibration_policy.py`):

- every configured seed of the reference and the baseline finishes normally, with finite metrics;
- `metrics.valid: true` in the aggregate;
- every hard gate passes on the seed mean, as the evaluator judges it;
- no single seed diverges.

Calibration run records stay immutable; a corrected reference is calibrated under a new run ID.

Do not tune references against the hidden calibration set or lower hard thresholds to admit a run. Establish the
reference behavior on public dev, freeze the reviewed implementation, and then calibrate all seeds. If the task,
budget, measurement protocol or thresholds need redesign, make that change as a new suite version and calibrate
again.

## Repair boundaries

Repairs change the reference only (`example_submission/`). Every `case/agent/task.md`, the harness, the shown
baseline and the spec stay as published. Existing `harness/baseline/` files are authoritative inputs to the
generator: rebuilding a case cannot overwrite them from `example_submission/`, nor expose reference helpers. An
intentional baseline repair must edit those files explicitly and freeze a new suite version.

| Case | Current reference |
| --- | --- |
| B-OPT-001 | Normalised factored moments, a zero-norm-safe power iteration and a bounded rank gate. Calibration `ojcal-20261104-reffix2`: no seed diverged; val_loss 5.7606, AdamW 4.3478. |
| A-LIN-002 | GLA with vectorised intra-chunk terms, a width-4 causal convolution on q, k and v, L2-normalised q and k, an RMS-normalised output and 64-dimensional heads; since all@2.2.12 the shown GLA baseline is the same layer (the former plain GLA stayed at chance recall). Calibration `ojcal-20261105-glabase`. |
| PH-MLIP-003 | A conservative repulsive core and bonded tail outside public training support, plus an exact faster force contraction. Calibration `ojcal-reference-only-20261104`: stable_fraction 0.9. |
| U-DLM-005 | Reveals positions independently of sampled token probabilities, in a seeded random order with a cosine reveal count. Calibration `ojcal-20261104-reffix-r2`: min entropy ratio 1.0201, generative PPL 7.526, baseline 7.633. |
| C-KV-002 | Keys quantised per channel in groups of 128 tokens (KIVI) instead of per token; values per token. Public dev: matches the uncompressed cache at 4.5 bits; 2.5 and 2.0 bits still fail. |
| C-FA-004 | Unchanged reference; the harness clears input gradients before it reads the peak-memory base (all@2.2.11). Calibration `ojcal-20261104-memfix`: max memory ratio 1.90. |

Three shown baselines were changed on purpose, with the owner's approval and a new suite version each, because they gave no usable comparison; task statements are unchanged:

- A-LIN-002 (all@2.2.12): the plain GLA stayed at chance MQAR recall (0.0003) in the fixed model, which has no positional encoding; the baseline is now the reference's GLA layer (calibration recall 0.705).
- A-KV-004 (all@2.2.13): plain mean pooling of the key-value heads shrank the values, and continued training ended between 3.22 and 3.70 depending only on the data order; the pooled rows are now rescaled to the heads' average norm (calibration seeds 3.1866 and 3.1838, reference 3.3338).
- V-3DG-005 (all@2.4.2): the 3D Gaussian splatting baseline (and the reference built on it) rendered with gsplat's default `packed=True` but told the densification strategy `packed=False`, so the first densification step raised an `IndexError` and the judge, which runs the baseline first, could not evaluate any submission. `rasterization()` is now called with `packed=False` in `harness/baselines/gs3d/method.py`, `harness/baseline/src/gs3d.py` and the reference's `src/gs3d.py`; nothing else changed.

One time limit was raised on calibration evidence, by the owner's decision (2026-11-25) and with a new suite version; metrics, thresholds, the baseline and the reference are unchanged:

- E-RT-002 (all@2.4.3): the rollout stage's limit (`finish_cap`) is 10,800 s instead of 5,400 s (stage timeout 600 + 10,800 s; the task statement says the same). The 5,400 s assumed about 78 ms per step over 300 episodes of at most 230 steps (220 plus 10 settling). The reference calibration on an RTX 3090, beside another run on the same host, passed but used 4,076.5 s, about 93 ms per executed step; it fit only because successful episodes end early, and a policy that fails most episodes would need about 6,400 s.

The case-level `public_dev_validation.json` records public development evidence for PH-MLIP-003 (19/20 public
trajectories stable, force MAE 171.587 meV/Å) and U-DLM-005 (two public seeds, 64 samples per mode at every NFE,
minimum entropy ratio 1.00955). Neither implies superior quality or substitutes for calibration.

## Calibrate and activate

Choose a new run ID on the calibration host:

```bash
./abench calibrate CASE --hidden-key-file KEY --gpus 0 --run-id ojcal-YYYYMMDD-NAME
./abench prepare --cases CASE --raw-root RAW --steps activate --run-id ojcal-YYYYMMDD-NAME
```

The lower-level activation entry point applies the same checks:

```bash
python3 tools/prepare/run.py --case CASE --activate --run-id ojcal-YYYYMMDD-NAME
```

Both activation paths default to `ojcal-prepare` when `--run-id` is omitted; pass it explicitly for any other run.
Successful activation records `data_lock.calibration` with `status: passed`, the evaluation path and its
`evaluation_sha256`. Provenance records (run lock, reference source hash) are kept when present but are not
required. `abench prepare` exits nonzero when any selected case remains failed or needs operator input. Update
`verify.csv` to active only after the reference passes.

## Withdraw an activation

On the operator checkout, this transaction sets a case back to `judge_pending` in its data lock; readers overlay the
lock on `oj.yaml`, which is not rewritten. Frozen data and evaluation records are kept. Run from the repository root:

```bash
python3 - CASE <<'PY'
from pathlib import Path
import sys
import yaml

root = Path.cwd()
sys.path.insert(0, str(root / 'tools'))
from prepare.artifacts import Publication, atomic_text

for case in sys.argv[1:]:
    lock_path = root / 'cases' / case / 'case' / 'data_lock.yaml'
    with Publication(root, case) as publication:
        lock = yaml.safe_load(lock_path.read_text())
        lock['activation'] = 'judge_pending'
        staged = publication.staging / 'data_lock.yaml'
        atomic_text(staged, yaml.safe_dump(lock, sort_keys=False), 0o644)
        publication.publish([(lock_path, staged)], last=(lock_path,))
PY
```
