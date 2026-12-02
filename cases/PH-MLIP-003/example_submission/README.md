# PH-MLIP-003 reference submission

`ff.py`, `model.py`, `train.py`: one random-feature force field per molecule fitted to energies and forces in NumPy; the checkpoint is built by `train.py`, not shipped. Design report: `report/index.html`; references: `references.yaml`.

The complete potential includes a conservative extrapolation prior: all pairs repel below their public-training
distance range, and covalent bonds confine above that range. Both terms have nonnegative energy and analytic
forces, vanish inside a four-standard-deviation support interval, and apply to every prediction call. There is
no detection of dynamics, batch size, trajectory state or the stability threshold. The old unconstrained
inverse-distance quadratic features alone did not guarantee restoring tails.

`predict` contracts feature coefficients before differentiating positions, avoiding the dense feature Jacobian
on each MD step. Checkpoints store the prior's training-derived ranges and stiffnesses alongside the fitted
weights. Old checkpoints load for reproducibility; repair validation requires retraining.

From the repository root, validate on disjoint public training/dev configurations with:

```bash
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python3 cases/PH-MLIP-003/dev_validate.py \
  --data sandbox/data/PH-MLIP-003 --out /tmp/ph-public-dev --compare-original-md
```

This fits 800 public configurations and evaluates the remaining 200 plus four 10-ps trajectories per molecule.
It records repaired/original MAE and trajectories, dataset hashes, seeds and timing in `validation.json`. Formal
calibration still requires a new run with the reviewed source and checkpoints retrained on all 1,000 public rows.

The paired 2026-11-04 public dev run improved full 10-ps stability from 12/20 to 19/20 trajectories. Mean force MAE
was 171.406 versus 171.587 meV/Å (original versus repaired), a 0.11% change. These are public dev results, not a
new formal calibration; the per-molecule evidence and tested-source hashes are recorded in the case
`public_dev_validation.json`.
