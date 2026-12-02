# B-OPT-001 example submission (RankGate)

Demonstrates the v2 submission format: `optimizer.py` + `hparam_space.yaml` + arXiv-style design report `report/index.html` + `references.yaml`.
The report explains only the design rationale and contains no experiments or numerical results. The old design.md / sources.yaml etc. have moved to `sim/legacy_example/`.

The reference follows the original interface and routes every 2D parameter, including the tied embedding, through RankGate. Non-2D parameters use AdamW. It consumes only the original parameter, gradient, state, step, learning rate, hyperparameters and `Ops` operations; it does not infer an embedding identity or request parameter metadata.

The factored second moment normalizes its row factor before multiplying by the column factor. Multiplying the two tiny fp32 factors first can underflow to zero; an all-zero gradient then produces `0/0`. The adaptive denominator also has an explicit epsilon. Gate and RMS calculations stay on the tensor backend, avoiding per-parameter GPU-to-CPU synchronization. The fixed orthogonalization budget is one application of the public quintic Newton–Schulz helper; this changes the reference approximation, not the training protocol or comparator. The matrix branch retains Muon dimension scaling; one polynomial application acts as a quintic momentum preconditioner, rather than full orthogonalization, and its RMS need not equal the adaptive branch's exactly normalized 0.2 RMS.

These changes address a concrete numerical defect and avoid scalar synchronization without changing parameter routing or the public interface. They do not constitute a passing full-budget calibration; validate all seeds, held-out loss and timing before activation.
