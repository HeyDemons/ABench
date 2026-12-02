# U-DLM-005 reference submission

`sampler.py`: random-order unmasking with a cosine schedule on the frozen MDLM. Position order is independent of sampled token probabilities, so committing a draw does not preferentially retain high-probability tokens. Temperature one alone does not provide that property when draws are ranked by confidence. Design report: `report/index.html`; references: `references.yaml`.
