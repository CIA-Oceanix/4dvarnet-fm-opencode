## 2026-12-08: L63 comparison notebook uses the shift300 models

**Summary:** `notebooks/l63_method_comparison.ipynb` now compares the shift300 checkpoints (D-Unet, CFM, SDA2, D-Unet+SDA2, ICTM, MM-Net, MM-Net-PhysGrad, Unrolling, Unrolling-PhysGrad, FDV1; FDV2 is added automatically once it has a checkpoint and result row) against the DA baselines. D-Unet shift1200 removed.
**Files modified:** `l63_notebook_data.py` — `L63_VARIANT` (default `shift300`, empty = old run), FDV1/FDV2 entries; `notebooks/l63_method_comparison.ipynb` — method lists, colors, text, re-executed; `eval_neural_l63.py` — shift1200 entries removed.
**Rationale:** the shift300 configuration is now the default.
**Verification:** notebook executed end to end; summary table matches the evaluation JSONs.
