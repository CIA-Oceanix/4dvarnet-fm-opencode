## 2026-12-10: Rename MM-Net-Phys / Unrolling-Phys to MM-Net-PhysGrad / Unrolling-PhysGrad

**Summary:** Both models take the gradient of the physical cost (Unrolling: `∇ₓ ½‖x − Φ(x)‖²` as a UNet input; MM-Net: `∇J` with `J` containing `½‖x − Φ(x)‖²`), not the residual, so they are renamed to match FDV2-PhysGrad (FDV2-Phys keeps the residual name).
**Files modified:** configs (`config/l63_models/{mmnet,unrolling}_physgrad.yaml`, `config/experiment/L63B*_{mmnet,unrolling}_physgrad*.yaml`), `eval_neural_l63.py`, `l63_notebook_data.py`, `notebooks/l63_method_comparison.ipynb`, `L63_NEURAL_MODELS.md`, `tests/test_mmnet.py`, changelog fragments; local `experiments/` folders, result JSON keys and notebook caches renamed the same way.
**Rationale:** Consistent naming: `-Phys` = residual input, `-PhysGrad` = gradient.
**Verification:** `pytest tests/test_mmnet.py tests/test_fdv2_phys.py` (35 passed); re-scoring the renamed checkpoints reproduces 1.399/1.439 (MM-Net-PhysGrad) and 1.151/1.107 (Unrolling-PhysGrad).
