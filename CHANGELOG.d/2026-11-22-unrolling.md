## 2026-11-22: Unrolling (UNet update) model

**Summary:** New `UnrollingNet` (`model_type: unrolling`): K unrolled iterations of `x <- x - step * UNet(x, y)` from x = 0, with y the NaN-filled observations. The UNet is MONAI 1-D, weights shared across iterations by default; optional mask channel, per-iteration weights and obs initialisation. Loss is MSE(x_K, truth).
**Files modified:** `models/unrolling.py` — new model; `train.py`, `training/lightning_module.py` — model_type wiring; `config/experiment/L63B_unrolling.yaml` — L63 config (same protocol as MM-Net); `tests/test_unrolling.py` — 5 tests.
**Rationale:** A learned-update unrolled baseline with no explicit cost gradient, to compare against MM-Net. Named `unrolling` (the paper-faithful model is `fdvnet`) to avoid clashing with the existing `fourdvarnet` solver (`models/fourdvarnet.py`).
**Verification:** `pytest tests/test_unrolling.py` — 5 passed; 1-epoch `train.py` smoke run on L63B_fdvnet completed end to end (not a real training run).
