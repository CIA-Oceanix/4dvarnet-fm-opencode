## 2026-11-20: MM-Net UNet curvature head

**Summary:** Added `unet_const` / `unet_bound` curvature modes to MM-Net: a 1-D MONAI UNet over (x, g) replaces the LSTM that predicts the per-element step scale p (p = p_init * exp(out), output conv zero-initialised so it starts as a constant step). Stateless across unrolled iterations.
**Files modified:** `models/mmnet.py` — `UNetCurvature`, new curvature modes; `train.py` — `unet_channels` option; `config/experiment/L63B_mmnet_unet.yaml` — new config; `tests/test_mmnet.py` — 3 new tests.
**Rationale:** Replace the recurrent curvature head with a UNet, as requested.
**Verification:** `pytest tests/test_mmnet.py` — 23 passed. Not yet trained.
