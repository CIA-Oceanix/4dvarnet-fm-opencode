## 2026-11-29: MM-Net UNet with no bound and Armijo backtracking on gamma

**Summary:** New `unet_free` curvature (p = exp(.) > 0, no clamp, no HVP bound) plus optional Armijo backtracking of the step gamma (start 1.8, halved up to 8 times, step skipped if no halving gives descent), so the unrolled cost is monotone for any UNet output.
**Files modified:** `models/mmnet.py` — `unet_free`, `_backtrack_gamma`; `train.py` — passes `backtrack*`/`armijo`; `eval_neural_l63.py` — `MM-Net-UNet-backtrack`; `config/experiment/L63B50_mmnet_unet_backtrack.yaml`; `tests/test_mmnet.py` — monotonicity with a huge step, non-monotone without backtracking, gradients reach the UNet.
**Rationale:** Replace the estimated Hessian bound by an exact, checkable descent condition.
**Verification:** `pytest tests/test_mmnet.py` passes; obs50 test RMSE 6.74 (S0) / 6.74 (S1): the Armijo cap on gamma*p prevents the learned solver from overshooting, so it does not learn; 40 iterations and 30 epochs gave ~8.9.
