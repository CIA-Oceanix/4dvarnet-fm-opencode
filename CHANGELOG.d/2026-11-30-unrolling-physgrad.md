## 2026-11-30: Unrolling with the physical L63 prior

**Summary:** `UnrollingNet(prior="l63")` feeds the UNet update the gradient of the physical weak-constraint prior cost 0.5*lambda*||x - Phi_phys(x)||^2 (RK4 one-step residual, nominal sigma/rho/beta, via `L63Prior`) in addition to y; trained at obs50 together with MM-Net-PhysGrad.
**Files modified:** `models/unrolling.py` — `prior`, `_prior_grad`; `train.py` — passes the prior options; `eval_neural_l63.py` — `Unrolling-PhysGrad`; `config/experiment/L63B50_unrolling_physgrad.yaml`, `L63B50_mmnet_physgrad.yaml`; `tests/test_mmnet.py`.
**Rationale:** Test the physical model as a prior for the UNet-update solver as for MM-Net.
**Verification:** `pytest tests/test_mmnet.py -k unrolling_physgrad` passes; 1200-epoch trainings at 6 obs (obs50, 200 test windows, `experiments/l63_phys_obs50/`): Unrolling-PhysGrad S0 RMSE 1.478 / S1 1.627; MM-Net-PhysGrad (UNet curvature) S0 1.928 / S1 2.011.
