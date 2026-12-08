## 2026-11-22: 4DVarNet (Fablet et al. 2020) with a CNN solver

**Summary:** New `FourDVarNet` (`model_type: fdvnet`): explicit variational cost `U = 0.5(l_obs*|mask(x-y)|^2 + l_prior*|x-Phi(x)|^2)`, learned two-scale GENN prior Phi (central tap of the first conv zeroed, avg-pool/ConvTranspose coarse branch), and the paper's CNN solver `g <- C[alpha*grad U, g_prev]`, `x <- x - atan(g)`. The gradient comes from autodiff and is back-propagated through (create_graph) so Phi and the solver train jointly; supervised MSE or unsupervised cost loss. No LSTM solver.
**Files modified:** `models/fdvnet.py` — new model; `train.py`, `training/lightning_module.py` — wiring; `config/experiment/L63B_fdvnet.yaml` — L63 config; `tests/test_fdvnet.py` — 9 tests. The earlier UNet-update model is kept as `unrolling` (`models/unrolling.py`, see 2026-11-22-unrolling).
**Rationale:** Faithful implementation of the paper's architecture; the RK4/ODE prior and the LSTM solver are not implemented.
**Verification:** `pytest tests/test_fdvnet.py tests/test_unrolling.py` — 14 passed; 1-epoch `train.py` smoke runs of both configs completed.
