## 2026-11-27: ICTM flow-prior baseline for L63

**Summary:** Added Iterative Corrupted Trajectory Matching (Zhang et al., NeurIPS 2024, Algorithm 1) as an L63 neural method `ICTM`, using the unconditional SDA2 flow as the prior, with (lambda, lr) tuned on the validation windows.
**Files modified:** `evaluation/ictm_sampler.py` — sampler (Tweedie score from the velocity, Hutchinson trace term, Adam on x_t); `eval_neural_l63.py` — `ICTM` method and tuning grid; `tests/test_ictm_sampler.py` — score identity, trace, data-fit and shape tests.
**Rationale:** Compare the MAP-style flow-prior approach against the guided (SDA2) and conditional (CFM) flows at the default 6 observations per window.
**Verification:** `pytest tests/test_ictm_sampler.py` passes; 6 obs (obs50, 200 test windows): ICTM S0 RMSE 2.236 / S1 3.289 (`experiments/l63_ictm/`); also added the MM-Net LSTM / UNet no-bound variants to `eval_neural_l63.py` and trained them at obs50.

**Update 2026-11-30 (v2):** the first run (trace on, 1 member) was dominated by a ~10% failure tail of single-start MAP runs. Rerun with the trace term off, grid lam {1e5,1e6,1e7} x lr {0.01,0.03,0.1}, 4-member tuning and 8-member mean at test: S0 RMSE 1.498 / S1 2.437 (obs50, `experiments/l63_ictm_v2/`). Dropping the trace term deviates from the paper's Algorithm 1.
