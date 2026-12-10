## 2026-12-02: Default L63 model configs in `config/l63_models/`

**Summary:** One default config per L63 model (DirectUNet, VanillaCFM, SDA2, 4DVarNet, Unrolling, MM-Net) at 6 observations per window (obs_interval 50), sharing `base.yaml`; each uses the best variant at 6 obs (MM-Net: UNet curvature with HVP bound; Unrolling: plain, no physical prior).
**Files modified:** `config/l63_models/*.yaml` — new; each sets `experiment_id: L63_<model>`.
**Rationale:** Single, self-describing entry point per model instead of choosing among the `L63B*` sweep variants. Run with `python train.py --config-name l63_models/<model>`.
**Verification:** Hydra compose of all six; resolved config equals the corresponding `L63B50_*` config (apart from `experiment_id` and the unused inherited `monai_direct_unet` block in the two flow configs).

**Update:** `base.yaml` sets `training.seed: 42` (model init, batch order, MM-Net power-iteration vectors); runs get an `_seed42` suffix in the experiment id. Seeded runs matched to ~1e-6 in weights and identical test RMSE on one GPU; unseeded runs diverged.

**Update:** added `mmnet_physgrad.yaml` and `unrolling_physgrad.yaml` (physical L63 prior: RK4 one-step residual with nominal sigma/rho/beta) next to the learned/no-physical-model `mmnet.yaml` and `unrolling.yaml`. Both resolve identically to `L63B50_mmnet_physgrad` / `L63B50_unrolling_physgrad` apart from `experiment_id` and the seed.
