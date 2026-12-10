## 2026-12-08: L63 FDV1/FDV2 use the Unrolling UNet

**Summary:** `config/l63_models/fdv1.yaml` and `fdv2.yaml` now use the UNet of Unrolling (1 res block, 8 norm groups, no dropout) instead of 2 res blocks / 32 groups / dropout 0.1.
**Files modified:** `config/l63_models/fdv1.yaml`, `config/l63_models/fdv2.yaml`, `config/experiment/L63B50_fdv1_unrollunet_e300.yaml` (300-epoch ablation)
**Rationale:** at 300 epochs FDV1 with Unrolling's UNet reached test RMSE 1.239 / 1.319 (S0 / S1) versus 1.399 / 1.390 for the old FDV1 trained 1200 epochs; the update step size (1/N) is not the cause (Unrolling with step 0.1: 1.259 / 1.270 at 300 epochs).
**Verification:** 300-epoch ablation scored on the 200 test windows; 1200-epoch retrains of FDV1/FDV2 in progress (old runs kept as `L63B50_fdv{1,2}_oldunet_shift300_seed42`).
