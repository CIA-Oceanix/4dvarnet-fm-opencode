## 2026-12-01: L63 method-comparison notebook at 6 observations with the new models

**Summary:** `notebooks/l63_method_comparison.ipynb` now runs at the default 6 observations per window (`L63_OBS_INTERVAL`, default 50; 10 keeps the old setting) and adds ICTM, the MM-Net variants (LSTM/UNet, no-bound, backtrack, physical prior), 4DVarNet, Unrolling and Unrolling-PhysGrad.
**Files modified:** `l63_notebook_data.py` — interval-aware trajectory cache, `load_rows()` merging the sweep/ICTM/phys result tables, neural trajectories for all methods; `notebooks/l63_method_comparison.ipynb` — method lists, colours, reconstruction subset, table lookup.
**Rationale:** Show the new methods next to the baselines in the notebook at the default observation density.
**Verification:** `l63_notebook_data.py s0|s1` builds the obs50 caches; notebook executed end to end.
