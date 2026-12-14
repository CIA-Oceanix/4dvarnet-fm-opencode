## 2026-12-14: L63 cross-case DA results fix

**Summary:** `eval_cross_l63.py --family da` no longer scores Strong/Weak 4D-Var (the untuned whole-window setup gave RMSE 7.7 on S0 instead of 2.04); they come only from `--family da4dvar` (tuned sub-window). The two rows were removed from `cross_da_obs50.json`. The outputs of `notebooks/l63_method_comparison.ipynb` were cleared (it read results of the removed shift300 experiment).
**Files modified:** `eval_cross_l63.py` — DA method list; `notebooks/l63_method_comparison.ipynb` — cleared outputs.
**Rationale:** the table of record used the tuned 4D-Var; the stale rows in the JSON could be mistaken for results.
**Verification:** `eval_cross_l63.py --family da4dvar` reproduces Strong-4DVar S0 -> S0 = 2.038.
