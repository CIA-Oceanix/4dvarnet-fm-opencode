## 2026-12-02: train.py generates the L63 norm stats when missing

**Summary:** `train.py` now computes and saves `experiments/l63_norm_stats.pt` (or `data.norm_stats_path`) from the training windows when the file does not exist, instead of failing on a fresh checkout. Writes are atomic (tmp file + `os.replace`) so concurrent jobs are safe.
**Files modified:** `data/normalization.py` — `compute_l63_norm_stats`, `ensure_l63_norm_stats`, `save_norm_stats_atomic`; `train.py` — the three L63 stats loads call `ensure_l63_norm_stats`; `precompute_l63_norm_stats.py` — now uses the shared function.
**Rationale:** `experiments/` is gitignored, so the stats file was a hidden machine-local dependency of every `normalize: true` L63 run.
**Verification:** regenerated stats are bit-identical to the existing `l63_norm_stats.pt`; a 1-epoch `train.py` run with a missing stats path created the file and trained; `pytest tests/ -k "normaliz or l63"`.
