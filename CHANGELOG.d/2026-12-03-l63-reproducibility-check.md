## 2026-12-03: Script de checagem de reprodutibilidade do L63

**Summary:** `scripts/check_l63_reproducibility.py` regenera 6 janelas L63 (treino/S0/S1) e treina um DirectUNet minúsculo com seed 42 na CPU via `train.py` (8 janelas, 10 épocas), comparando com `l63_results/reproducibility_reference.json`. Cada checagem sai IDENTICAL / CLOSE / DIFFERENT; `--write-reference` gera a referência, `--gpu` treina na GPU.
**Files modified:** `scripts/check_l63_reproducibility.py` — novo; `l63_results/reproducibility_reference.json` — referência (RTX A5000, torch 2.8.0, numpy 2.4.6).
**Rationale:** Verificar de forma rápida (~1-2 min) que dados e treino seedado são reproduzíveis em outros computadores.
**Verification:** mesma máquina, duas execuções: 15/15 checks idênticos (dados, pesos e RMSE); janelas regeneradas na A5000 idênticas bit a bit às do cache `dataset_cache/d3f0eddb...` gerado na outra máquina (RTX 2070): 6/6.
