# L63 neural models

Repo: `https://github.com/CIA-Oceanix/4dvarnet-fm-opencode/tree/victor/l63`

Branch: `/victor/l63`

Code: `models/`, `train.py`, `eval_neural_l63.py`

Notebook visualization: `./notebooks/l63_method_comparison.ipynb`

## TO INVESTIGATE

- CRPS Results for ICTM and SDA2 looks suspicious, need to check its variance
- Need to check the train/test data inputs. Need to have the reesults for S0->S1 , S1->S0 (trained on -> Evaluated on) 

## Data

#### Window
- One Lorenz-63 trajectory `x` of shape `(T, 3) = (300, 3)` (`dt = 0.01`), batched to `(B, 300, 3)`
- Channels are `(X, Y, Z)`, z-scored per channel

#### Observations
- The full state, noisy (`R_var = 0.5`), at 6 times window (every 50 steps)
- `y` has shape `(B, 300, 3)`, zero-filled where unobserved. The mask `m` marks the observed times

#### S0 / S1
- S0 is the perfect-model case. S1 uses biased parameters (`bias_max = 0.2`)
- Training data is S0 and S1 windows in the same file
- The cross-case experiment below trains separately on S0 and on S1 (biased true system)

#### Shift300 training (default)
- Every default config trains with this augmentation (`data.train_shift_max: 300`, set in `config/l63_models/base.yaml`)
- Training trajectories starting at a random delta in `[0, 300]`
- Validation and test windows start at `t0 = 0`


## Models

### D-Unet
- **Default config:** `config/l63_models/directunet.yaml`
- **Input:** `y`
- **Loss:** `||x̂ − x||²`
- **Update:**
```
x̂ = UNet(y)
```

### CFM
- **Default config:** `config/l63_models/vanillacfm.yaml`
- **Input:** `(x_τ, y, τ)`
- **Loss:** `||v_θ − (x₁ − x₀)||²`, with `x_τ = (1−τ)·x₀ + τ·x₁`, `x₀ ~ N(0, σ²)`
- **Update:**
```
x = 0.5 * ε
for τ in grid(10 steps):
    x = x + Δτ * v_θ(x, y, τ)
# repeated for 30 members; the mean is the estimate
```

### SDA2
- **Default config:** `config/l63_models/sda2.yaml` (`monai_sda_prior`, unconditional)
- **Input:** `(x_τ, τ)`: no observations, no forcing, no parameters. Observations enter only through the guidance at sampling time
- **Loss:** `||v_θ − (x₁ − x₀)||² + 0.1·||∇ₜ v_θ − ∇ₜ(x₁ − x₀)||²` (the second term is the temporal-gradient loss, `use_gradient: true`)
- **Update:**
```
x = 0.5 * ε
for τ in grid(10 steps):
    v  = v_θ(x, τ)
    x̂₁ = x + (1 − τ) * v
    g  = grad_x ||m * (y − x̂₁)||²
    x  = x + Δτ * v − gw * g / ||g||
# gw tuned on validation windows (S0 and S1: 5.0); 30 members, the mean is the estimate
```

### D-Unet+SDA2
- **Default config:** none of its own; it uses the `directunet` and `sda2` checkpoints
- **Input:** the D-Unet estimate `x̂` and `y`
- **Loss:** none (both parts are pretrained)
- **Update:**
```
x = (1 − τ₀) * (0.5 * ε) + τ₀ * x̂
for τ in grid(τ₀ → 1):
    v  = v_θ(x, τ)
    x̂₁ = x + (1 − τ) * v
    g  = grad_x ||m * (y − x̂₁)||²
    x  = x + Δτ * v − gw * g / ||g||
# 30 members; (τ₀, gw) tuned on validation windows (S0 and S1: 0.5, 0.5)
```

### ICTM
- **Default config:** none of its own; it uses the `sda2` checkpoint
- **Input:** the SDA2 prior and `y`
- **Loss:** none (SDA2 is pretrained)
- **Update:**
```
x = 0.5 * ε
for τ in grid(100 steps):
    y_τ+Δτ = (τ+Δτ) * y + (1 − τ − Δτ) * x₀            # corrupted auxiliary path
    one Adam step (lr) on x:  λ * ||m * (x + Δτ * v_θ(x, τ) − y_τ+Δτ)||² − log p(x_τ)
    x = x + Δτ * v_θ(x, τ)                              # prior step
# 8 members averaged; (λ, lr) tuned on validation windows (S0 and S1: 1e6, 0.03)
```

### D-Unet+ICTM
- **Default config:** none of its own; it uses the `directunet` and `sda2` checkpoints
- **Input:** the D-Unet estimate `x̂` and `y`
- **Loss:** none (both parts are pretrained)
- **Update:** ICTM started at `τ₀`: only the steps from `τ₀` to 1 are run
```
x = (1 − τ₀) * (0.5 * ε) + τ₀ * x̂
for τ in grid(τ₀ → 1, 100 steps):
    y_τ+Δτ = (τ+Δτ) * y + (1 − τ − Δτ) * x₀            # x₀ is the noise part of the start
    one Adam step (lr) on x:  λ * ||m * (x + Δτ * v_θ(x, τ) − y_τ+Δτ)||² − log p(x_τ)
    x = x + Δτ * v_θ(x, τ)
# 8 members; (τ₀, λ, lr) tuned on validation windows (S0 and S1: 0.5, 1e6, 0.01)
```

### MM-Net
- **Default config:** `config/l63_models/mmnet.yaml`
- **Input:** `x_k`, `y`, `m` and a learned `Φ`, with cost `J(x) = ½·||m(y − x)||² + ½·||x − Φ(x)||²`
- **Loss:** `||x_K − x||² + ||Φ(x) − x||²`
- **Update:**
```
x = 1e-3 * ε
for k in range(10):
    p = UNet_curvature(x, ∇J(x))     # positive
    x = x − γ * p * ∇J(x)
```

### MM-Net-PhysGrad
- **Default config:** `config/l63_models/mmnet_physgrad.yaml`
- **Input:** `x_k`, `y`, `m` and `Φ` = one RK4 step of the L63 equations (fixed), with cost `J(x) = ½·||m(y − x)||² + ½·||x − Φ(x)||²`
- **Loss:** `||x_K − x||² + ||Φ(x) − x||²`, where `Φ` has no trainable parameters, so the second term is a constant (zero gradient) and only `||x_K − x||²` trains the model
- **Update:**
```
x = 1e-3 * ε
for k in range(10):
    p = UNet_curvature(x, ∇J(x))     # positive
    x = x − γ * p * ∇J(x)
```

### MM-Net-Phys
- **Default config:** `config/l63_models/mmnet_phys.yaml`
- **Input:** `x_k`, `y`, `m` and `Φ` = one RK4 step of the L63 equations (fixed), with cost `J(x) = ½·||m(y − x)||² + ½·||x − Φ(x)||²`; the curvature network receives `∇J(x_k)` and the physics residual `x_k − Φ(x_k)`
- **Loss:** `||x_K − x||² + ||Φ(x) − x||²`, where `Φ` has no trainable parameters, so the second term is a constant and only `||x_K − x||²` trains the model
- **Update:**
```
x = 1e-3 * ε
for k in range(10):
    p = UNet_curvature(x, [∇J(x), x − Φ(x)])     # positive
    x = x − γ * p * ∇J(x)
```

### Unrolling
- **Default config:** `config/l63_models/unrolling.yaml`
- **Input:** `(x_k, y)`
- **Loss:** `||x_K − x||²`
- **Update:**
```
x = 0
for k in range(10):
    x = x − UNet_k(x, y)
```

### Unrolling-Phys
- **Default config:** `config/l63_models/unrolling_phys.yaml`
- **Input:** `(x_k, y, x_k − Φ_phys(x_k))`, with `Φ_phys` the RK4 L63 step
- **Loss:** `||x_K − x||²`
- **Update:**
```
x = 0
for k in range(10):
    x = x − UNet_k(x, y, x − Φ_phys(x))
```

### Unrolling-PhysGrad
- **Default config:** `config/l63_models/unrolling_physgrad.yaml`
- **Input:** `(x_k, y, ∇ₓ ½·||x_k − Φ_phys(x_k)||²)`, with `Φ_phys` the RK4 L63 step
- **Loss:** `||x_K − x||²`
- **Update:**
```
x = 0
for k in range(10):
    x = x − UNet_k(x, y, ∇ₓ ½·||x − Φ_phys(x)||²)
```

### FDV1
- **Default config:** `config/l63_models/fdv1.yaml`
- **Input:** `concat(x_k, y)` and the iteration index
- **Loss:** `||x_K − x||²`
- **Update:**
```
x = sqrt(0.1) * ε
for k in range(10):
    x = clip(x − (1/10) * UNet(x, y, k))
```

### FDV2
- **Default config:** `config/l63_models/fdv2.yaml`
- **Input:** `concat((y − x_k)*m, x_k − Φ(x_k), x_k, m)` and the iteration index, with `Φ` a learned UNet
- **Loss:** `||x_K − x||² + 0.01·(||sg(x_K) − Φ(sg(x_K))||² + ||x − Φ(x)||²)`, where `sg` is stop-gradient. `Φ` is frozen inside the solver loss and trained at 0.1× the learning rate
- **Update:**
```
x = sqrt(0.1) * ε
for k in range(10):
    x = clip(x − (1/10) * UNet((y − x)*m, x − Φ(x), x, m, k))
```

### FDV2-Phys
- **Default config:** `config/l63_models/fdv2_phys.yaml`
- **Input:** `concat((y − x_k)*m, x_k − Φ_phys(x_k), x_k, m)` and the iteration index, with `Φ_phys` the fixed RK4 L63 step (FDV2's layout without the learned `Φ`)
- **Loss:** `||x_K − x||²` (no auxiliary loss: there is no learned `Φ`)
- **Update:**
```
x = sqrt(0.1) * ε
for k in range(10):
    x = clip(x − (1/10) * UNet((y − x)*m, x − Φ_phys(x), x, m, k))
```

### FDV2-PhysGrad
- **Default config:** `config/l63_models/fdv2_physgrad.yaml`
- **Input:** `concat((y − x_k)*m, ∇ₓ ½·||x_k − Φ_phys(x_k)||², x_k, m)` and the iteration index
- **Loss:** `||x_K − x||²`
- **Update:**
```
x = sqrt(0.1) * ε
for k in range(10):
    x = clip(x − (1/10) * UNet((y − x)*m, ∇ₓ ½·||x − Φ_phys(x)||², x, m, k))
```


## Results 

Notebook visualization: `./notebooks/l63_method_comparison.ipynb`


#### Cases
- **Neural models:** 13 models trained once per case (26 runs, 1200 epochs, seed 42, `config/experiment/L63X_<model>_<s0|S1>.yaml`). SDA2 and D-Unet serve ICTM and the hybrids. Each checkpoint is scored on both test sets
- **Tuned hyperparameters:** guidance weight, τ₀, λ and lr of SDA2, ICTM and the hybrids are tuned on the validation windows of the train case, then applied to both test sets
- **DA baselines:** no training, just evaluation. Thats why results velues repeat between collumns
- Results: `experiments/l63_cross/eval/` (DA), `experiments/l63_cross/eval_train_<s0|S1>/` (neural), `experiments/l63_cross/cross_table_final.json`

#### RMSE
| Method | train S0 → test S0 | train S0 → test S1 | train S1 → test S0 | train S1 → test S1 |
|---|---|---|---|---|
| **A: DA baselines** | | | | |
| Strong-4DVar | 2.038 | 8.762 | 2.038 | 8.763 |
| Weak-4DVar | 2.038 | 8.762 | 2.225 | 9.114 |
| ETKF | 2.775 | 9.079 | 2.705 | 8.676 |
| EnKF | 2.506 | 8.660 | 2.627 | 8.701 |
| ETKS | 2.125 | 9.833 | 2.014 | 11.716 |
| **B: generative / diffusion** | | | | |
| D-Unet | 1.153 | 6.703 | 1.486 | 1.487 |
| CFM | 1.121 | 6.554 | 1.495 | 1.753 |
| SDA2 | 2.446 | 6.647 | 4.189 | 6.737 |
| ICTM | 3.050 | 6.654 | 3.900 | 6.287 |
| D-Unet+SDA2 | 1.164 | 6.734 | 1.501 | 1.541 |
| D-Unet+ICTM | 1.260 | 6.435 | 1.576 | 1.791 |
| **C: unrolled / learned solver** | | | | |
| MM-Net | 1.239 | 6.862 | 1.846 | 1.651 |
| MM-Net-Phys | 1.127 | 6.904 | 1.679 | 1.633 |
| MM-Net-PhysGrad | 1.163 | 6.549 | 1.715 | 1.880 |
| Unrolling | 1.132 | **6.421** | <u>1.392</u> | 1.516 |
| Unrolling-Phys | **1.100** | 6.566 | 1.516 | 1.391 |
| Unrolling-PhysGrad | 1.146 | 6.619 | 1.454 | 1.658 |
| FDV1 | <u>1.114</u> | <u>6.432</u> | 1.393 | 1.498 |
| FDV2 | 1.135 | 6.582 | 1.395 | 1.489 |
| FDV2-Phys | 1.115 | 6.554 | 1.560 | **1.357** |
| FDV2-PhysGrad | 1.150 | 6.542 | **1.320** | <u>1.385</u> |

#### EV
| Method | train S0 → test S0 | train S0 → test S1 | train S1 → test S0 | train S1 → test S1 |
|---|---|---|---|---|
| Strong-4DVar | 0.946 | 0.376 | 0.946 | 0.376 |
| Weak-4DVar | 0.946 | 0.376 | 0.936 | 0.323 |
| ETKF | 0.900 | 0.330 | 0.905 | 0.388 |
| EnKF | 0.918 | 0.390 | 0.910 | 0.384 |
| ETKS | 0.939 | 0.211 | 0.945 | -0.122 |
| D-Unet | 0.982 | 0.634 | 0.970 | 0.982 |
| CFM | 0.983 | 0.650 | 0.970 | 0.975 |
| SDA2 | 0.923 | 0.641 | 0.773 | 0.630 |
| ICTM | 0.880 | 0.640 | 0.804 | 0.679 |
| D-Unet+SDA2 | 0.982 | 0.631 | 0.970 | 0.981 |
| D-Unet+ICTM | 0.979 | 0.662 | 0.966 | 0.974 |
| MM-Net | 0.980 | 0.618 | 0.953 | 0.978 |
| MM-Net-Phys | 0.983 | 0.612 | 0.962 | 0.978 |
| MM-Net-PhysGrad | 0.982 | 0.651 | 0.961 | 0.971 |
| Unrolling | 0.983 | 0.664 | 0.974 | 0.981 |
| Unrolling-Phys | 0.984 | 0.649 | 0.969 | 0.984 |
| Unrolling-PhysGrad | 0.983 | 0.643 | 0.972 | 0.978 |
| FDV1 | 0.984 | 0.663 | 0.974 | 0.982 |
| FDV2 | 0.983 | 0.647 | 0.974 | 0.982 |
| FDV2-Phys | 0.983 | 0.650 | 0.968 | 0.985 |
| FDV2-PhysGrad | 0.982 | 0.651 | 0.977 | 0.984 |

#### CRPSS (ensemble methods only)
| Method | train S0 → test S0 | train S0 → test S1 | train S1 → test S0 | train S1 → test S1 |
|---|---|---|---|---|
| ETKF | 0.773 | 0.224 | 0.775 | 0.322 |
| EnKF | 0.794 | 0.324 | 0.773 | 0.342 |
| ETKS | 0.843 | 0.246 | 0.844 | 0.305 |
| CFM | 0.906 | 0.704 | 0.865 | 0.903 |
| SDA2 | 0.805 | 0.677 | 0.630 | 0.595 |
| ICTM | 0.794 | 0.670 | 0.681 | 0.661 |
| D-Unet+SDA2 | 0.892 | 0.679 | 0.849 | 0.890 |
| D-Unet+ICTM | 0.867 | 0.685 | 0.823 | 0.853 |

Bold is the best RMSE and underline the second best in each column

Seed 42 only, 200 test windows, 6 observations per window



## Running te code

#### Clone and install
```
git clone git@github.com:CIA-Oceanix/4dvarnet-fm-opencode.git
cd 4dvarnet-fm-opencode
git checkout victor/l63
pip install -r requirements.txt
```

#### Check reproducibility
```
python scripts/check_l63_reproducibility.py
```
- Data: Regenerates 6 L63 windows and compares them with `l63_results/reproducibility_reference.json` (they should be identical)
- Model training: Trains a tiny seeded D-Unet and compares its weights and test RMSE

#### Train a model
```
python train.py --config-name l63_models/<name>
```
- Seed 42, 1200 epochs, 6 observations per window
- Output goes to `experiments/L63_<name>_seed42/` (checkpoint in `checkpoints/stage1_best.ckpt`)
- Z-score statistics are created on first use (`experiments/l63_norm_stats.pt`)
- Window cached in `dataset_cache/`

#### Evaluate
```
python eval_neural_l63.py --ckpt-root experiments --methods <name> --obs-interval 50
```
- Scores the 200 test windows of S0 and S1 and writes `table2_l63_neural_obs50.json`

#### Cross-case experiment
```
python train.py --config-name experiment/L63X_<model>_<s0|S1>
python eval_cross_l63.py --family neural --train-cases s0 S1
python eval_cross_l63.py --family da
python eval_cross_l63.py --family da4dvar
```
- `scripts/plan_l63_cross.py` splits the 26 runs over the GPUs; `scripts/launch_l63_cross.sh` 
