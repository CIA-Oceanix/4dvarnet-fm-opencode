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

| Method | S0 RMSE | S0 EV | S0 CRPSS | S1 RMSE | S1 EV | S1 CRPSS |
|---|---|---|---|---|---|---|
| **A: DA baselines** | | | | | | |
| Strong-4DVar | 2.038 | 0.946 | – | 4.398 | 0.732 | – |
| Weak-4DVar | 2.041 | 0.946 | – | 4.398 | 0.732 | – |
| ETKF | 3.072 | 0.878 | 0.747 | 4.521 | 0.720 | 0.494 |
| EnKF | 2.922 | 0.889 | 0.759 | 4.511 | 0.721 | 0.516 |
| ETKS | 2.941 | 0.886 | 0.797 | 3.585 | 0.820 | 0.573 |
| **B: generative / diffusion** | | | | | | |
| D-Unet | 1.345 | 0.976 | – | 1.352 | 0.976 | – |
| CFM | 1.246 | 0.979 | **0.894** | 1.263 | 0.979 | **0.898** |
| SDA2 | 4.244 | 0.766 | 0.608 | 4.247 | 0.765 | 0.611 |
| ICTM | 3.662 | 0.823 | 0.674 | 3.806 | 0.809 | 0.667 |
| D-Unet+SDA2 | 1.376 | 0.975 | <u>0.863</u> | 1.416 | 0.974 | <u>0.865</u> |
| D-Unet+ICTM | 1.641 | 0.963 | 0.812 | 1.689 | 0.961 | 0.813 |
| **C: unrolled / learned solver** | | | | | | |
| MM-Net | 1.484 | 0.971 | – | 1.533 | 0.969 | – |
| MM-Net-Phys | 1.343 | 0.976 | – | 1.284 | 0.978 | – |
| MM-Net-PhysGrad | 1.399 | 0.974 | – | 1.439 | 0.973 | – |
| Unrolling | 1.184 | <u>0.981</u> | – | 1.187 | 0.981 | – |
| Unrolling-Phys | <u>1.160</u> | **0.982** | – | 1.126 | <u>0.983</u> | – |
| Unrolling-PhysGrad | **1.151** | **0.982** | – | 1.107 | **0.984** | – |
| FDV1 | 1.163 | **0.982** | – | <u>1.084</u> | **0.984** | – |
| FDV2 | 1.181 | <u>0.981</u> | – | 1.122 | <u>0.983</u> | – |
| FDV2-Phys | <u>1.160</u> | **0.982** | – | 1.113 | **0.984** | – |
| FDV2-PhysGrad | 1.171 | **0.982** | – | **1.083** | **0.984** | – |

Bold is the best value and underline the second best in each column (ties share the mark). CRPSS exists only for ensemble methods. Test set: 200 windows per case, 6 observations per window. SDA2 and ICTM (and the D-Unet hybrids) use the unconditional prior: no forcing and no parameters, so S1 does not corrupt their inputs.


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
