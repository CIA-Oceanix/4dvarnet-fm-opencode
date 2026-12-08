# L63 neural models

Repo: `https://github.com/CIA-Oceanix/4dvarnet-fm-opencode/tree/victor/l63`

Branch: `/victor/l63`

Code: `models/`, `train.py`, `eval_neural_l63.py`

Notebook visualization: `./notebooks/l63_method_comparison.ipynb`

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
- **Default config:** `config/l63_models/sda2.yaml`
- **Input:** `(x_τ, τ)`, no observations
- **Loss:** `||v_θ − (x₁ − x₀)||²`, unconditional
- **Update:**
```
x = 0.5 * ε
for τ in grid(10 steps):
    v  = v_θ(x, τ)
    x̂₁ = x + (1 − τ) * v
    g  = grad_x ||m * (y − x̂₁)||²
    x  = x + Δτ * v − gw * g / ||g||
```

### D-Unet+SDA2
- **Default config:** none of its own; it uses the `directunet` and `sda2` checkpoints
- **Input:** the D-Unet estimate `x̂` and `y`
- **Loss:** none (both parts are pretrained)
- **Update:**
```
x = (1 − τ₀) * (0.5 * ε) + τ₀ * x̂
for τ in grid(τ₀ → 1):
    same step as SDA2
```

### ICTM
- **Default config:** none of its own; it uses the `sda2` checkpoint
- **Input:** the SDA2 prior and `y`
- **Loss:** none (SDA2 is pretrained)
- **Update:**
```
x = 0.5 * ε
for τ in grid(10 steps):
    x = x + Δτ * v_θ(x, τ)                      # prior step
    repeat Adam steps on  λ * ||m * (x − y)||² − log p(x_τ)
# 8 members averaged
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

### MM-Net-Phys
- **Default config:** `config/l63_models/mmnet_phys.yaml`
- **Input:** as MM-Net, but `Φ` is one RK4 step of the L63 equations (fixed)
- **Loss:** same as MM-Net, but `Φ` has no trainable parameters, so `||Φ(x) − x||²` is a constant (zero gradient) and only `||x_K − x||²` trains the model
- **Update:**
```
same loop as MM-Net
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


## Results 

Notebook visualization: `./notebooks/l63_method_comparison.ipynb`

| Method | S0 RMSE | S0 EV | S0 CRPSS | S1 RMSE | S1 EV | S1 CRPSS |
|---|---|---|---|---|---|---|
| Strong-4DVar | 2.044 | 0.946 | – | 4.399 | 0.731 | – |
| Weak-4DVar | 2.039 | 0.946 | – | 4.398 | 0.732 | – |
| ETKF | 2.907 | 0.889 | 0.747 | 4.489 | 0.722 | 0.494 |
| EnKF | 2.787 | 0.898 | 0.759 | 4.499 | 0.722 | 0.516 |
| ETKS | 2.603 | 0.911 | 0.797 | 3.516 | 0.826 | 0.573 |

| Method | S0 RMSE | S0 EV | S0 CRPSS | S1 RMSE | S1 EV | S1 CRPSS |
|---|---|---|---|---|---|---|
| D-Unet | 1.345 | 0.976 | – | 1.352 | 0.976 | – |
| CFM | 1.246 | 0.979 | <u>0.894</u> | 1.263 | 0.979 | 0.898 |
| SDA2 | 1.264 | 0.979 | 0.892 | 3.599 | 0.831 | 0.680 |
| ICTM | 1.178 | 0.981 | 0.892 | 2.756 | 0.901 | 0.772 |
| D-Unet+SDA2 | 1.109 | 0.984 | 0.906 | 1.427 | 0.972 | <u>0.849</u> |

| Method | S0 RMSE | S0 EV | S0 CRPSS | S1 RMSE | S1 EV | S1 CRPSS |
|---|---|---|---|---|---|---|
| MM-Net | 1.484 | 0.971 | – | 1.533 | 0.969 | – |
| MM-Net-Phys | 1.399 | 0.974 | – | 1.439 | 0.973 | – |
| Unrolling | 1.184 | 0.981 | – | <u>1.187</u> | <u>0.981</u> | – |
| Unrolling-Phys | <u>1.151</u> | <u>0.982</u> | – | 1.107 | 0.984 | – |
| FDV1 | 1.399 | 0.974 | – | 1.390 | 0.974 | – |
| FDV2 | 1.586 | 0.967 | – | 1.500 | 0.971 | – |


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
