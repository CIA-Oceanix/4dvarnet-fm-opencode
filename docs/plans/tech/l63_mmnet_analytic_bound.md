# MM-Net: certified analytic step-size bound

**Status:** NOTES — derivation of the `analytic` bound estimator in `models/mmnet.py` (2026-11-17).

Code: `models/mmnet.py` — `conv_operator_norm_bound`, `prior_lipschitz_constants`, `MMNet.analytic_hessian_bound`, `MMNet._upper_bound` (`bound_estimator: analytic`).
Configs: `L63B_mmnet_an_lstm`, `L63B_mmnet_an_bound`. Tests: `tests/test_mmnet.py` (last three).

## 1. What problem it solves

MM-Net unrolls gradient-type steps on an energy `E(x)`:

```
x_{t+1} = x_t - gamma * P_t ⊙ ∇E(x_t)          (gamma = `step`, P_t = majorant / step-size field)
```

Descent lemma: if `‖∇²E‖₂ ≤ L_H` around `x_t`, then for a scalar step `s = gamma·p`

```
E(x - s g) ≤ E(x) - s (1 - s L_H / 2) ‖g‖²
```

so the cost strictly decreases whenever `0 < s < 2 / L_H`. The goal of the bound is to **guarantee** this
by capping `p` with a number computed from the model, with no estimation:

```
p̄ = 1.999 / (gamma · L_H)       so that  gamma · p ≤ p̄ · gamma = 1.999 / L_H < 2 / L_H
```

The previous bounds (`rayleigh`, `hvnorm`) *estimate* `L_H` with a few power iterations
(Hessian-vector products), which gives a lower estimate of the true norm: no guarantee.
The analytic bound computes an **upper bound** on `L_H` from the weights alone. This is the idea of the
paper's `compute_bound_analytical` (`l2o_optimizer.py`), adapted to our energy.

With the LSTM (`curvature: lstm_bound`) the step field is `P = min(clamp_min(P̃, p_min), p̄)`, so the
guarantee holds for any network output.

## 2. The energy

```
E(x) = c · [ ‖M ⊙ (y - x)‖²  +  w · ‖x - φ(x)‖² ]
```

- `c = cost_scale` (0.5), `w = prior_weight`, `M` = 0/1 observation mask, `y` = observations (0 where missing).
- `φ` = `ConvPrior`: `Conv1d → SiLU → … → Conv1d` (dilated, zero padding, 6 convs, 5 SiLU, last conv linear).
- `x` is the whole window `(T × 3)` flattened; norms are per sample.

## 3. Hessian of E

Data term: `∇²[c‖M(y−x)‖²] = 2c·diag(M)`, so `‖·‖ ≤ 2c` (mask entries ≤ 1).

Prior term: with residual `r(x) = x - φ(x)` and Jacobian `J = ∂φ/∂x`:

```
∇²[c w ‖r‖²] = 2 c w · [ (I - J)ᵀ (I - J)  -  Σ_i r_i ∇²φ_i(x) ]
```

Triangle inequality gives

```
‖∇²E‖ ≤ 2c · [ 1  +  w · ( ‖I - J‖²  +  ‖r‖ · ‖Σ_i r̂_i ∇²φ_i‖ ) ]
```

and the two prior ingredients are bounded by

- `‖I - J‖ ≤ 1 + ‖J‖ ≤ 1 + Lφ`, with `Lφ` = Lipschitz constant of `φ`;
- `‖Σ_i r_i ∇²φ_i‖ ≤ ‖r‖ · Lφ'`, with `Lφ'` = Lipschitz constant of the Jacobian `J(x)`.

Final formula (`analytic_hessian_bound`, evaluated per sample at the current `x`):

```
L_H(x) = 2c · [ 1 + w · ( (1 + Lφ)²  +  ‖x - φ(x)‖₂ · Lφ' ) ]
p̄(x)  = 1.999 / ( gamma · L_H(x) )          clamped to [1e-12, p_cap]
```

`‖x - φ(x)‖` is the only quantity that depends on `x`; `Lφ`, `Lφ'` depend only on the weights.

## 4. Lipschitz constants of the prior

Write `φ(x) = W₆ σ(W₅ σ(… σ(W₁ x)))` (biases do not affect Lipschitz constants), `n_j = ‖W_j‖₂` the
operator norm of conv `j`, and `n_act = 5` the number of SiLU layers. SiLU constants (numerical sup):

```
s1 = sup |σ'|  = 1.0998394         s2 = sup |σ''| = 0.5
```

**Lφ** (product of layer norms, each SiLU is s1-Lipschitz):

```
Lφ = s1^{n_act} · ∏_{j=1..6} n_j
```

**Lφ'** (Lipschitz constant of the Jacobian). `J(x) = W₆ D₅ W₅ … D₁ W₁`, with `D_k = diag σ'(h_k)`,
`h_k` the pre-activation of layer `k`. Moving `x` changes one `D_k` at a time; `‖D_k(x) - D_k(x')‖ ≤ s2 ‖h_k(x) - h_k(x')‖`
and `‖h_k(x) - h_k(x')‖ ≤ s1^{k-1} (∏_{j≤k} n_j) ‖x - x'‖`. Summing over the layer that moved
(telescoping the product):

```
Lφ' = s1^{n_act - 1} · s2 · ( ∏_{j=1..6} n_j ) · Σ_{k=1..n_act}  s1^{k-1} · ∏_{j≤k} n_j
```

## 5. Operator norm of a conv layer

`n_j = ‖W_j‖₂` must hold for any window length `T` and zero padding. A zero-padded conv on a finite window is a
finite section of an infinite Toeplitz operator, whose norm equals the maximum over frequencies of the
largest singular value of its **symbol**:

```
S(ω) = Σ_k  W[:, :, k] · exp(-i ω k d)         (d = dilation, W[:, :, k] is the C_out × C_in tap k)
n_j ≤ sup_ω σ_max( S(ω) )
```

`conv_operator_norm_bound` evaluates `σ_max(S(ω))` on a grid of `N = 256` frequencies and makes it a
true upper bound by adding the worst-case variation between grid points:

```
n_j = max_{ω_g} σ_max(S(ω_g))  +  (π / N) · Σ_k |k d| · ‖W[:, :, k]‖₂         (× (1 + 1e-5))
```

(`|dσ_max/dω| ≤ ‖S'(ω)‖ ≤ Σ_k |k d| ‖W_k‖₂`, and any ω is within `π/N` of a grid point.)
Verified against the dense operator for d = 1, 2, 4 in the tests.

## 6. How it is computed at runtime

Every unrolled iteration (`MMNet._upper_bound`, `torch.no_grad`):

1. For the 6 convs, compute the symbol on 256 frequencies (batched SVD of `256 × C_out × C_in` matrices) → `n_j`.
2. Assemble `Lφ`, `Lφ'` with the formulas of §4 (a few scalar products).
3. `resid = ‖x − φ(x)‖` per sample (one prior forward pass).
4. `L_H` from §3, `bar = 1.999 / (gamma · L_H)`, clamp to `[1e-12, p_cap]`.
5. Use `bar` as `p` (`curvature: bound`) or as the cap of the LSTM output (`curvature: lstm_bound`).

No Hessian-vector product and no second-order graph (`create_graph` is not needed); the bound is detached,
so the outer loss does not see it.

## 7. Properties and caveats

- **Certified for the Hessian at `x_t`**, not along the whole segment `[x_t, x_{t+1}]`: the descent lemma
  strictly needs a bound over the segment. The paper's bound is also pointwise. `‖x − φ(x)‖` could be bounded globally
  to make it fully rigorous.
- **Very conservative.** At init (hidden 32, default init) `Lφ ≈ 6`, `Lφ' ≈ 59`, so `L_H ≈ 1.5e3`
  and `p̄ ≈ 1.3e-3` (gamma = 1), while the true Hessian norm is ≈ 2 (HVP bound `p̄ ≈ 1`).
  A product of per-layer norms loses all alignment between layers, and the `Lφ'` term grows with `‖r‖`.
- **Not trainable through the bound** (detached), so nothing pushes the prior to become smoother.
  The paper reduces this gap with a norm-constrained AE (`NonexpansiveConv1DAE`); the equivalent here would
  be spectral-normalising the conv weights so `n_j ≤ 1`, giving `Lφ ≤ s1^5 ≈ 1.6`.
- MSE energy only (asserted); the cosine energy would need different constants.
- Differences from the paper's formula: the paper's energy is a cosine data + cosine prior term with
  `L` (leadfield) and ReLU AE (residual curvature 0 inside an activation region); ours is MSE with a
  smooth SiLU prior, so the `‖r‖ Lφ'` term (SiLU second derivative) plays the role of the paper's
  `B_res` term.
