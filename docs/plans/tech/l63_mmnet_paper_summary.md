# Majorization-Minimization Networks (Tran et al., IEEE TNNLS 2026) — architecture, loss, algorithm

**Status:** NOTES — reading notes on the MM-Net paper, following its notation; maps it to `models/mmnet.py` (2026-11-19).

Source: "Majorization-Minimization Networks for Inverse Problems: An Application to EEG Imaging",
Le Minh Triet Tran, S. Reynaud, R. Fablet, A. Merlini, F. Rousseau, M. Q. Pham (`IEEE_TNNLS_2026_Triet-2.pdf`).
Equation numbers below are the paper's. Only the main text (pp. 1-7) was used; the appendix proofs were not read. The paper's closed-form
bound (Proposition 1) is left out: this model uses MSE.

## 1. Idea in one paragraph

Solve an ill-posed inverse problem by an unrolled **majorization-minimization (MM)** solver. Do not learn a
whole optimizer: keep the analytic update $\mathbf{x} \leftarrow \mathbf{x} - \gamma\,\mathbf{p}\odot\mathbf{g}$ and learn only the
**diagonal curvature majorant** $\mathbf{p}$ with a recurrent network. $\mathbf{p}$ is **projected on an interval**
$[\underline{p}, \overline{p}]$, where $\overline{p}$ is an upper bound estimated from the loss by power iteration +
Hessian-vector products (HVP), so every step remains a valid MM step and descends. The learned regularizer $\Phi$ is
trained in a bilevel setup.

## 2. Problem setup

Notation: bold upper-case = matrices, bold lower-case = vectors, $\odot$ Hadamard product, $\mathrm{Diag}(\mathbf{v})$ diagonal matrix.

Observation model (1):

$$
\mathbf{y} = \mathbf{L}\mathbf{x} + \boldsymbol{\varepsilon}, \qquad \mathbf{x}\in\mathbb{R}^{s},\ \mathbf{y}\in\mathbb{R}^{n},\ \mathbf{L}\in\mathbb{R}^{n\times s}\ (s>n,\ \text{ill-posed})
\tag{1}
$$

Lower-level (variational) problem (2):

$$
\hat{\mathbf{x}}(\boldsymbol{\theta}) = \arg\min_{\mathbf{x}\in\mathbb{R}^{s}}\ u(\mathbf{x};\mathbf{y},\boldsymbol{\theta}) = f(\mathbf{y},\mathbf{L}\mathbf{x}) + \lambda\, h\big(\Phi(\mathbf{x};\boldsymbol{\theta})\big)
\tag{2}
$$

- $f$: data fidelity, twice differentiable, $\mu_f$-Lipschitz gradient.
- $\Phi:\mathbb{R}^{s}\to\mathbb{R}^{m}$: learned representation (twice differentiable, parameters $\boldsymbol{\theta}$);
  $h$: prior function with $\mu_h$-Lipschitz gradient. $h(\Phi(\mathbf{x};\boldsymbol{\theta}))$ is the regularization term.
- $\lambda>0$: trade-off.

## 3. Quadratic MM

**Definition 1.** For $\xi:\mathbb{R}^{s}\to\mathbb{R}$ differentiable and a reference point $\bar{\mathbf{x}}$, the quadratic surrogate is

$$
Q(\mathbf{x},\bar{\mathbf{x}}) = \xi(\bar{\mathbf{x}}) + (\mathbf{x}-\bar{\mathbf{x}})^{\top}\nabla\xi(\bar{\mathbf{x}}) + \tfrac12 (\mathbf{x}-\bar{\mathbf{x}})^{\top}\mathbf{P}_{\bar{\mathbf{x}}}(\mathbf{x}-\bar{\mathbf{x}})
\tag{3}
$$

with $\mathbf{P}_{\bar{\mathbf{x}}}\in\mathbb{R}^{s\times s}$ symmetric positive definite. $\mathbf{P}_{\bar{\mathbf{x}}}$ satisfies the
**majorant condition** if

$$
\xi(\mathbf{x}) \le Q(\mathbf{x},\bar{\mathbf{x}}) \qquad \forall\,\mathbf{x}\in\mathbb{R}^{s}
\tag{4}
$$

Minimizing $Q$ gives the MM update:

$$
\hat{\mathbf{x}} = \bar{\mathbf{x}} - \mathbf{P}_{\bar{\mathbf{x}}}^{-1}\nabla\xi(\bar{\mathbf{x}})
\tag{5}
$$

A dense $\mathbf{P}^{-1}$ is expensive, so a **diagonal** majorant is used: $\mathbf{P}_{\bar{\mathbf{x}}}^{-1}=\mathrm{Diag}(\mathbf{p})$
with $\mathbf{p}\in\mathbb{R}^{s}$, hence

$$
\mathbf{P}_{\bar{\mathbf{x}}}^{-1}\nabla\xi(\bar{\mathbf{x}}) = \mathbf{p}\odot\nabla\xi(\bar{\mathbf{x}})
$$

## 4. Automatic curvature bound by power iteration + HVP (Section IV-B)

If $u$ is twice differentiable, the tightest local bound on the gradient Lipschitz constant is the Hessian spectral norm:

$$
\big\|\nabla^2 u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})\big\| = \lambda_{\max}\big(\nabla^2 u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})\big)
$$

By the Rayleigh-Ritz theorem:

$$
\lambda_{\max} = \max_{\|\mathbf{v}\|=1}\ \mathbf{v}^{\top}\big(\nabla^2 u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})\big)\mathbf{v}
\tag{8}
$$

The Hessian-vector product comes from one extra reverse-mode pass (Pearlmutter):

$$
\nabla\big(\nabla u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})^{\top}\mathbf{v}\big) = \nabla^2 u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})\,\mathbf{v}
$$

Power iteration from a random unit vector $\mathbf{v}_0$:

$$
\mathbf{v}_{k+1} = \frac{\nabla^2 u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})\,\mathbf{v}_k}{\big\|\nabla^2 u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})\,\mathbf{v}_k\big\|}
$$

**Algorithm 1 — Hessian spectral norm estimation via power iteration**

```
Input : gradient ∇u(x; y, θ), state x, iterations K
Init  : v_0 ~ N(0, I),  v_0 ← v_0 / ‖v_0‖
for k = 0 … K−1:
    u_k     = ∇( ∇u(x; y, θ)ᵀ v_k )        # HVP via autodiff
    v_{k+1} = u_k / ‖u_k‖
λ̂_max = v_Kᵀ ∇( ∇u(x; y, θ)ᵀ v_K )
return v̂ = v_K, λ̂_max
```

The upper curvature bound is then

$$
\overline{p} = \frac{1}{\hat{\lambda}_{\max}}
$$

## 5. Bilevel formulation (Section V-A)

Supervised bilevel problem, with training pairs $(\mathbf{x},\mathbf{y})$:

$$
\hat{\boldsymbol{\theta}} = \arg\min_{\boldsymbol{\theta}}\ \mathbb{E}\big[\ell\big(\mathbf{x},\hat{\mathbf{x}}(\boldsymbol{\theta})\big)\big]
\tag{9a}
$$

$$
\text{s.t.}\quad \hat{\mathbf{x}}(\boldsymbol{\theta}) = \arg\min_{\mathbf{x}}\ u(\mathbf{x};\mathbf{y},\boldsymbol{\theta})
\tag{9b}
$$

$\Phi$ is an auto-encoder (as in 4DVarNet, Fablet et al.) giving the regularization term. Convergence to stationary
points follows from standard results for bilevel problems with truncated (fixed-$I$) inexact inner solvers.

## 6. Solver architecture with a learned curvature majorant (Section V-B)

Gradient of the lower-level energy at iteration $i$:

$$
\mathbf{g}^{i} = \nabla_{\mathbf{x}}\, u(\mathbf{x}^{i};\mathbf{y},\boldsymbol{\theta})
$$

Diagonal majorant predicted by two recurrent modules:

$$
\tilde{\mathbf{p}}(\mathbf{x}^{i},\mathbf{g}^{i}) = \mathcal{F}_1(\mathbf{g}^{i};\theta_1)\ \odot\ \mathcal{F}_2\big(\mathbf{x}^{i},\ \mathcal{F}_1(\mathbf{g}^{i};\theta_1);\ \theta_2\big)
\tag{10}
$$

- $\mathcal{F}_1$ extracts gradient-dependent features; $\mathcal{F}_2$ refines them using the current state.
- Hidden states carry temporal consistency across iterations.
- In the paper, $\mathcal{F}_1$ and $\mathcal{F}_2$ are **ConvLSTM** cells.

Projection on a valid interval:

$$
\mathbf{p}^{i} = \mathrm{proj}_{\mathcal{C}^{i}}\big(\tilde{\mathbf{p}}^{i}\big), \qquad
\mathcal{C}^{i} = \big\{\mathbf{p}\in\mathbb{R}^{s}:\ \underline{p}\,\mathbf{1}\le\mathbf{p}\le\overline{p}^{\,i}\,\mathbf{1}\big\}
\tag{11}
$$

- $\underline{p}>0$ (lower bound): keeps positivity.
- $\overline{p}^{\,i}$ (upper bound): $\overline{p}^{\,i}=1/\hat{\lambda}_{\max}$ from Algorithm 1.
  With $\mathbf{p}^{i}\in\mathcal{C}^{i}$ the diagonal matrix is a valid majorant.

**Algorithm 2 — Bilevel optimization**

```
Input : training set (x, y, L), I, J ∈ N, 0 < γ < 2
Init  : x^0 ∈ dom u,  θ^0 ∈ dom ℓ
for j = 0 … J−1:
    for i = 0 … I−1:                                   # lower-level solver
        x^{i+1}(θ^j) = x^i(θ^j) − γ p( x^i(θ^j), g^i ) ⊙ g^i
    end for
    x̂(θ^j) = x^I(θ^j)
    θ^{j+1} = argmin_θ ℓ( x, x̂(θ^j) )                 # upper-level solver
end for
Output: θ^J
```

The lower-level update is

$$
\mathbf{x}^{i+1}(\boldsymbol{\theta}^{j}) = \mathbf{x}^{i}(\boldsymbol{\theta}^{j}) - \gamma\,\mathbf{p}\big(\mathbf{x}^{i}(\boldsymbol{\theta}^{j}),\mathbf{g}^{i}\big)\odot\mathbf{g}^{i}
$$

and $\gamma\in(0,2)$ is the relaxation factor (the descent lemma needs a step below $2/L$).

## 7. Losses (as used in this repository, MSE)

Lower level, with $\mathbf{M}$ the 0/1 observation mask, $c=$ `cost_scale` ($0.5$), $w=$ `prior_weight`:

$$
u(\mathbf{x};\mathbf{y},\boldsymbol{\theta}) = c\Big[\ \big\|\mathbf{M}\odot(\mathbf{y}-\mathbf{x})\big\|^{2} + w\,\big\|\mathbf{x}-\Phi(\mathbf{x};\boldsymbol{\theta})\big\|^{2}\ \Big]
$$

Upper level, with $\Delta_t$ the temporal difference and $g=$ `grad_weight`:

$$
\ell(\mathbf{x},\hat{\mathbf{x}}) = \big\|\hat{\mathbf{x}}-\mathbf{x}\big\|^{2} + \big\|\Phi(\mathbf{x};\boldsymbol{\theta})-\mathbf{x}\big\|^{2} + g\,\big\|\Delta_t\hat{\mathbf{x}}-\Delta_t\mathbf{x}\big\|^{2}
$$

$\Phi$ is the conv prior. Initialization $\mathbf{x}^{0}=10^{-3}\,\mathcal{N}(\mathbf{0},\mathbf{I})$ (`init_std`), and $I=$ `n_iter` $=10$ lower-level iterations.

## 8. Mapping to this repository (`models/mmnet.py`)

| Paper | `MMNet` |
|---|---|
| $\mathbf{y}=\mathbf{L}\mathbf{x}+\boldsymbol{\varepsilon}$ | masked observations $\mathbf{y}=\mathbf{M}\mathbf{x}$ (diagonal $\mathbf{L}$, NaN mask) |
| $u=f(\mathbf{y},\mathbf{L}\mathbf{x})+\lambda h(\Phi(\mathbf{x}))$ | `cost = c·[‖M(y−x)‖² + w‖x−φ(x)‖²]` |
| $\Phi$ (auto-encoder) | `ConvPrior` (dilated Conv1d + SiLU) |
| $\mathcal{F}_1,\mathcal{F}_2$ ConvLSTM, $\tilde{\mathbf{p}}=\mathcal{F}_1\odot\mathcal{F}_2$ | `LSTMCurvature` (`f1`, `f2` as `LSTMCell`, `p̃ = feat ⊙ head2`) |
| projection (11) | `torch.minimum(p̃.clamp_min(p_min), bar)` (`lstm_bound`) |
| $\overline{p}=1/\hat{\lambda}_{\max}$ (Algorithm 1) | `bar = 1/(κ λ̂)` with `hessian_spectral_estimate` / `hvnorm` |
| analytic bound | `bound_estimator: analytic`, a certified bound for the MSE energy (see `l63_mmnet_analytic_bound.md`) |
| $\gamma$ | `step` |
| $\mathbf{x}^{0}\sim 10^{-3}\mathcal{N}(\mathbf{0},\mathbf{I})$ | `init_std = 1e-3` |
| upper-level loss $\ell$ | `compute_loss` (`rec + prior reconstruction`, MSE) |
