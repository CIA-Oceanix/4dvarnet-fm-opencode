"""Adapter exposing MONAI's DiffusionModelUNet with the same call signature as
models.unet.UNet1D, for prototyping (see /homes/rfablet/.claude/plans/monai-diffunet-prototype.md).

monai==1.6.0 requires torch==2.8.0+cu126, and both are now pinned in
requirements.txt: `fdv-monai-proto` is the project's single default env (see
AGENTS.md "Conda environment"). This replaces the earlier two-env split, where
monai lived in its own requirements-monai.txt env because an attempt to add it
to the then-standard torch==2.4.1+cu121 env broke CUDA for everything else --
torch 2.8.0+cu126 has since been verified to keep CUDA working on every GPU
this project runs on and to reproduce 2.4.1's numerics bit-identically. Other
importers still guard the import (see evaluation/neural_inference.py's
try/except), so the codebase also stays importable in a monai-less env.

Verified directly against the installed monai==1.6.0 wheel:
- DiffusionModelUNet.forward(x, timesteps, context=None, class_labels=None, ...)
  takes a raw (N,) float tensor for `timesteps` and embeds it with a plain
  sinusoidal encoding (args = timesteps * freqs, max_period=10000) -- the same
  formula as this repo's own SinusoidalEmbedding. A continuous tau in [0, 1]
  is passed through directly; no num_train_timesteps / integer-step config
  needed.
- Constructor kwarg is `channels`, not `num_channels`.

Upstream bug patched here (not a MONAI config issue): monai.networks.nets.
diffusion_model_unet.DiffusionUNetResnetBlock.forward hardcodes the temb
broadcast as `[:, :, None, None]` for spatial_dims == 2 and unconditionally
`[:, :, None, None, None]` otherwise -- there is no spatial_dims == 1 branch,
so with spatial_dims=1 the addition broadcasts incorrectly and corrupts the
output shape (confirmed: forward crashes/produces garbage without this
patch). We monkeypatch only this one method, only when spatial_dims == 1 is
requested, rather than editing the installed package.
"""

import torch
import torch.nn as nn

from monai.networks.nets import diffusion_model_unet as _dmu
from monai.networks.nets import DiffusionModelUNet

from models.interpolant import LinearInterpolant
from models.sda import ConditionalPriorCFM, UnconditionalPriorCFM
from models.vanilla_cfm import PredictStateCFM, VanillaCFM

_PATCHED_1D_RESBLOCK = False


def _patch_resblock_for_1d() -> None:
    global _PATCHED_1D_RESBLOCK
    if _PATCHED_1D_RESBLOCK:
        return

    def patched_forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = x
        h = self.norm1(h)
        h = self.nonlinearity(h)
        if self.upsample is not None:
            x = self.upsample(x)
            h = self.upsample(h)
        elif self.downsample is not None:
            x = self.downsample(x)
            h = self.downsample(h)
        h = self.conv1(h)
        if self.spatial_dims == 1:
            temb = self.time_emb_proj(self.nonlinearity(emb))[:, :, None]
        elif self.spatial_dims == 2:
            temb = self.time_emb_proj(self.nonlinearity(emb))[:, :, None, None]
        else:
            temb = self.time_emb_proj(self.nonlinearity(emb))[:, :, None, None, None]
        h = h + temb
        h = self.norm2(h)
        h = self.nonlinearity(h)
        h = self.conv2(h)
        # MONAI's own DiffusionUNetResnetBlock has no dropout mechanism at all
        # (no constructor arg, no layer) -- unlike UNet1D.ConvBlock, which
        # applies real nn.Dropout before its residual add. `dropout` is
        # attached as a submodule post-construction (see MonaiUNet1D.__init__)
        # so this comparison isn't silently missing regularization.
        if hasattr(self, "dropout"):
            h = self.dropout(h)
        output: torch.Tensor = self.skip_connection(x) + h
        return output

    _dmu.DiffusionUNetResnetBlock.forward = patched_forward
    _PATCHED_1D_RESBLOCK = True


class MonaiUNet1D(nn.Module):
    """Drop-in-shaped replacement for models.unet.UNet1D backed by MONAI's
    DiffusionModelUNet, restricted to spatial_dims=1 with attention disabled
    (see plan: MONAI's attention reshape has no spatial_dims==1 branch
    either -- a second, separate gap from the ResBlock bug patched above).

    Conditioning: obs is concatenated onto the state along the channel axis
    before the backbone call (matching FDV's channel-concat convention),
    rather than using UNet1D's separate ConditionEncoder-style branch.
    """

    def __init__(
        self,
        state_dim: int = 3,
        obs_dim: int = None,
        hidden_channels: list = None,
        num_res_blocks: int = 2,
        norm_num_groups: int = 8,
        use_obs: bool = True,
        output_dim: int = None,
        dropout: float = 0.1,
        output_init_std: float = 0.0,
    ):
        super().__init__()
        _patch_resblock_for_1d()

        if hidden_channels is None:
            hidden_channels = [32, 64, 128]
        self.state_dim = state_dim
        self.obs_dim = obs_dim if obs_dim is not None else state_dim
        self.use_obs = use_obs
        self.output_dim = output_dim if output_dim is not None else state_dim

        in_channels = state_dim + (self.obs_dim if use_obs else 0)

        self.backbone = DiffusionModelUNet(
            spatial_dims=1,
            in_channels=in_channels,
            out_channels=self.output_dim,
            channels=tuple(hidden_channels),
            attention_levels=tuple(False for _ in hidden_channels),
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
        )
        if dropout > 0:
            for module in self.backbone.modules():
                if isinstance(module, _dmu.DiffusionUNetResnetBlock):
                    module.dropout = nn.Dropout(dropout)
        if output_init_std > 0:
            # DiffusionModelUNet's final output conv is zero_module()-
            # initialized by MONAI itself (self.backbone.out[-1], a
            # GroupNorm -> SiLU -> zero-weighted Convolution sequence) --
            # safe/standard for an ordinary diffusion target (compared
            # against a real, externally-supplied, nonzero label every
            # step, so the zero-init gradient at that layer is nonzero from
            # step 1 and training escapes it immediately). NOT safe when
            # this network is used as models.fourdvarnet's prior_residual
            # operator: there, Phi(x)=x+f(x) and prior_cost=||x-Phi(x)||^2
            # algebraically collapses to ||f(x)||^2 -- a pure self-penalty
            # on this network's own output with an exact critical point at
            # f(x)=0, i.e. AT the zero-init starting point. Every gradient
            # path that could move this layer's weight away from 0 (the aux
            # prior_cost loss, the per-iteration g_prior signal, and the
            # deep double-backward path from the outer supervised loss) is
            # then provably zero too (each is proportional to f(x) and/or
            # to this very weight, chain-rule), so the layer is a permanent
            # fixed point, confirmed empirically on a real trained
            # checkpoint (models/fourdvarnet.py::FourDVarNetSolver's
            # prior_residual, job 53509, 2026-09-14: the final conv's
            # weight norm was still bit-for-bit 0.0 after 300+ epochs).
            # Overriding zero_module's exact-zero init here with a small
            # nonzero std breaks that fixed point (2*f(x) is then nonzero
            # from step 1, same mechanism that makes zero-init safe for an
            # ordinary externally-targeted diffusion loss) -- the caller
            # (FourDVarNetSolver) only ever passes this for prior_unet when
            # prior_residual=True; self.unet (the main solver) is
            # unaffected (its own supervised loss compares against the
            # true state directly, no such self-referential collapse).
            final_conv = self.backbone.out[-1]
            conv_module = final_conv.conv if hasattr(final_conv, "conv") else final_conv
            nn.init.normal_(conv_module.weight, mean=0.0, std=output_init_std)
            if conv_module.bias is not None:
                nn.init.zeros_(conv_module.bias)

    def forward(
        self,
        x: torch.Tensor,
        obs: torch.Tensor = None,
        x_tau: torch.Tensor = None,
        tau: torch.Tensor = None,
        energy_terms: list = None,
    ) -> torch.Tensor:
        B = x.shape[0]
        inp = x
        if self.use_obs:
            if obs is None:
                raise ValueError("use_obs=True but obs is None")
            inp = torch.cat([x, obs], dim=1)
        timesteps = tau if tau is not None else torch.zeros(B, device=x.device, dtype=x.dtype)
        return self.backbone(inp, timesteps)


def interpolate_observations(obs: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Linear interpolation over time of (B, T, D) ``obs`` known where ``observed`` (B, T) is True, held constant at the ends."""
    B, T, _ = obs.shape
    idx = torch.arange(T, device=obs.device).expand(B, T)
    prev = torch.cummax(torch.where(observed, idx, torch.full_like(idx, -1)), dim=1).values
    nxt = torch.flip(torch.cummin(torch.flip(torch.where(observed, idx, torch.full_like(idx, T)), [1]), dim=1).values, [1])
    prev_c, nxt_c = prev.clamp(0, T - 1), nxt.clamp(0, T - 1)
    prev = torch.where(prev < 0, nxt_c, prev_c)
    nxt = torch.where(nxt >= T, prev, nxt_c)
    span = (nxt - prev).clamp_min(1).to(obs.dtype)
    w = torch.where(nxt == prev, torch.zeros_like(span), (idx - prev).to(obs.dtype) / span).unsqueeze(-1)
    gather = lambda i: torch.gather(obs, 1, i.unsqueeze(-1).expand(-1, -1, obs.shape[-1]))
    return (1 - w) * gather(prev) + w * gather(nxt)


class MonaiDirectUNet(nn.Module):
    """MonaiUNet1D-backed drop-in for models.direct_unet.DirectUNet: same
    FlowMatchingBatch-taking forward() (obs/forcing/params -> single-pass
    state regression via a zeroed state input + channel-concat conditioning),
    so it plugs into train.py's model_type dispatch (model_factory /
    evaluate_model / save_trajectories) exactly where "direct_unet" does.
    """

    def __init__(self, state_dim=24, hidden_channels=None, dropout=0.1, param_dim=0,
                 cond_extra_dim=0, num_res_blocks=2, norm_num_groups=32,
                 use_mask=False, interp_input=False, residual=False):
        super().__init__()
        self.state_dim = state_dim
        self.param_dim = param_dim
        self.cond_extra_dim = cond_extra_dim
        self.use_mask = use_mask
        self.interp_input = interp_input
        self.residual = residual
        if hidden_channels is None:
            hidden_channels = [64, 128, 256]
        self.monai_unet = MonaiUNet1D(
            state_dim=state_dim,
            obs_dim=state_dim + cond_extra_dim + (state_dim if interp_input else 0) + (1 if use_mask else 0),
            hidden_channels=hidden_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            use_obs=True,
            dropout=dropout,
        )

    def forward(self, batch):
        obs = batch.obs
        forcing = batch.forcing
        params = batch.params
        B, T, D = obs.shape
        obs_clean = torch.nan_to_num(obs, nan=0.0)
        if self.cond_extra_dim > 0:
            cond = torch.cat([obs_clean, forcing.unsqueeze(-1)], dim=-1)
            if self.param_dim > 0:
                params_t = params.unsqueeze(1).expand(B, T, -1)
                cond = torch.cat([cond, params_t], dim=-1)
        else:
            cond = obs_clean
        observed = ~torch.isnan(obs[..., 0])
        interp = interpolate_observations(obs_clean, observed) if (self.interp_input or self.residual) else None
        if self.interp_input:
            cond = torch.cat([cond, interp], dim=-1)
        if self.use_mask:
            cond = torch.cat([cond, observed.unsqueeze(-1).to(cond.dtype)], dim=-1)
        x = torch.zeros(B, D, T, device=obs.device)
        tau = torch.zeros(B, device=obs.device)
        out = self.monai_unet(x, obs=cond.transpose(1, 2), tau=tau).transpose(1, 2)
        return out + interp if self.residual else out


class MonaiVanillaCFM(VanillaCFM):
    """MonaiUNet1D-backed drop-in for VanillaCFM: identical CFM training/
    sampling logic (inherited unchanged -- forward/compute_cfm_loss/sample
    only ever call ``self.unet(...)``, and MonaiUNet1D's forward has the same
    (x, obs=, tau=) shape as UNet1D's), only the backbone construction
    differs. Subclassing VanillaCFM (rather than composing) means
    ``isinstance(model, VanillaCFM)`` dispatch in evaluation/neural_inference.py
    picks this up automatically -- no eval-side changes needed.
    """

    def __init__(self, state_dim=3, hidden_channels=None, time_emb_dim=64,
                 N_outer=10, sigma_prior=0.5, dropout=0.1, train_tau_0_only=False,
                 param_dim=4, cond_extra_dim=0, num_res_blocks=2, norm_num_groups=32):
        nn.Module.__init__(self)
        self.cond_extra_dim = cond_extra_dim
        self.param_dim = param_dim
        self.unet = MonaiUNet1D(
            state_dim=state_dim,
            obs_dim=state_dim + cond_extra_dim,
            hidden_channels=hidden_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            use_obs=True,
            dropout=dropout,
        )
        self.interpolant = LinearInterpolant(nu=1.0)
        self.N_outer = N_outer
        self.sigma_prior = sigma_prior
        self.state_dim = state_dim
        self.train_tau_0_only = train_tau_0_only


class MonaiPredictStateCFM(PredictStateCFM):
    """MonaiUNet1D-backed drop-in for PredictStateCFM (V3): identical
    mean-prediction contract -- the network returns ``mu = E[x1|x_tau,y]`` and
    ``sample`` integrates ``v = (mu - x)/(1 - tau)`` -- with only the backbone
    construction differing. Everything else is inherited unchanged, since
    ``forward``/``compute_loss``/``sample`` only ever call ``self.unet(...)``
    and ``MonaiUNet1D.forward`` matches ``UNet1D``'s ``(x, obs=, tau=)``
    signature and return shape.

    Subclassing (rather than composing) keeps the
    ``isinstance(model, (PredictStateCFM, TweedieCFM))`` dispatch in
    ``evaluation/neural_inference.py`` and the ``psi_of`` mu-predicting path in
    ``evaluation/psi_decomposition.py`` working with no changes on either side
    -- the same reason ``MonaiVanillaCFM`` subclasses ``VanillaCFM``.
    """

    def __init__(self, state_dim=3, hidden_channels=None, time_emb_dim=64,
                 N_outer=10, sigma_prior=0.5, dropout=0.1, train_tau_0_only=False,
                 param_dim=4, cond_extra_dim=0, num_res_blocks=2, norm_num_groups=32,
                 **tau_options):
        nn.Module.__init__(self)
        self._init_tau_options(**tau_options)
        self.cond_extra_dim = cond_extra_dim
        self.param_dim = param_dim
        self.hidden_channels = hidden_channels if hidden_channels is not None else [64, 128, 256]
        self.time_emb_dim = time_emb_dim
        self.unet = MonaiUNet1D(
            state_dim=state_dim,
            obs_dim=state_dim + cond_extra_dim,
            hidden_channels=hidden_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            use_obs=True,
            output_dim=state_dim,
            dropout=dropout,
        )
        self.interpolant = LinearInterpolant(nu=1.0)
        self.N_outer = N_outer
        self.sigma_prior = sigma_prior
        self.state_dim = state_dim
        self.train_tau_0_only = train_tau_0_only


class MonaiUnconditionalPriorCFM(UnconditionalPriorCFM):
    """MonaiUNet1D-backed drop-in for UnconditionalPriorCFM (SDA1): same
    unconditional p(x_1) prior contract, only the backbone construction
    differs. Subclassing keeps the ``isinstance(model, (UnconditionalPriorCFM,
    ConditionalPriorCFM))`` dispatch in evaluation/neural_inference.py and
    ``eval_sda_l96.py``'s guided-sampler path working unchanged.
    """

    def __init__(self, state_dim=3, hidden_channels=None, time_emb_dim=64,
                 N_outer=10, sigma_prior=0.5, dropout=0.1,
                 num_res_blocks=2, norm_num_groups=32):
        nn.Module.__init__(self)
        self.unet = MonaiUNet1D(
            state_dim=state_dim,
            hidden_channels=hidden_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            use_obs=False,
            dropout=dropout,
        )
        self.interpolant = LinearInterpolant(nu=1.0)
        self.N_outer = N_outer
        self.sigma_prior = sigma_prior
        self.state_dim = state_dim
        self.train_tau_0_only = False


class MonaiConditionalPriorCFM(ConditionalPriorCFM):
    """MonaiUNet1D-backed drop-in for ConditionalPriorCFM (SDA2/SDA3): same
    params+forcing-conditioned prior contract (obs never a network input,
    only ``_cond``'s forcing+params tensor), only the backbone construction
    differs.
    """

    def __init__(self, state_dim=3, param_dim=8, hidden_channels=None, time_emb_dim=64,
                 N_outer=10, sigma_prior=0.5, dropout=0.1,
                 num_res_blocks=2, norm_num_groups=32, use_forcing=True):
        nn.Module.__init__(self)
        self.param_dim = param_dim
        self.use_forcing = use_forcing
        self.unet = MonaiUNet1D(
            state_dim=state_dim,
            obs_dim=1 + param_dim,
            hidden_channels=hidden_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            use_obs=True,
            dropout=dropout,
        )
        self.interpolant = LinearInterpolant(nu=1.0)
        self.N_outer = N_outer
        self.sigma_prior = sigma_prior
        self.state_dim = state_dim
        self.train_tau_0_only = False
