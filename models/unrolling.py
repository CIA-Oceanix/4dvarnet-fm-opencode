import torch
import torch.nn as nn
import torch.nn.functional as F

from models.monai_unet_adapter import MonaiUNet1D


class UnrollingNet(nn.Module):
    def __init__(self, state_dim: int = 3, hidden_channels=(32, 64, 128), n_iter: int = 10, step: float = 1.0,
                 num_res_blocks: int = 1, norm_num_groups: int = 8, dropout: float = 0.0,
                 use_mask: bool = False, share_weights: bool = True, init: str = "zeros",
                 prior: str = "none", prior_weight: float = 1.0, dt: float = 0.01,
                 phys_params=(10.0, 28.0, 8 / 3), phys_substeps: int = 1, learn_phys_params: bool = False,
                 norm_mean=None, norm_std=None, phys_input: str = "grad"):
        super().__init__()
        assert prior in ("none", "l63")
        assert phys_input in ("grad", "residual")
        assert init in ("zeros", "obs")
        self.state_dim = state_dim
        self.n_iter = n_iter
        self.step = step
        self.use_mask = use_mask
        self.init = init
        self.prior = prior
        self.prior_weight = prior_weight
        self.phys_input = phys_input
        self.phys = None
        if prior == "l63":
            from models.mmnet import L63Prior
            self.phys = L63Prior(state_dim, dt, *phys_params, substeps=phys_substeps, learn_params=learn_phys_params,
                                 mean=norm_mean, std=norm_std)
        n_nets = 1 if share_weights else n_iter
        self.nets = nn.ModuleList([
            MonaiUNet1D(state_dim=state_dim, obs_dim=state_dim * (2 if use_mask else 1) + (state_dim if prior == "l63" else 0),
                        hidden_channels=list(hidden_channels), num_res_blocks=num_res_blocks,
                        norm_num_groups=norm_num_groups, use_obs=True, dropout=dropout)
            for _ in range(n_nets)])

    def _prior_grad(self, x: torch.Tensor) -> torch.Tensor:
        keep = self.training and torch.is_grad_enabled()
        with torch.enable_grad():
            xr = x if (keep and x.requires_grad) else x.detach().requires_grad_(True)
            cost = 0.5 * self.prior_weight * ((xr - self.phys(xr)) ** 2).sum()
            (g,) = torch.autograd.grad(cost, xr, create_graph=keep)
        return g if keep else g.detach()

    def forward(self, batch) -> torch.Tensor:
        obs = batch.obs
        mask = (~torch.isnan(obs)).to(obs.dtype)
        y = torch.nan_to_num(obs, nan=0.0)
        x = torch.zeros_like(y) if self.init == "zeros" else y.clone()
        cond = torch.cat([y, mask], dim=-1) if self.use_mask else y
        cond = cond.transpose(1, 2)
        for k in range(self.n_iter):
            net = self.nets[k % len(self.nets)]
            c = cond
            if self.phys is not None:
                extra = self._prior_grad(x) if self.phys_input == "grad" else x - self.phys(x)
                c = torch.cat([cond, extra.transpose(1, 2)], dim=1)
            x = x - self.step * net(x.transpose(1, 2), obs=c).transpose(1, 2)
        return x

    def compute_loss(self, batch) -> torch.Tensor:
        return F.mse_loss(self(batch), batch.states)
