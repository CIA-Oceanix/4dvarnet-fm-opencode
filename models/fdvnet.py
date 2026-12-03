import torch
import torch.nn as nn
import torch.nn.functional as F


class GENN(nn.Module):
    """Gibbs-energy CNN: phi(psi(x)), psi a conv whose central tap is zero so that Phi cannot be the identity."""

    def __init__(self, state_dim: int, channels: int = 32, kernel: int = 5, n_layers: int = 2):
        super().__init__()
        assert kernel % 2 == 1
        self.psi = nn.Conv1d(state_dim, channels, kernel, padding=kernel // 2)
        centre = torch.ones_like(self.psi.weight)
        centre[..., kernel // 2] = 0.0
        self.register_buffer("centre_mask", centre)
        layers = []
        for _ in range(n_layers):
            layers += [nn.ReLU(), nn.Conv1d(channels, channels, 3, padding=1)]
        layers += [nn.ReLU(), nn.Conv1d(channels, state_dim, 1)]
        self.phi = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.conv1d(x, self.psi.weight * self.centre_mask, self.psi.bias, padding=self.psi.padding[0])
        return self.phi(z)


class TwoScalePhi(nn.Module):
    """Phi(x) = Up(Phi1(Dw(x))) + Phi2(x), Dw = average pooling, Up = ConvTranspose1d (paper Eq. 10)."""

    def __init__(self, state_dim: int, channels: int = 32, kernel: int = 5, n_layers: int = 2, two_scale: bool = True):
        super().__init__()
        self.fine = GENN(state_dim, channels, kernel, n_layers)
        self.two_scale = two_scale
        if two_scale:
            self.coarse = GENN(state_dim, channels, kernel, n_layers)
            self.up = nn.ConvTranspose1d(state_dim, state_dim, 2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fine(x)
        if self.two_scale:
            T = x.shape[-1]
            coarse = self.coarse(F.avg_pool1d(x, 2, ceil_mode=True))
            out = out + self.up(coarse)[..., :T]
        return out


class CNNSolver(nn.Module):
    """g_{k+1} = C[alpha * grad U, g_k]; update x_{k+1} = x_k - atan(g_{k+1}) (paper Eq. 12)."""

    def __init__(self, state_dim: int, channels: int = 32, n_layers: int = 3):
        super().__init__()
        layers = [nn.Conv1d(2 * state_dim, channels, 3, padding=1)]
        for _ in range(n_layers - 1):
            layers += [nn.ReLU(), nn.Conv1d(channels, channels, 3, padding=1)]
        layers += [nn.ReLU(), nn.Conv1d(channels, state_dim, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, scaled_grad: torch.Tensor, g_prev: torch.Tensor):
        g = self.net(torch.cat([scaled_grad, g_prev], dim=1))
        return g, torch.atan(g)


class FourDVarNet(nn.Module):
    def __init__(self, state_dim: int = 3, n_iter: int = 10, alpha: float = 1.0, lambda_obs: float = 1.0,
                 lambda_prior: float = 1.0, phi_channels: int = 32, phi_kernel: int = 5, phi_layers: int = 2,
                 two_scale: bool = True, solver_channels: int = 32, solver_layers: int = 3,
                 share_weights: bool = True, init: str = "zeros", loss_type: str = "supervised"):
        super().__init__()
        assert init in ("zeros", "obs") and loss_type in ("supervised", "unsupervised")
        self.state_dim = state_dim
        self.n_iter = n_iter
        self.alpha = alpha
        self.lambda_obs = lambda_obs
        self.lambda_prior = lambda_prior
        self.init = init
        self.loss_type = loss_type
        self.phi = TwoScalePhi(state_dim, phi_channels, phi_kernel, phi_layers, two_scale)
        n_solvers = 1 if share_weights else n_iter
        self.solvers = nn.ModuleList([CNNSolver(state_dim, solver_channels, solver_layers) for _ in range(n_solvers)])

    def cost(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        xc = x.transpose(1, 2)
        prior = ((xc - self.phi(xc)) ** 2).flatten(1).sum(1)
        data = (mask * (x - y) ** 2).flatten(1).sum(1)
        return 0.5 * (self.lambda_obs * data + self.lambda_prior * prior)

    def _prepare(self, batch):
        obs = batch.obs
        mask = (~torch.isnan(obs)).to(obs.dtype)
        return torch.nan_to_num(obs, nan=0.0), mask

    def solve(self, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.zeros_like(y) if self.init == "zeros" else y.clone()
        g = torch.zeros_like(y)
        create_graph = self.training and torch.is_grad_enabled()
        with torch.enable_grad():
            for k in range(self.n_iter):
                if not create_graph:
                    x = x.detach()
                x = x if x.requires_grad else x.requires_grad_(True)
                (grad,) = torch.autograd.grad(self.cost(x, y, mask).sum(), x, create_graph=create_graph)
                solver = self.solvers[k % len(self.solvers)]
                g_new, delta = solver((self.alpha * grad).transpose(1, 2), g.transpose(1, 2))
                g = g_new.transpose(1, 2)
                x = x - delta.transpose(1, 2)
        return x if create_graph else x.detach()

    def forward(self, batch) -> torch.Tensor:
        y, mask = self._prepare(batch)
        return self.solve(y, mask)

    def compute_loss(self, batch) -> torch.Tensor:
        y, mask = self._prepare(batch)
        x_hat = self.solve(y, mask)
        if self.loss_type == "unsupervised":
            return self.cost(x_hat, y, mask).mean()
        return F.mse_loss(x_hat, batch.states)
