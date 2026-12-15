"""
FULL network with the "sigmaref" parametrisation (NNv7).

The core network has two raw outputs z0, z1. They are mapped to
    mu    = 1 + sigma_ref * z0
    sigma = sigma_ref * softplus(z1)          (sigma > 0 by construction)
and the module returns [mu, mu + sigma], i.e. the same interface as the standard FULL network
(ONNX input 'input' [N, n_in], output 'output' [N, 2]), so O2Physics and the QA are unchanged.

To be trained with sigmaref_full_loss (custom_loss_functions.py), which measures the mu and sigma
errors in units of sigma_ref, i.e. directly as nsigma shifts.
"""

import math

import torch
import torch.nn as nn


class SigmaRefFull(nn.Module):

    def __init__(self, core, sigma_ref, gain=math.sqrt(2.)):
        """core: network with 2 raw outputs (e.g. nnconfig.model of the FULL configuration)"""
        super().__init__()
        self.core = core
        self.register_buffer("sigma_ref", torch.tensor(float(sigma_ref)))
        linears = [m for m in self.core.modules() if isinstance(m, nn.Linear)]
        for m in linears:
            nn.init.xavier_normal_(m.weight, gain=gain)
            nn.init.zeros_(m.bias)
        with torch.no_grad():
            linears[-1].bias[1] = math.log(math.e - 1.)   # softplus(bias) = 1: sigma ~ sigma_ref at the start

    def forward(self, x):
        z = self.core(x)
        mu = 1. + self.sigma_ref * z[:, 0:1]
        z1 = z[:, 1:2]
        # softplus written with elementary operations (numerically stable form), as F.softplus is exported
        # as an ONNX function that the dynamo exporter fails to inline
        sigma = self.sigma_ref * (torch.relu(z1) + torch.log(1. + torch.exp(-torch.abs(z1))))
        return torch.cat([mu, mu + sigma], dim=1)
