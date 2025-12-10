import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm, trange


class DDPMScheduler:
    def __init__(
        self,
        num_timesteps: int,
        beta_start: float,
        beta_end: float,
        device: str = "cuda",
    ):
        self.T = num_timesteps
        self.device = device

        # TODO: Precompute alphas and alpha_bars
        # self.betas = ...
        # self.alphas = ...
        # self.alpha_bars = ...

    def forward(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        #TODO: Implement the forward diffusion process
        pass

    def reverse(self, sample: torch.Tensor, t: int, eps: torch.Tensor) -> torch.Tensor:
        #TODO: Implement the reverse diffusion process
        pass


class DDIMScheduler(DDPMScheduler):
    def __init__(
        self,
        *args,
        eta: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.eta = eta

    def reverse(
        self,
        sample: torch.Tensor,
        t: int,
        t_prev: int,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        #TODO: Implement the reverse diffusion process for DDIM
        pass


class DDPMPipeline:
    def __init__(
        self,
        model: nn.Module,
        scheduler: DDPMScheduler,
        device: str = "cuda",
    ):
        self.model = model
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 1) -> torch.Tensor:
        #TODO: Implement the sampling process for DDPM
        pass


class DDIMPipeline:
    def __init__(self, model: nn.Module, scheduler: DDIMScheduler, num_inference_step: int = 50, device="cuda"):
        self.model = model
        self.scheduler = scheduler
        self.num_inference_step = num_inference_step
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 1) -> torch.Tensor:
        #TODO: Implement the sampling process for DDIM
        pass


class Denoiser(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        #TODO: Implement a simple network as the denoiser model
        # self.layers = ...

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat([x, t.unsqueeze(1)], dim=1))


class DiffusionTrainer:
    def __init__(
        self,
        model: nn.Module,
        pipe: DDPMPipeline,
        lr: float = 1e-3,
        device: str = "cuda",
    ):
        self.model = model
        self.pipe = pipe
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.device = device

    def fit(self, dataloader: DataLoader, epochs: int = 5000, log_every: int = 100):
        self.model.train()
        for epoch in trange(epochs):
            for x0, in dataloader:
                #TODO: Implement the training loop for the diffusion model
                pass

        os.makedirs("checkpoints", exist_ok=True)
        torch.save(self.model.state_dict(), Path("checkpoints", "diffusion.pth"))
