import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import trange


class GANGenerator(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        #TODO: Implement the generator network
        # self.net = ...

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class GANDiscriminator(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        #TODO: Implement the generator network
        # self.net = ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GANPipeline:
    def __init__(self, generator: nn.Module, device: str = "cpu"):
        self.generator = generator
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 5000) -> torch.Tensor:
        #TODO: Implement the sampling procedure
        pass


class GANTrainer:
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        lr: float = 1e-4,
        device: str = "cpu",
    ):
        self.G = generator
        self.D = discriminator
        self.opt_G = Adam(self.G.parameters(), lr=lr)
        self.opt_D = Adam(self.D.parameters(), lr=lr)
        self.criterion = nn.BCEWithLogitsLoss()
        self.device = device

    def fit(self, dataloader: DataLoader, epochs: int, log_every: int) -> None:
        self.G.train()
        self.D.train()
        for epoch in trange(epochs):
            for (real, ) in dataloader:
                #TODO: Implement the training procedure
                pass

            os.makedirs("checkpoints", exist_ok=True)
            torch.save(
                {
                    "generator": self.G.state_dict(),
                    "discriminator": self.D.state_dict(),
                },
                Path("checkpoints", "gan.pth")
            )
