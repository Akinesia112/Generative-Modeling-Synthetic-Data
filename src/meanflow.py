# src/meanflow.py
import os
from pathlib import Path
from typing import Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import trange
import wandb
import math
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
from src.metric import cal_energy_distance, cal_2_wasserstein_dist
from src.utils import save_scatter_png, make_gif


def sinusoidal_embedding(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    x: [B, 1] float in [0, 1]
    return: [B, dim]
    """
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / max(half - 1, 1))
    )
    args = x * freqs[None, :]  # [B, half]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 2*half]
    if dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb


class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim: int, scale: float = 30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2, 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x @ self.W.T * (2 * np.pi)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class ResidualBlock(nn.Module):
    """
    MLP Residual Block
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        h = self.linear1(h)
        h = self.act(h)
        h = self.dropout(h)
        h = self.norm2(h)
        h = self.linear2(h)
        return x + h  # Residual Connection

class MeanFlowNet(nn.Module):
    """
    1. Input: Concat(z, r_emb, t_emb) 
    2. Backbone: Residual Blocks 
    """
    def __init__(self, hidden_dim: int = 256, time_emb_dim: int = 64):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.coord_embed = GaussianFourierProjection(hidden_dim, scale=16.0)
        
        # Input Projection: Fourier(z) + r_emb + t_emb
        input_dim = hidden_dim + time_emb_dim * 2
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # 3 layers ResBlock
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(6)
        ])
        
        self.final_act = nn.SiLU()
        self.out = nn.Linear(hidden_dim, 2)

    def _sin_emb(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        # x: [B, 1]
        half = dim // 2
        freqs = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000.0) / (half - 1)))
        args = x * freqs[None, :] * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb

    def forward(self, z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # 1. Embed Coordinates
        z_emb = self.coord_embed(z) # [B, Hidden]
        
        # 2. Embed Time
        r_emb = self._sin_emb(r, self.time_emb_dim)
        t_emb = self._sin_emb(t, self.time_emb_dim)
        
        # 3. Concat
        x = torch.cat([z_emb, r_emb, t_emb], dim=-1)
        
        # 4. Backbone
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
            
        h = self.final_act(h)
        return self.out(h)

@dataclass
class MeanFlowConfig:
    lr: float = 1e-4
    p_r_zero: float = 0.25  # “a certain portion” set r=0
    epochs: int = 2000
    log_every: int = 50


class MeanFlowPipeline:
    """
    1-step sampling (Algorithm 2):
      e ~ N(0, I)
      x = e - fn(e, r=0, t=1)
    """
    def __init__(self, model: nn.Module, device: str = "cuda"):
        self.model = model.to(device)
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 5000) -> torch.Tensor:
        self.model.eval()
        e = torch.randn(sample_size, 2, device=self.device)
        r = torch.zeros(sample_size, 1, device=self.device)
        t = torch.ones(sample_size, 1, device=self.device)
        u = self.model(e, r, t)
        x = e - u
        return x

class MeanFlowTrainer:
    """
    Algorithm 1 (MeanFlow training), using torch.autograd.functional.jvp.

    Steps:
      sample (t, r)
      e ~ N(0,I)
      z = (1-t) * x + t * e
      v = e - x
      u, dudt = jvp(fn, (z, r, t), (v, 0, 1))
      u_tgt = v - (t-r) * dudt
      loss = mse(u - stopgrad(u_tgt))
    """
    def __init__(self, model, pipe, lr=1e-4, p_r_zero=0.25, device="cuda"):
        self.model = model.to(device)
        self.pipe = pipe
        self.opt = Adam(self.model.parameters(), lr=lr)
        self.device = device
        self.p_r_zero = float(p_r_zero)

    @staticmethod
    def _sample_t_r(batch: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.rand(batch, 1, device=device)
        r = torch.rand(batch, 1, device=device) * t
        return t, r

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int = 3000,
        log_every: int = 50,
        run_name: str = "MeanFlow_Training",
        warmup_steps: int | str = 200, 
        warmup_epochs: int = 20, 
        eval_every: int = 0,
        sample_size: int = 5000, 
        schedule: str = "cosine",
        data_mean: torch.Tensor | None = None,
        data_std: torch.Tensor | None = None,
        target_np: np.ndarray | None = None,
        c_stabilizer: float = 1e-2,
        results_dir: str = "results/meanflow_evolution",
    ):
        self.model.train()
        if wandb.run is None:
            wandb.init(project="ML2025_HW4", name=run_name)
        total_steps = int(epochs * len(dataloader))
        
        frame_paths = [] 
        os.makedirs(results_dir, exist_ok=True)
        
        best_ned = -float('inf')
        
        # -------- resolve warmup_steps --------
        if isinstance(warmup_steps, str):
            if warmup_steps.strip().lower() == "auto":
                warmup_steps = int(warmup_epochs) * len(dataloader)
            else:
                warmup_steps = int(warmup_steps)
        else:
            warmup_steps = int(warmup_steps)

        # allow "only warmup_epochs" usage
        if warmup_steps <= 0 and warmup_epochs > 0:
            warmup_steps = int(warmup_epochs) * len(dataloader)

        # -------- LR schedule (warmup + cosine) --------
        def lr_lambda(step: int) -> float:
            if total_steps <= 0:
                return 1.0
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            if schedule == "none":
                return 1.0
            if warmup_steps >= total_steps:
                return 1.0
            progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        lr_sched = LambdaLR(self.opt, lr_lambda=lr_lambda)


        global_step = 0

        for epoch in trange(epochs):
            epoch_losses = []

            for (x,) in dataloader:
                x = x.to(self.device)
                b = x.shape[0]

                t, r = self._sample_t_r(b, self.device)

                if self.p_r_zero > 0:
                    m = (torch.rand(b, 1, device=self.device) < self.p_r_zero)
                    r = torch.where(m, torch.zeros_like(r), r)

                e = torch.randn_like(x)
                z = (1.0 - t) * x + t * e
                v = e - x

                # keep graph for jvp
                z = z.requires_grad_(True)
                r = r.requires_grad_(True)
                t = t.requires_grad_(True)

                def fn(z_in, r_in, t_in):
                    return self.model(z_in, r_in, t_in)

                u, dudt = torch.autograd.functional.jvp(
                    fn,
                    (z, r, t),
                    (v, torch.zeros_like(r), torch.ones_like(t)),
                    create_graph=True,
                    strict=False,
                )

                u_tgt = (v - (t - r) * dudt).detach()
                
                # MSE: 
                # loss = torch.mean((u - u_tgt) ** 2)
                
                
                # Adaptive MSE Loss:
                # 1. Compute squared error (keep dimensions [B, 2] or [B])
                error_sq = (u - u_tgt) ** 2  
                
                # 2. Compute weights Weight = 1 / (||u_tgt||^2 + c)
                # Here we compute the L2 norm squared of u_tgt
                tgt_norm_sq = torch.sum(u_tgt ** 2, dim=-1, keepdim=True)
                weight = 1.0 / (tgt_norm_sq + c_stabilizer)
                
                # 3. Weighted Loss (Note: weight also doesn't require gradients, it's computed from u_tgt)
                # We only want to optimize u to approach u_tgt, not change u_tgt to reduce loss
                loss = torch.mean(weight * error_sq)
                
            
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.opt.step()
                lr_sched.step()  
                
                epoch_losses.append(loss.item())
                global_step += 1
                
            avg_loss = float(sum(epoch_losses) / max(1, len(epoch_losses)))
            if (epoch + 1) % log_every == 0:
                wandb.log(
                    {"loss": avg_loss, "lr": self.opt.param_groups[0]["lr"], "epoch": epoch + 1},
                    step=global_step,
                )

            if eval_every > 0 and (epoch + 1) % eval_every == 0:
                if (data_mean is not None) and (data_std is not None) and (target_np is not None):
                    with torch.no_grad():
                        x_norm = self.pipe.sample(sample_size=sample_size)  # [N,2] normalized
                        x_denorm = x_norm * data_std.to(self.device) + data_mean.to(self.device)
                        x_np = x_denorm.detach().cpu().numpy()

                    wd = cal_2_wasserstein_dist(x_np, target_np)
                    ed = cal_energy_distance(x_np, target_np)
                    ned = -ed
                    wandb.log({
                        "wd": wd, 
                        "ed": ed, 
                        "negative_energy_distance": ned, 
                        "epoch": epoch + 1
                    }, step=global_step)
                    
                    if ned > best_ned:
                        best_ned = ned
                        os.makedirs("checkpoints", exist_ok=True)
                        torch.save(self.model.state_dict(), Path("checkpoints", "meanflow_best.pth"))
                    
                    frame_path = os.path.join(results_dir, f"epoch_{epoch+1}.png")
                    save_scatter_png(target_np, x_np, frame_path, title=f"MeanFlow Epoch {epoch+1}")
                    frame_paths.append(frame_path)

        os.makedirs("checkpoints", exist_ok=True)
        torch.save(self.model.state_dict(), Path("checkpoints", "meanflow.pth"))
        
        print("Creating MeanFlow GIF...")
        make_gif(frame_paths, os.path.join("results", "meanflow_training.gif"))
        make_gif(frame_paths, os.path.join("results", "meanflow_training_{}steps.gif".format(total_steps)))