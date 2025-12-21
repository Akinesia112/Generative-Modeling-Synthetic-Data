import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm, trange
import wandb
import math
from torch.optim.lr_scheduler import LambdaLR
from src.metric import cal_2_wasserstein_dist, cal_energy_distance
from src.utils import save_scatter_png, make_gif, get_device, set_random_seed, sanitize_float

class DDPMScheduler:
    def __init__(
        self,
        num_timesteps: int,
        beta_start: float,
        beta_end: float,
        device: str = "cuda",
        schedule: str = "linear",   
        cosine_s: float = 0.008,
    ):
        self.T = num_timesteps
        self.device = device

        # TODO: Precompute alphas and alpha_bars
        if schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)

        elif schedule == "cosine":
            # Cosine alpha_bar schedule -> betas
            # alpha_bar(t) = cos^2( (t/T + s)/(1+s) * pi/2 )
            steps = torch.arange(num_timesteps + 1, device=device, dtype=torch.float32)
            t = steps / num_timesteps
            alphas_bar = torch.cos(((t + cosine_s) / (1 + cosine_s)) * math.pi / 2) ** 2
            alphas_bar = alphas_bar / alphas_bar[0]  # normalize so alpha_bar(0)=1

            betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
            self.betas = torch.clamp(betas, min=1e-8, max=0.999)

        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def forward(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        #TODO: Implement the forward diffusion process
        # x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
        # alpha_bar_t = self.alpha_bars[t].view(-1, 1)
        # Correct handling for broadcasting across Batch, Channel, H, W
        batch_size = x0.shape[0]
        alpha_bar_t = self.alpha_bars[t].view(batch_size, -1) 
        
        # While x0 is usually (B, C, H, W), alpha is (B, 1). 
        # We need (B, 1, 1, 1) to multiply correctly.
        while alpha_bar_t.dim() < x0.dim():
            alpha_bar_t = alpha_bar_t.unsqueeze(-1)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * noise

    def reverse(self, sample: torch.Tensor, t: int, eps: torch.Tensor) -> torch.Tensor:
        #TODO: Implement the reverse diffusion process
        alpha_t = self.alphas[t]
        beta_t = self.betas[t]
        alpha_bar_t = self.alpha_bars[t]

        mu = (sample - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * eps) / torch.sqrt(alpha_t)

        if t == 0:
            return mu

        alpha_bar_prev = self.alpha_bars[t - 1]
        sigma2 = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        sigma_t = torch.sqrt(torch.clamp(sigma2, min=1e-20))

        noise = torch.randn_like(sample)
        return mu + sigma_t * noise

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
        alpha_bar_t = self.alpha_bars[t]
        pred_x0 = (sample - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)

        if t_prev < 0:
            return pred_x0  # If t_prev is -1, return predicted x0 directly

        alpha_bar_prev = self.alpha_bars[t_prev]
        frac = alpha_bar_t / alpha_bar_prev

        sigma_t = self.eta * torch.sqrt(
            torch.clamp((1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - frac), min=0.0)
        )

        dir_xt = torch.sqrt(torch.clamp(1 - alpha_bar_prev - sigma_t**2, min=0.0)) * eps
        noise = torch.randn_like(sample) if self.eta > 0 else torch.zeros_like(sample)

        return torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma_t * noise


class DDPMPipeline:
    def __init__(
        self,
        model: nn.Module,
        scheduler: DDPMScheduler,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.scheduler = scheduler
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 1) -> torch.Tensor:
        #TODO: Implement the sampling process for DDPM
        self.model.eval()
        # Start from pure noise
        x = torch.randn(sample_size, 2, device=self.device)
        
        for t in reversed(range(self.scheduler.T)):
            # Create batch of time steps
            t_tensor = torch.full((sample_size,), t, device=self.device, dtype=torch.long)
            
            # Predict noise
            eps = self.model(x, t_tensor)
            
            # Step backwards
            x = self.scheduler.reverse(x, t, eps)
                        
        return x


class DDIMPipeline:
    def __init__(self, model: nn.Module, scheduler: DDIMScheduler, num_inference_step: int = 50, device="cuda"):
        self.model = model.to(device)
        self.scheduler = scheduler
        self.num_inference_steps = int(num_inference_step) 
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 1) -> torch.Tensor:
        #TODO: Implement the sampling process for DDIM
        self.model.eval()
        x = torch.randn(sample_size, 2, device=self.device)
        
        # Generate time steps sequence for DDIM (e.g., linspace)
        # Note: 0 is the last step in reverse process (t=1 in paper notation usually maps to index 0)
        # We want to go from T-1 down to 0
        if self.num_inference_steps <= 1:
            timesteps = np.array([self.scheduler.T - 1], dtype=int)
        else:
            # Generate num_inference_steps timesteps linearly spaced between 0 and T-1
            timesteps = np.linspace(0, self.scheduler.T - 1, self.num_inference_steps)
            timesteps = np.round(timesteps).astype(int)[::-1]
            _, idx = np.unique(timesteps, return_index=True)
            timesteps = timesteps[np.sort(idx)]
            
        for i, t in enumerate(timesteps):
            t_prev = timesteps[i+1] if i < len(timesteps) - 1 else -1
            
            t_tensor = torch.full((sample_size,), t, device=self.device, dtype=torch.long)
            eps = self.model(x, t_tensor)
            x = self.scheduler.reverse(x, t, t_prev, eps)
            
        return x

class GaussianFourierProjection(nn.Module):
    def __init__(self, embed_dim: int, scale: float = 30.0):
        super().__init__()
        # W is a fixed random frequency matrix, no gradient needed
        # Larger scale captures higher frequencies
        self.W = nn.Parameter(torch.randn(embed_dim // 2, 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x @ self.W.T * (2 * np.pi)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        # GroupNorm + SiLU + Linear layers
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.act1 = nn.SiLU()
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        
        self.norm2 = nn.GroupNorm(8, hidden_dim)
        self.act2 = nn.SiLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # time embedding projection
        self.time_emb_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, t_emb):
        # 1. Time Injection
        # Projeced time embedding
        t_proj = self.act1(self.time_emb_proj(t_emb))
        
        h = x + t_proj # Add time embedding to input
        
        # 2. Standard Residual Block Logic
        h = self.norm1(h)
        h = self.act1(h)
        h = self.linear1(h)
        
        h = self.norm2(h)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.linear2(h)
        
        return x + h

class Denoiser(nn.Module):
    def __init__(
        self, hidden_dim: int = 128, time_embedding_type: str = "sinusoidal", num_timesteps: int = 1000):
        super().__init__()
        #TODO: Implement a simple network as the denoiser model
        self.hidden_dim = hidden_dim
        self.time_embedding_type = time_embedding_type
        
        if self.time_embedding_type == "learned":
            # [T, hidden_dim] 
            self.time_embedding = nn.Embedding(num_timesteps, hidden_dim)
        else:
            # Sinusoidal embeddings
            self.time_embedding = None
        
        self.coord_embed = GaussianFourierProjection(hidden_dim, scale=1.5)
        self.input_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Stacked Residual Blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout=0.1) for _ in range(6)
        ])
        
        self.final_act = nn.SiLU()
        self.final_layer = nn.Linear(hidden_dim, 2)

    def get_sinusoidal_embeddings(self, t, dim):
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        if dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # 1. Coordinate Embedding (Fourier)
        x_emb = self.coord_embed(x)
        x_emb = self.input_proj(x_emb) # [B, Hidden]
        
        # 2. Embed Time
        if self.time_embedding_type == "learned":
            # t 必須是 long tensor [B]
            t_emb = self.time_embedding(t)
        else:
            # Sinusoidal
            t_emb = self.get_sinusoidal_embeddings(t, self.hidden_dim)
            
        t_emb = self.time_mlp(t_emb)
        
        # 3. Backbone
        h = x_emb
        for block in self.blocks:
            h = block(h, t_emb)
            
        h = self.final_act(h)
        return self.final_layer(h)

class DiffusionTrainer:
    def __init__(
        self,
        model: nn.Module,
        pipe: DDPMPipeline,
        lr: float = 1e-4,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.pipe = pipe
        self.scheduler = pipe.scheduler
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.device = device

    def fit(
        self, 
        dataloader: DataLoader, 
        epochs: int = 10000, 
        log_every: int = 100, 
        warmup_steps: int = 0,
        eval_every: int = 100,  
        data_mean = None, 
        data_std = None,
        target_np = None,
        # ddpm_$sinusoidal$_evolution
        results_dir: str = "results/ddpm_{}_evolution", 
        results_dir2: str = "results/ddpm_{}_training", 
        checkpoint_dir: str = "checkpoints",
    ):
        self.model.train()
        if wandb.run is None:
            wandb.init(project="ML2025_HW4", name="DDPM_Training")
            
        emb_type = getattr(self.model, 'time_embedding_type', 'sinusoidal')
        
        if "{}" in results_dir:
            results_dir = results_dir.format(emb_type)
        if "{}" in results_dir2:
            results_dir2 = results_dir2.format(emb_type)
        if "{}" in checkpoint_dir:
            checkpoint_dir = checkpoint_dir.format(emb_type)
            
        print(f"Results Dir: {results_dir}")
        print(f"Checkpoints Dir: {checkpoint_dir}")
            
        global_step = 0
        frame_paths = []
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(results_dir2, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_ned = -float('inf')
        
        if data_mean is not None and torch.is_tensor(data_mean):
            data_mean = data_mean.detach().cpu().numpy()
        if data_std is not None and torch.is_tensor(data_std):
            data_std = data_std.detach().cpu().numpy()
            
        # Lists for plotting
        epoch_list = []
        ed_list = []
        wd_list = []
        
        def lr_lambda(step: int):
            if warmup_steps <= 0:
                return 1.0
            return min((step + 1) / warmup_steps, 1.0)
        
        lr_sched = LambdaLR(self.optimizer, lr_lambda=lr_lambda)
           
        for epoch in trange(epochs):
            losses = []
            for x0, in dataloader:
                #TODO: Implement the training loop for the diffusion model

                x0 = x0.to(self.device)
                batch_size = x0.size(0)
                
                # 1. Sample random timesteps
                t = torch.randint(0, self.scheduler.T, (batch_size,), device=self.device).long()
                
                # 2. Sample noise
                noise = torch.randn_like(x0)
                
                # 3. Add noise (Forward diffusion)
                x_t = self.scheduler.forward(x0, t, noise)
                
                # 4. Predict noise
                noise_pred = self.model(x_t, t)
                
                # 5. Compute Loss
                loss = self.criterion(noise_pred, noise)
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                lr_sched.step()
                global_step += 1
                losses.append(loss.item())
                
            
            if epoch == 0:
                print("len(dataloader)=", len(dataloader), "warmup_steps=", warmup_steps)

            if (epoch + 1) % log_every == 0:
                avg_loss = sum(losses) / len(losses)
                current_lr = self.optimizer.param_groups[0]["lr"]
                wandb.log({"loss": avg_loss, "lr": current_lr, "epoch": epoch + 1}, step=global_step,)
                
                with torch.no_grad():
                    
                    t_test = torch.full((x0.size(0),), self.scheduler.T // 2, device=self.device, dtype=torch.long)
                    noise = torch.randn_like(x0)
                    x_t = self.scheduler.forward(x0, t_test, noise)
                    noise_pred = self.model(x_t, t_test)
                    
                    wandb.log({
                        "noise_pred_mean": noise_pred.mean().item(),
                        "noise_pred_std": noise_pred.std().item(),
                    })
                    
            if (epoch + 1) % eval_every == 0:
                self.model.eval()
                # Sample
                eval_sample_size = 5000 
                samples_norm_t = self.pipe.sample(sample_size=eval_sample_size)
                samples_norm = samples_norm_t.detach().cpu().numpy()
                self.model.train()
                
                # Denormalize
                if data_mean is not None and data_std is not None:
                    samples = samples_norm * data_std + data_mean
                else:
                    samples = samples_norm # Fallback
                    
                print(f"[Epoch {epoch+1} Sample Stats] Min: {samples.min()}, Max: {samples.max()}, NaN count: {np.isnan(samples).sum()}")
                
                # Metrics
                if target_np is not None:
                    # Subsample target
                    m = min(eval_sample_size, target_np.shape[0])
                    idx = np.random.choice(target_np.shape[0], size=m, replace=False)
                    target_sub = target_np[idx]
                    
                    wd = cal_2_wasserstein_dist(samples[:m], target_sub)
                    ed = cal_energy_distance(samples[:m], target_sub)
                    ned = -ed
                    wandb.log({
                        "wd": wd, 
                        "ed": ed, 
                        "negative_energy_distance": ned, 
                        "epoch": epoch + 1
                    }, step=global_step)
                    
                    # Update lists
                    epoch_list.append(epoch + 1)
                    ed_list.append(ed)
                    wd_list.append(wd)
                    
                    # Plot curves
                    plt.figure()
                    plt.plot(epoch_list, ed_list, label="Energy Distance")
                    plt.xlabel("Epoch")
                    plt.ylabel("ED")
                    plt.title("DDPM Energy Distance vs Epoch")
                    plt.legend()
                    plt.savefig(os.path.join(results_dir2, "ddpm_ed_curve.png"))
                    plt.close()

                    plt.figure()
                    plt.plot(epoch_list, wd_list, label="Wasserstein Distance")
                    plt.xlabel("Epoch")
                    plt.ylabel("WD")
                    plt.title("DDPM Wasserstein Distance vs Epoch")
                    plt.legend()
                    plt.savefig(os.path.join(results_dir2, "ddpm_wd_curve.png"))
                    plt.close()
                    
                    if ned > best_ned:
                        best_ned = ned
                        torch.save(self.model.state_dict(), Path(checkpoint_dir, "diffusion_best_{}.pth".format("learned" if getattr(self.model, 'time_embedding_type', 'sinusoidal') == 'learned' else "sinusoidal")))
                    
                    # Save scatter plot
                    frame_path = os.path.join(results_dir, f"epoch_{epoch+1}.png")
                    save_scatter_png(target_sub, samples[:m], frame_path, title=f"DDPM Epoch {epoch+1}")
                    frame_paths.append(frame_path)
        
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(self.model.state_dict(), Path(checkpoint_dir, "diffusion.pth"))
        
        # GIF
        print("Creating DDPM GIF...")
        # gif name by eta and steps
        
        print(f"Creating DDPM GIF... (Total frames: {len(frame_paths)})")
        
        if len(frame_paths) > 0:
            # Get embedding type
            emb_type = getattr(self.model, 'time_embedding_type', 'sinusoidal')
            
            # 1. Save common GIF
            gif_path_common = os.path.join(results_dir, "ddpm_training.gif")
            make_gif(frame_paths, gif_path_common)
            
            # 2. Save specific GIF with embedding type
            gif_path_specific = os.path.join(results_dir, "ddpm_training_{}.gif".format(emb_type))
            make_gif(frame_paths, gif_path_specific)
            
            # Check if GIF saved successfully
            if os.path.exists(gif_path_specific):
                print(f"DDPM GIF saved successfully at: {gif_path_specific}")
            else:
                print(f"Failed to save DDPM GIF at: {gif_path_specific}")
        else:
            print("Warning: No frames were captured during training. GIF cannot be created.")
            print(f"Check if epochs ({epochs}) >= eval_every ({eval_every}).")