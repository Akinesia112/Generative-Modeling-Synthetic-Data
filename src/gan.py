import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import trange
import wandb # Added for logging requirements
from src.metric import cal_2_wasserstein_dist, cal_energy_distance
from src.utils import save_scatter_png, make_gif, get_device, set_random_seed, sanitize_float
import matplotlib.pyplot as plt

class GANGenerator(nn.Module):
    def __init__(self, hidden_dim: int = 128, z_dim: int = 2):
        super().__init__()
        #TODO: Implement the generator network
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim), # Added layer
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 2) # Output is 2D point
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class GANDiscriminator(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        #TODO: Implement the generator network
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim), # Added layer
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1) # Output is logit
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GANPipeline:
    def __init__(self, generator: nn.Module, device: str = "cpu"):
        self.generator = generator
        self.device = device

    @torch.no_grad()
    def sample(self, sample_size: int = 5000, z_dim: int = 2) -> torch.Tensor:
        self.generator.eval()
        z = torch.randn(sample_size, z_dim, device=self.device)
        return self.generator(z)

class GANTrainer:
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        lr: float = 1e-4,
        device: str = "cpu",
        z_dim: int = 2
    ):
        self.G = generator.to(device)
        self.D = discriminator.to(device)
        
        lr_g = lr
        lr_d = lr * 2.0

        # GAN betas
        self.opt_G = Adam(self.G.parameters(), lr=lr_g, betas=(0.5, 0.999))
        self.opt_D = Adam(self.D.parameters(), lr=lr_d, betas=(0.5, 0.999))
        
        # label smoothing & n_critic
        self.real_label = 0.9   # label smoothing: real=0.9
        self.fake_label = 0.0
        self.n_critic = 2       # D:G = 2:1

        self.criterion = nn.BCEWithLogitsLoss()
        self.device = device
        self.z_dim = z_dim

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int,
        log_every: int,
        eval_every: int = 100,
        eval_sample_size: int = 1000,
        data_mean=None,
        data_std=None,
        target_np: np.ndarray | None = None,
        results_dir: str = "results/gan_evolution",
        results_dir2: str = "results/gan_training",
        checkpoint_dir="checkpoints_gan",
    ) -> None:
        self.G.train()
        self.D.train()
        
        # Initialize wandb (make sure you have run `wandb login` in terminal)
        # Check if wandb is already initialized to avoid re-init errors
        if wandb.run is None:
            wandb.init(project="ML2025_HW4", name="GAN_Training")
            
        if data_mean is not None and torch.is_tensor(data_mean):
            data_mean = data_mean.detach().cpu().numpy()
        if data_std is not None and torch.is_tensor(data_std):
            data_std = data_std.detach().cpu().numpy()

        frame_paths = []
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(results_dir2, exist_ok=True)
        
        best_ned = -float('inf')
        
        epoch_list = []
        ed_list = []
        wd_list = []
        
        step = 0
        
        for epoch in trange(epochs):
            loss_g_list = []
            loss_d_list = []
            acc_real_list = []
            acc_fake_list = []
            for (real, ) in dataloader:
                #TODO: Implement the training procedure
                real = real.to(self.device)
                batch_size = real.size(0)

                # --- Train Discriminator ---
                for _ in range(self.n_critic):
                    self.opt_D.zero_grad()

                    # real loss (label smoothing)
                    label_real = torch.full((batch_size, 1), self.real_label, device=self.device)
                    pred_real = self.D(real)
                    loss_real = self.criterion(pred_real, label_real)

                    # fake loss
                    z = torch.randn(batch_size, self.z_dim, device=self.device)
                    fake = self.G(z)
                    label_fake = torch.full((batch_size, 1), self.fake_label, device=self.device)
                    pred_fake = self.D(fake.detach())
                    loss_fake = self.criterion(pred_fake, label_fake)

                    loss_D = loss_real + loss_fake
                    loss_D.backward()
                    self.opt_D.step()

                # --- Train Generator ---
                self.opt_G.zero_grad()
                z = torch.randn(batch_size, self.z_dim, device=self.device)
                fake = self.G(z)

                label_real = torch.full((batch_size, 1), self.real_label, device=self.device)
                pred_fake_G = self.D(fake)
                loss_G = self.criterion(pred_fake_G, label_real)

                loss_G.backward()
                self.opt_G.step()
                
                # Metrics (acc_real / acc_fake)
                with torch.no_grad():
                    acc_real = (pred_real.sigmoid() > 0.5).float().mean().item()
                    acc_fake = (pred_fake.sigmoid() < 0.5).float().mean().item()

                loss_g_list.append(loss_G.item())
                loss_d_list.append(loss_D.item())
                acc_real_list.append(acc_real)
                acc_fake_list.append(acc_fake)
                

            if (epoch + 1) % log_every == 0:
                wandb.log({
                    "loss_g": sum(loss_g_list) / len(loss_g_list),
                    "loss_d": sum(loss_d_list) / len(loss_d_list),
                    "acc_real": sum(acc_real_list) / len(acc_real_list),
                    "acc_fake": sum(acc_fake_list) / len(acc_fake_list),
                    "epoch": epoch + 1,
                })
            
            # ---- every 100 epochs: evaluate ED/WD ----
            if (
                target_np is not None
                and data_mean is not None
                and data_std is not None
                and ((epoch + 1) % eval_every == 0)
            ):
                with torch.no_grad():
                    self.G.eval()
                    z = torch.randn(eval_sample_size, self.z_dim, device=self.device)
                    samples_norm = self.G(z).detach().cpu().numpy()
                    self.G.train()

                # denorm back to original scale
                samples = samples_norm * data_std + data_mean

                # to keep WD computationally feasible: subsample target too
                m = min(eval_sample_size, target_np.shape[0])
                idx = np.random.choice(target_np.shape[0], size=m, replace=False)
                target_sub = target_np[idx]

                wd = cal_2_wasserstein_dist(samples[:m], target_sub)
                ed = cal_energy_distance(samples[:m], target_sub)
                ned = -ed

                wandb.log({
                    "energy_distance": float(ed),
                    "negative_energy_distance": float(ned),
                    "wasserstein_distance": float(wd),
                    "epoch": epoch + 1,
                })
                
                # Update lists
                epoch_list.append(epoch + 1)
                ed_list.append(ed)
                wd_list.append(wd)
                
                # Plot curves
                plt.figure()
                plt.plot(epoch_list, ed_list, label="Energy Distance")
                plt.xlabel("Epoch")
                plt.ylabel("ED")
                plt.title("GAN Energy Distance vs Epoch")
                plt.legend()
                plt.savefig(os.path.join(results_dir2, "gan_ed_curve.png"))
                plt.close()

                plt.figure()
                plt.plot(epoch_list, wd_list, label="Wasserstein Distance")
                plt.xlabel("Epoch")
                plt.ylabel("WD")
                plt.title("GAN Wasserstein Distance vs Epoch")
                plt.legend()
                plt.savefig(os.path.join(results_dir2, "gan_wd_curve.png"))
                plt.close()
                
                if ned > best_ned:
                    best_ned = ned
                    os.makedirs(checkpoint_dir, exist_ok=True)
                    torch.save(
                        {"generator": self.G.state_dict(), "discriminator": self.D.state_dict()},
                        Path(checkpoint_dir, f"gan_best.pth")
                    )
                    print(f"New best NED: {best_ned:.4f} at epoch {epoch+1}")
                
                frame_path = os.path.join(results_dir, f"epoch_{epoch+1}.png")
                save_scatter_png(target_sub, samples[:m], frame_path, title=f"GAN Epoch {epoch+1}")
                frame_paths.append(frame_path)
                
            # Save checkpoints
            if (epoch + 1) % 1000 == 0 or (epoch + 1) == epochs:
                os.makedirs(checkpoint_dir, exist_ok=True)
                torch.save(
                    {
                        "generator": self.G.state_dict(),
                        "discriminator": self.D.state_dict(),
                    },
                    Path(checkpoint_dir, f"gan.pth")
                )
                
        # Create GIF of evolution
        print("Creating GIF...")
        make_gif(frame_paths, os.path.join(results_dir, "gan_training.gif"), duration_ms=120)
