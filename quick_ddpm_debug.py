import torch
from omegaconf import OmegaConf
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from src.diffusion import Denoiser, DDPMScheduler, DDPMPipeline, DiffusionTrainer
from src.utils import set_random_seed, get_device

set_random_seed()
config = OmegaConf.load(Path("configs/ddpm.yaml"))
device = get_device()
print('device', device)

# load small dataset
target = np.load(Path('data/checkerboard.npy')).astype(np.float32)
# normalize
data_mean = torch.from_numpy(target).mean(dim=0)
data_std = torch.from_numpy(target).std(dim=0)
norm_target = (torch.from_numpy(target) - data_mean) / data_std
# use tiny subset to speed up
subset = norm_target[:1024]
dataset = TensorDataset(subset)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

model = Denoiser(hidden_dim=config.model.hidden_dim).to(device)
scheduler = DDPMScheduler(num_timesteps=100000, beta_start=1e-4, beta_end=0.02, device=device)
pipe = DDPMPipeline(model, scheduler, device=device)
trainer = DiffusionTrainer(model, pipe, lr=1e-4, device=device)

# run a few epochs
trainer.fit(dataloader, epochs=20, log_every=1)
print('Done')
