import os
from argparse import ArgumentParser, Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.diffusion import DDPMScheduler, DDIMScheduler, DDPMPipeline, Denoiser, DDIMPipeline
from src.gan import GANGenerator, GANPipeline
from src.metric import cal_2_wasserstein_dist, cal_energy_distance
from src.utils import set_random_seed, get_device


def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--method",
        type=str,
        default="ddpm",
        choices=["ddpm", "ddim", "gan"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    set_random_seed()
    args = parse_arguments()
    config = OmegaConf.load(Path("configs", f"{args.method}.yaml"))

    target = np.load(Path("data", "checkerboard.npy"))
    target = target.astype(np.float32)
    dataset = TensorDataset(torch.from_numpy(target))
    dataloader = DataLoader(dataset, **config.dataloader)
    device = get_device()

    if args.method in ["ddpm", "ddim"]:
        #TODO: load the trained denoiser model
        # model = ...

        if args.method == "ddpm":
            #TODO: Create the DDPMScheduler and DDPMPipeline
            pass

        elif args.method == "ddim":
            #TODO: Create the DDIMScheduler and DDIMPipeline
            pass

    elif args.method == "gan":
        #TODO: Load the trained GAN generator and create the GANPipeline
        # model = ...
        # pipe = ...
        pass

    else:
        raise ValueError(f"Unknown method: {args.method}")

    samples = pipe.sample(sample_size=5000).cpu().numpy()
    wasserstein_dist = cal_2_wasserstein_dist(samples, target)
    energy_dist = cal_energy_distance(samples, target)
    print(f"2-Wasserstein Distance ({args.method.upper()}): {wasserstein_dist:.4f}")
    print(f"Energy Distance ({args.method.upper()}): {energy_dist:.4f}")


    os.makedirs("results", exist_ok=True)
    np.save(Path("results", f"{args.method}_generated_sample.npy"), samples)

    plt.figure(figsize=(6, 6), dpi=300)
    plt.scatter(target[:, 0], target[:, 1], s=10, alpha=0.75, label="Ground Truth", marker='.', edgecolors='none')
    plt.scatter(samples[:, 0], samples[:, 1], s=10, alpha=0.75, label=args.method.upper(), marker='.', edgecolors='none')
    plt.xlim(-8, 8)
    plt.ylim(-8, 8)
    plt.grid(alpha=0.3)
    plt.legend()    
    plt.savefig(Path("results", f"{args.method}.png"), dpi=300, bbox_inches='tight')
    plt.close()
