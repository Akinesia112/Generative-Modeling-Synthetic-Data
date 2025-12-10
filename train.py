from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.gan import GANGenerator, GANDiscriminator, GANPipeline, GANTrainer
from src.diffusion import DDPMScheduler, DDPMPipeline, Denoiser, DiffusionTrainer
from src.utils import set_random_seed, get_device


SAMPLE_SIZE = 5000


def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--method",
        type=str,
        default="ddpm",
        choices=["ddpm", "gan"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    set_random_seed()
    args = parse_arguments()
    config = OmegaConf.load(Path("configs", f"{args.method}.yaml"))

    target_dist = np.load(Path("data", "checkerboard.npy")).astype(np.float32)
    dataset = TensorDataset(torch.from_numpy(target_dist))
    dataloader = DataLoader(dataset, **config.dataloader)
    device = get_device()

    if args.method == "ddpm":
        #TODO: Prepare the denoiser model, scheduler, pipeline and trainer
        # model = ...
        # scheduler = ... 
        # pipe = ...
        # trainer = ...
        pass
    elif args.method == "gan":
        #TODO: Prepare the GAN generator, discriminator and trainer
        # generator = ...
        # discriminator = ...
        # trainer = ...
        pass
    else:
        raise ValueError(f"Unknown method: {args.method}")

    trainer.fit(dataloader, epochs=config.trainer.epochs, log_every=config.trainer.log_every)
