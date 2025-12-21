from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from src.gan import GANGenerator, GANDiscriminator, GANPipeline, GANTrainer
from src.diffusion import DDPMScheduler, DDPMPipeline, Denoiser, DiffusionTrainer
from src.utils import set_random_seed, get_device
from src.meanflow import MeanFlowNet, MeanFlowPipeline, MeanFlowConfig, MeanFlowTrainer

SAMPLE_SIZE = 5000


def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--method",
        type=str,
        default="ddpm",
        choices=["ddpm", "ddim", "gan", "meanflow"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    set_random_seed()
    args = parse_arguments()
    config = OmegaConf.load(Path("configs", f"{args.method}.yaml"))

    target_dist = np.load(Path("data", "checkerboard.npy")).astype(np.float32)
    
    # Normalization: (x - mean) / std
    # This is critical for DDPM to work with standard beta schedules
    data_mean = torch.from_numpy(target_dist).mean(dim=0)
    data_std = torch.from_numpy(target_dist).std(dim=0)
    
    # Store normalization stats for potential use, though for this script we just normalize
    norm_target_dist = (torch.from_numpy(target_dist) - data_mean) / data_std
    
    dataset = TensorDataset(norm_target_dist)
    dataloader = DataLoader(dataset, **config.dataloader)
    device = get_device()
    print(f"Running on device: {device}")
    print(f"Data Normalized. Mean: {data_mean}, Std: {data_std}")
    
    def resolve_warmup_steps(config_trainer, dataloader):
        raw = config_trainer.get("warmup_steps", 0)

        # allow "auto"
        if isinstance(raw, str):
            raw = raw.strip().lower()
            if raw == "auto":
                # default: warmup 5 epochs
                warmup_epochs = int(config_trainer.get("warmup_epochs", 5))
                return len(dataloader) * warmup_epochs
            # allow numeric string
            return int(raw)

        # numeric
        if raw is None:
            return 0
        return int(raw)

    if args.method == "ddpm":
        #TODO: Prepare the denoiser model, scheduler, pipeline and trainer
        # read time embedding type
        time_emb_type = config.model.get("time_embedding_type", "sinusoidal")
        
        exp_suffix = f"_{time_emb_type}"
        
        results_dir_evolution = f"results/ddpm{exp_suffix}_evolution"
        results_dir_training = f"results/ddpm{exp_suffix}_training"
        ckpt_dir = f"checkpoints/ddpm{exp_suffix}"
        
        print(f"Experiment Output Directory: {results_dir_evolution}")
        print(f"Checkpoint Directory: {ckpt_dir}")
        
        model = Denoiser(
            hidden_dim=config.model.hidden_dim,
            time_embedding_type=time_emb_type,
            num_timesteps=config.scheduler.num_timesteps
        ).to(device)
        scheduler = DDPMScheduler(
            num_timesteps=config.scheduler.num_timesteps,
            beta_start=config.scheduler.beta_start,
            beta_end=config.scheduler.beta_end,
            device=device,
            schedule=getattr(config.scheduler, "schedule", "linear"),
            cosine_s=getattr(config.scheduler, "cosine_s", 0.008),
        )
        # Create Pipeline (Required by DiffusionTrainer)
        pipe = DDPMPipeline(model, scheduler, device=device)
        
        # Note: Pipeline is not strictly needed for training loop in this structure, 
        # but the scheduler is needed for the forward process.
        trainer = DiffusionTrainer(
            model=model,
            pipe=pipe,
            lr=config.trainer.lr,
            device=device
        )
        
        trainer.fit(
            dataloader,
            epochs=config.trainer.epochs,
            log_every=config.trainer.log_every,
            warmup_steps=resolve_warmup_steps(config.trainer, dataloader),
            eval_every=100,         
            data_mean=data_mean,
            data_std=data_std,
            target_np=target_dist,
            results_dir=results_dir_evolution,
            results_dir2=results_dir_training,
            checkpoint_dir=ckpt_dir
        )
    elif args.method == "gan":
        #TODO: Prepare the GAN generator, discriminator and trainer
        generator = GANGenerator(hidden_dim=config.generator.hidden_dim).to(device)
        discriminator = GANDiscriminator(hidden_dim=config.discriminator.hidden_dim).to(device)
        trainer = GANTrainer(
            generator=generator,
            discriminator=discriminator,
            lr=config.trainer.lr,
            device=device
        )
        trainer.fit(
            dataloader,
            epochs=config.trainer.epochs,
            log_every=config.trainer.log_every,
            eval_every=100,            # 每 100 epochs 算一次 ED/WD
            eval_sample_size=1000,     # 建議 1000，不然 WD 很容易爆算力
            data_mean=data_mean,
            data_std=data_std,
            target_np=target_dist,
            results_dir="results/gan_evolution"
        )
        exit(0)  # GAN training done, exit here
    elif args.method == "meanflow":
        model = MeanFlowNet(hidden_dim=config.model.hidden_dim).to(device)
        pipe = MeanFlowPipeline(model, device=device)

        trainer = MeanFlowTrainer(
            model=model,
            pipe=pipe,
            lr=float(config.trainer.lr),
            p_r_zero=float(config.trainer.get("p_r_zero", 0.25)),
            device=device,
        )

        trainer.fit(
            dataloader,
            epochs=int(config.trainer.epochs),
            log_every=int(config.trainer.log_every),
            run_name="MeanFlow_Training",
            warmup_steps=config.trainer.get("warmup_steps", "auto"),
            warmup_epochs=int(config.trainer.get("warmup_epochs", 20)),
            schedule=str(config.trainer.get("schedule", "cosine")),
            eval_every=int(config.trainer.get("eval_every", 50)), 
            sample_size=int(config.trainer.get("sample_size", 5000)),
            data_mean=data_mean,
            data_std=data_std,
            target_np=target_dist, 
            results_dir="results/meanflow_evolution"
        )
        
    else:
        raise ValueError(f"Unknown method: {args.method}")
    
