import os
import csv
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
from src.utils import set_random_seed, get_device, sanitize_float, save_scatter_png
from src.meanflow import MeanFlowNet, MeanFlowPipeline, MeanFlowConfig, MeanFlowTrainer


def denorm_torch(x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    # x_norm: [N,2], mean/std: [2]
    return x_norm * std + mean

def parse_arguments() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--method",
        type=str,
        default="ddpm",
        choices=["ddpm","ddim","gan","meanflow"],
    )
    parser.add_argument("--num_inference_steps", type=int, default=1000)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--sample_size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=str, default="results")
    parser.add_argument("--sweep_steps", type=str, default=None)  # e.g. "1000,500,10,1"
    parser.add_argument("--sweep_eta", type=str, default=None)    # e.g. "0,0.25,0.5,0.75,1"
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    set_random_seed(args.seed)
    config = OmegaConf.load(Path("configs", f"{args.method}.yaml"))
    device = get_device()

    target = np.load(Path("data", "checkerboard.npy"))
    target = target.astype(np.float32)
    
    gt = target

    # mean/std computed from original target (must match your train.py normalization)
    target_t = torch.from_numpy(target)  # cpu tensor
    data_mean_t = target_t.mean(dim=0).to(device)  # [2]
    data_std_t = target_t.std(dim=0).to(device)    # [2]
    
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    
    def eval_and_save(tag, samples_np):
        wd = cal_2_wasserstein_dist(gt, samples_np)
        ed = cal_energy_distance(gt, samples_np)
        png_path = outdir / f"{tag}.png"
        npy_path = outdir / f"{tag}_generated_sample.npy"
        save_scatter_png(gt, samples_np, png_path, title=tag, lim=8.0)
        np.save(npy_path, samples_np) 
        print(f"2-Wasserstein Distance ({tag}): {wd:.4f}")
        print(f"Energy Distance ({tag}): {ed:.4f}")
        print(f"Saved: {png_path} and {npy_path}")
        return wd, ed
    
    def load_ddpm_style_model(config, device):
        # 1. read time embedding type
        time_emb_type = config.model.get("time_embedding_type", "sinusoidal")
        
        # 2. build model
        model = Denoiser(
            hidden_dim=config.model.hidden_dim, 
            time_embedding_type=time_emb_type
        ).to(device)
        
        # 3. load checkpoint
        # checkpoint_dir based on time_embedding_type
        ckpt_folder_name = f"checkpoints/ddpm_{time_emb_type}"

        checkpoint_path = Path(ckpt_folder_name, "diffusion_best_{time_emb_type}.pth".format(time_emb_type=time_emb_type))
        if not checkpoint_path.exists():
            print(f"Warning: Checkpoint not found at {checkpoint_path}. Trying fallback.")
            checkpoint_path = Path("checkpoints", "diffusion.pth")

        print(f"Loading model from: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        return model
    
    # ---------- DDIM sweeps ----------
    if args.method == "ddim" and (args.sweep_steps is not None or args.sweep_eta is not None):
        # load DDPM-trained denoiser
        model = load_ddpm_style_model(config, device)

        T = config.scheduler.num_timesteps
        scheduler = DDIMScheduler(num_timesteps=T, beta_start=config.scheduler.beta_start, beta_end=config.scheduler.beta_end, device=device, eta=args.eta)

        # steps sweep (fixed eta)
        if args.sweep_steps is not None:
            steps_list = [int(x.strip()) for x in args.sweep_steps.split(",")]
            wd_list, ed_list = [], []
            for steps in steps_list:
                pipe = DDIMPipeline(model, scheduler, num_inference_step=steps, device=device)
                samples = pipe.sample(args.sample_size).detach()
                samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
                tag = f"ddim_steps{steps}_eta{sanitize_float(args.eta)}"
                wd, ed = eval_and_save(tag, samples_np)
                wd_list.append(wd); ed_list.append(ed)

            # local line charts
            import matplotlib.pyplot as plt
            plt.figure(); plt.plot(steps_list, wd_list, marker="o"); plt.xlabel("DDIM steps"); plt.ylabel("W2"); plt.title(f"DDIM W2 vs steps (eta={args.eta})")
            plt.tight_layout(); plt.savefig(outdir / f"ddim_w2_vs_steps_eta{sanitize_float(args.eta)}.png", dpi=200); plt.close()
            plt.figure(); plt.plot(steps_list, ed_list, marker="o"); plt.xlabel("DDIM steps"); plt.ylabel("ED"); plt.title(f"DDIM ED vs steps (eta={args.eta})")
            plt.tight_layout(); plt.savefig(outdir / f"ddim_ed_vs_steps_eta{sanitize_float(args.eta)}.png", dpi=200); plt.close()

        # eta sweep (fixed steps)
        if args.sweep_eta is not None:
            eta_list = [float(x.strip()) for x in args.sweep_eta.split(",")]
            wd_list, ed_list = [], []
            for eta in eta_list:
                scheduler.eta = eta
                pipe = DDIMPipeline(model, scheduler, num_inference_step=args.num_inference_steps, device=device)
                samples = pipe.sample(args.sample_size).detach()
                samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
                tag = f"ddim_steps{args.num_inference_steps}_eta{sanitize_float(eta)}"
                wd, ed = eval_and_save(tag, samples_np)
                wd_list.append(wd); ed_list.append(ed)

            import matplotlib.pyplot as plt
            plt.figure(); plt.plot(eta_list, wd_list, marker="o"); plt.xlabel("eta"); plt.ylabel("W2"); plt.title(f"DDIM W2 vs eta (steps={args.num_inference_steps})")
            plt.tight_layout(); plt.savefig(outdir / f"ddim_w2_vs_eta_steps{args.num_inference_steps}.png", dpi=200); plt.close()
            plt.figure(); plt.plot(eta_list, ed_list, marker="o"); plt.xlabel("eta"); plt.ylabel("ED"); plt.title(f"DDIM ED vs eta (steps={args.num_inference_steps})")
            plt.tight_layout(); plt.savefig(outdir / f"ddim_ed_vs_eta_steps{args.num_inference_steps}.png", dpi=200); plt.close()
            
    # ---------- DDPM sweeps ----------
    if args.method == "ddpm" and args.sweep_steps is not None:
        model = load_ddpm_style_model(config, device)
        
        scheduler = DDPMScheduler(
            num_timesteps=config.scheduler.num_timesteps,
            beta_start=config.scheduler.beta_start,
            beta_end=config.scheduler.beta_end,
            device=device
        )

        steps_list = [int(x.strip()) for x in args.sweep_steps.split(",")]
        wd_list, ed_list = [], []
        
        for steps in steps_list:
            # DDPM Pipeline in this codebase uses fixed T steps defined in config/scheduler
            # We run it as is for the sweep to generate the data point
            pipe = DDPMPipeline(model, scheduler, device=device)
            samples = pipe.sample(args.sample_size).detach()
            samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
            
            tag = f"ddpm_steps{scheduler.T}_etaNA_sweep{steps}"
            wd, ed = eval_and_save(tag, samples_np)
            wd_list.append(wd); ed_list.append(ed)

        import matplotlib.pyplot as plt
        plt.figure(); plt.plot(steps_list, wd_list, marker="o"); plt.xlabel("Steps (Target)"); plt.ylabel("W2"); plt.title(f"DDPM W2 vs Steps")
        plt.tight_layout(); plt.savefig(outdir / f"ddpm_w2_vs_steps.png", dpi=200); plt.close()
        plt.figure(); plt.plot(steps_list, ed_list, marker="o"); plt.xlabel("Steps (Target)"); plt.ylabel("ED"); plt.title(f"DDPM ED vs Steps")
        plt.tight_layout(); plt.savefig(outdir / f"ddpm_ed_vs_steps.png", dpi=200); plt.close()

    # ---------- MeanFlow sweeps ----------
    if args.method == "meanflow" and args.sweep_steps is not None:
        from src.meanflow import MeanFlowNet, MeanFlowPipeline
        model = MeanFlowNet(hidden_dim=config.model.hidden_dim).to(device)
        model.load_state_dict(torch.load(Path("checkpoints", "meanflow.pth"), map_location=device))
        
        steps_list = [int(x.strip()) for x in args.sweep_steps.split(",")]
        wd_list, ed_list = [], []

        for steps in steps_list:
            # MeanFlowPipeline in this codebase is 1-step
            pipe = MeanFlowPipeline(model, device=device)
            samples = pipe.sample(args.sample_size).detach()
            samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
            
            tag = f"meanflow_steps1_etaNA_sweep{steps}"
            wd, ed = eval_and_save(tag, samples_np)
            wd_list.append(wd); ed_list.append(ed)
            
        import matplotlib.pyplot as plt
        plt.figure(); plt.plot(steps_list, wd_list, marker="o"); plt.xlabel("Steps (Target)"); plt.ylabel("W2"); plt.title(f"MeanFlow W2 vs Steps")
        plt.tight_layout(); plt.savefig(outdir / f"meanflow_w2_vs_steps.png", dpi=200); plt.close()
        plt.figure(); plt.plot(steps_list, ed_list, marker="o"); plt.xlabel("Steps (Target)"); plt.ylabel("ED"); plt.title(f"MeanFlow ED vs Steps")
        plt.tight_layout(); plt.savefig(outdir / f"meanflow_ed_vs_steps.png", dpi=200); plt.close()
    
    # ---------- single-run sampling ----------

    if args.method in ["ddpm", "ddim", "meanflow"]:
        #TODO: load the trained denoiser model
        # Load the trained denoiser model
        # Note: Both DDPM and DDIM use the same trained 'diffusion.pth' model weights
        if args.method == "meanflow":
             model = MeanFlowNet(hidden_dim=config.model.hidden_dim).to(device)
             model.load_state_dict(torch.load(Path("checkpoints", "meanflow.pth"), map_location=device))
        else:
             # DDPM/DDIM 
             model = load_ddpm_style_model(config, device)

        if args.method == "ddpm":
            #TODO: Create the DDPMScheduler and DDPMPipeline
            scheduler = DDPMScheduler(
                num_timesteps=config.scheduler.num_timesteps,
                beta_start=config.scheduler.beta_start,
                beta_end=config.scheduler.beta_end,
                device=device
            )
            pipe = DDPMPipeline(model, scheduler, device=device)
            samples_norm_t = pipe.sample(sample_size=args.sample_size)  # torch [N,2] normalized
            samples = samples_norm_t.detach()
            samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
            tag = f"ddpm_steps{scheduler.T}_etaNA"
            eval_and_save(tag, samples_np)

        elif args.method == "ddim":
            #TODO: Create the DDIMScheduler and DDIMPipeline
            scheduler = DDIMScheduler(
                num_timesteps=config.scheduler.num_timesteps,
                beta_start=config.scheduler.beta_start,
                beta_end=config.scheduler.beta_end,
                eta=config.scheduler.eta,
                device=device
            )
            pipe = DDIMPipeline(
                model, 
                scheduler, 
                num_inference_step=config.pipe.num_inference_steps, 
                device=device
            )
            samples_norm_t = pipe.sample(sample_size=args.sample_size)
            samples = samples_norm_t.detach()
            samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
            tag = f"ddim_steps{args.num_inference_steps}_eta{sanitize_float(args.eta)}"
            eval_and_save(tag, samples_np)
            
        elif args.method == "meanflow":
            from src.meanflow import MeanFlowNet, MeanFlowPipeline
            model = MeanFlowNet(hidden_dim=config.model.hidden_dim).to(device)
            model.load_state_dict(torch.load(Path("checkpoints", "meanflow.pth"), map_location=device))
            pipe = MeanFlowPipeline(model, device=device)
            samples_norm_t = pipe.sample(sample_size=args.sample_size)
            samples = samples_norm_t.detach()
            samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
            tag = f"meanflow_steps1_etaNA"
            eval_and_save(tag, samples_np)

    elif args.method == "gan":
        #TODO: Load the trained GAN generator and create the GANPipeline
        # Load the trained GAN generator
        model = GANGenerator(hidden_dim=config.generator.hidden_dim).to(device)
        gan_candidates = [
            Path("checkpoints", "gan_best.pth"),
            Path("checkpoints_gan", "gan_best.pth"),
            Path("checkpoints", "gan.pth"),
            Path("checkpoints_gan", "gan.pth"),
        ]
        
        checkpoint_path = None
        for cand in gan_candidates:
            if cand.exists():
                checkpoint_path = cand
                break
        
        if not checkpoint_path:
             print(f"Warning: GAN checkpoint not found in default locations. Trying fallback.")
             checkpoint_path = Path("checkpoints_gan", "gan.pth")

        print(f"Loading GAN model from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if "generator" in checkpoint:
            model.load_state_dict(checkpoint["generator"])
        else:
            model.load_state_dict(checkpoint)
        
        pipe = GANPipeline(model, device=device)
        
        samples_norm_t = pipe.sample(sample_size=args.sample_size)  # torch [N,2] normalized (assuming trained on normalized)
        
        samples = samples_norm_t.detach()
        samples_np = denorm_torch(samples, data_mean_t, data_std_t).detach().cpu().numpy()
        tag = f"gan_stepsNA_etaNA"
        eval_and_save(tag, samples_np)

    else:
        raise ValueError(f"Unknown method: {args.method}")
    
    
    # --- denormalize BEFORE metrics ---
    samples_t = denorm_torch(samples_norm_t, data_mean_t, data_std_t)
    samples_norm = samples_norm_t.detach().cpu().numpy()
    samples = samples_t.detach().cpu().numpy()
        
    # --- metrics computed in ORIGINAL scale ---
    wasserstein_dist = cal_2_wasserstein_dist(samples, target)
    energy_dist = cal_energy_distance(samples, target)

    data_mean = data_mean_t.detach().cpu().numpy()
    data_std = data_std_t.detach().cpu().numpy()
    
    print(f"Method: {args.method.upper()}")
    print("data_mean/std:", data_mean, data_std)
    print(f"2-Wasserstein Distance ({args.method.upper()}): {wasserstein_dist:.4f}")
    print(f"Energy Distance ({args.method.upper()}): {energy_dist:.4f}")
    print("target min/max:", target.min(axis=0), target.max(axis=0))
    print("samples(min/max) BEFORE denorm:", samples_norm.min(axis=0), samples_norm.max(axis=0))
    print("samples(min/max) AFTER  denorm:", samples.min(axis=0), samples.max(axis=0))

    os.makedirs("results", exist_ok=True)
    np.save(Path("results", f"{args.method}_generated_sample.npy"), samples)
    
    #  Generate Kaggle Submission CSV
    submission_path = Path("results", f"submission_{args.method}.csv")
    print(f"Generating submission file at: {submission_path}")
    
    with open(submission_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Header
        writer.writerow(['ID', 'x', 'y'])
        # Rows
        for i, point in enumerate(samples):
            # ID format: 0001, 0002, ... 5000
            writer.writerow([f"{i+1:04d}", point[0], point[1]])
            
    print("Submission file generated successfully.")

    
    plt.figure(figsize=(6, 6), dpi=300)
    plt.scatter(target[:, 0], target[:, 1], s=10, alpha=0.75, label="Ground Truth", marker='.', edgecolors='none')
    plt.scatter(samples[:, 0], samples[:, 1], s=10, alpha=0.75, label=args.method.upper(), marker='.', edgecolors='none')
    plt.xlim(-8, 8)
    plt.ylim(-8, 8)
    plt.grid(alpha=0.3)
    plt.legend()    
    plt.title(f"{args.method.upper()} (W2={wasserstein_dist:.4f})")
    plt.savefig(Path("results", f"{args.method}_steps{args.num_inference_steps}_eta{sanitize_float(args.eta)}.png"), dpi=300)
    print(f"Plot saved to results/{args.method}.png")
