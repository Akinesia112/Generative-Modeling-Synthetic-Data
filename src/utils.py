import random

import numpy as np
import torch
from pathlib import Path


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.mps.is_available():
        return "mps"
    else:
        return "cpu"


def set_random_seed(random_seed: int = 0, deterministic: bool = True) -> None:
    np.random.seed(random_seed)
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic

def sanitize_float(x: float) -> str:
    s = f"{x:.3f}"
    return s.replace("-", "m").replace(".", "p")

def save_scatter_png(gt, samples, out_path, title=None, lim=8.0):
    """
    gt, samples: numpy arrays [N,2]
    """
    import matplotlib.pyplot as plt
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    
    plt.scatter(gt[:, 0], gt[:, 1], s=3, alpha=0.6, label="Ground Truth")
    plt.scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.6, label="Generated")
    plt.xlim([-lim, lim]); plt.ylim([-lim, lim])
    plt.grid(True, alpha=0.3)
    if title:
        plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def make_gif(frame_paths, gif_path, duration_ms=120):
    from PIL import Image
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    if not frame_paths:
        return

    frames = [Image.open(p).convert("RGB") for p in frame_paths]
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
