"""Small helpers shared by every script."""

import random
import subprocess

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix Python, NumPy and PyTorch seeds so a run can be reproduced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit() -> str:
    """Current commit hash, recorded in results/runs.csv for every run."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"
