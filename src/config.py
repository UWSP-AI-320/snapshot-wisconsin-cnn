"""Experiment configuration.

One dataclass holds every setting. B0 is the defaults; each ablation
script changes exactly one field (spec: "Each changes exactly one thing
from B0"). Owner: Model lead.
"""

from dataclasses import dataclass, asdict, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = PROJECT_ROOT / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"  # git-ignored (*.pt)

# Seeds fixed by the project plan. B0 uses all three; ablations use the first two.
B0_SEEDS = (42, 43, 44)
ABLATION_SEEDS = (42, 43)


@dataclass(frozen=True)
class Config:
    # Identity
    experiment: str = "B0"        # B0, A1, A2, A3, A4, A5
    setting: str = "baseline"     # e.g. "blocks=6", "res=64", "aug=none"
    split: str = "grouped"        # "grouped" (main) or "random" (RQ1 only)
    seed: int = 42

    # Data
    resolution: int = 128         # A3: 64, 96
    augmentation: str = "standard"  # A4: "none", "standard", "grayscale"

    # Model
    blocks: int = 4               # A1: 3, 6
    residual: bool = False        # A2: True (with blocks=6)
    base_channels: int = 32
    dropout: float = 0.3

    # Loss
    class_weighted: bool = False  # A5: True

    # Optimisation
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 30
    patience: int = 10            # early stopping on val macro-F1 (5 cut runs short; see docs/pipeline.md)
    # Keep the same for every reported run: the number of workers changes the
    # random augmentation stream, so it is part of what makes a run reproducible.
    num_workers: int = 4

    # Smoke tests only: stop each loop after this many batches. Runs with
    # max_batches set write to results/smoke/ and never to results/runs.csv.
    max_batches: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def run_name(self) -> str:
        return f"{self.experiment}_{self.setting}_{self.split}_s{self.seed}"


B0 = Config()


def ablation(**changes) -> Config:
    """Return B0 with the given fields changed. Use this in every run_aX script."""
    return replace(B0, **changes)
