"""Stage 3: fine-tune an ImageNet-pretrained ConvNeXt-Tiny.

Two modes, same model and recipe:
  crop   species classifier on MegaDetector crops. Trained on train-split
         frames of the 14 species whose top animal box has conf >= 0.2
         (frames where the animal has left the picture are dropped). The
         "blank" output is never trained; the detector decides blank.
  full   15-class classifier on whole frames, blanks included (no detector).

Recipe: 1 epoch head-only (lr 1e-3), then all layers with AdamW lr 1e-4,
weight decay 0.05, cosine decay, label smoothing 0.1, AMP. The checkpoint
with the best validation macro-F1 is kept. Afterwards it writes softmax
probabilities, plain and for the horizontally flipped image (test-time
augmentation), for every val and test image (crop mode: every image with any
box) to pretrained/outputs/probs_{tag}.npz for evaluate.py.

The tag defaults to {mode}_s{seed}_{size}_e{epochs}, e.g. full_s42_288_e15.

--task deer trains a 2-class model instead: deer vs. everything else
(probabilities: column 0 = other, column 1 = deer). In crop mode the
training frames then also include blank frames where the detector fired
(conf >= 0.2), as "other", so the crop model learns to reject false alarms.
The tag gets a "deer_" prefix. The kept checkpoint is the one with the highest
validation deer recall at >= 99% precision (false positives are the costly
error), not the highest macro-F1.

Usage: python pretrained/train_classifier.py --mode full [--size 288] [--epochs 15] [--seed 43]
       python pretrained/train_classifier.py --mode crop --max-batches 5   # smoke test
"""

import argparse
import time

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from common import (BLANK, BOXES, CHECKPOINT_DIR, DEFAULT_SOURCE, OUT_DIR, RESULTS_DIR,
                    load_class_names, load_index)
from make_crops import crop_box
from src import metrics
from src.utils import set_seed

MODEL = "convnext_tiny.in12k_ft_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TRAIN_CONF = 0.2
DEER_PRECISION = 0.99  # deer task: false positives must stay at or below 1%


def recall_at_precision(y, p, target):
    """Highest recall of class 1 over thresholds on p where precision >= target (0 if none)."""
    order = np.argsort(-p)
    tp = np.cumsum(y[order] == 1)
    prec = tp / np.arange(1, len(y) + 1)
    ok = prec >= target
    return float(tp[ok].max() / max((y == 1).sum(), 1)) if ok.any() else 0.0


class FrameDataset(Dataset):
    """Reads source JPEGs; in crop mode cuts the (optionally jittered) box."""

    def __init__(self, df, source, mode, train, size):
        self.files = df["file"].tolist()
        self.labels = df["class_idx"].to_numpy()
        self.boxes = df[["x", "y", "w", "h"]].to_numpy(dtype=float) if mode == "crop" else None
        self.source, self.mode, self.train = source, mode, train
        aug = [v2.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.85, 1.15), antialias=True),
               v2.RandomHorizontalFlip(), v2.ColorJitter(0.2, 0.2, 0.2)] if train else \
              [v2.Resize((size, size), antialias=True)]
        self.tf = v2.Compose([v2.ToImage(), *aug, v2.ToDtype(torch.float32, scale=True),
                              v2.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(f"{self.source}/{self.files[i]}") as im:
            im = im.convert("RGB")
            if self.boxes is not None:
                box = self.boxes[i].copy()
                if self.train:  # jitter the box a little: shift ±5%, scale ±10%
                    s = np.random.uniform(0.9, 1.1)
                    dx, dy = np.random.uniform(-0.05, 0.05, 2) * box[2:]
                    box = np.array([box[0] + dx - box[2] * (s - 1) / 2,
                                    box[1] + dy - box[3] * (s - 1) / 2, box[2] * s, box[3] * s])
                im = crop_box(im, box)
            return self.tf(im), int(self.labels[i]), i


def make_loader(df, args, train):
    ds = FrameDataset(df, args.source, args.mode, train, args.size)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train, num_workers=args.workers,
                      pin_memory=True, persistent_workers=args.workers > 0, drop_last=train)


@torch.no_grad()
def predict_probs(model, loader, device, blank_idx, mode, max_batches=None, flip=False):
    model.eval()
    out = []
    for b, (x, _, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        if flip:
            x = x.flip(-1)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x).float()
        if mode == "crop" and blank_idx is not None:
            logits[:, blank_idx] = -torch.inf
        out.append(torch.softmax(logits, 1).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["crop", "full"], required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    p.add_argument("--size", type=int, default=224, help="input size in pixels")
    p.add_argument("--tag", default=None, help="name for outputs (default from the settings)")
    p.add_argument("--task", choices=["species", "deer"], default="species",
                   help="species: 15 classes; deer: deer vs. other")
    p.add_argument("--max-batches", type=int, default=None, help="smoke test only")
    args = p.parse_args()
    deer = args.task == "deer"
    tag = args.tag or f"{'deer_' if deer else ''}{args.mode}_s{args.seed}_{args.size}_e{args.epochs}"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ["other", "deer"] if deer else load_class_names()
    blank_idx = None if deer else classes.index(BLANK)

    df = load_index()
    if deer:
        df["class_idx"] = (df["label"] == "DEER").astype(int)
    if args.mode == "crop":
        df = df.merge(pd.read_csv(BOXES, dtype={"image_id": str}), on="image_id")
        fit = df[df.md_conf >= TRAIN_CONF] if deer else df[(df.md_conf >= TRAIN_CONF) & (df.label != BLANK)]
    else:
        fit = df
    train_df, val_df = fit[fit.split == "train"], fit[fit.split == "val"]
    print(f"{tag}: train {len(train_df):,} val {len(val_df):,} frames at {args.size}px on {device}")

    model = timm.create_model(MODEL, pretrained=True, num_classes=len(classes),
                              drop_path_rate=0.1).to(device)
    train_loader, val_loader = make_loader(train_df, args, True), make_loader(val_df, args, False)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    head = list(model.get_classifier().parameters())
    head_ids = {id(q) for q in head}
    body = [q for q in model.parameters() if id(q) not in head_ids]
    steps = args.max_batches or len(train_loader)

    ckpt_dir = CHECKPOINT_DIR / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1.0, []
    smoke = args.max_batches is not None
    for epoch in range(1, args.epochs + 1):
        if epoch == 1:  # head only
            for q in body:
                q.requires_grad_(False)
            opt = torch.optim.AdamW(head, lr=1e-3, weight_decay=0.05)
            sched = None
        elif epoch == 2:  # everything
            for q in body:
                q.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(args.epochs - 1) * steps)
        model.train()
        t0, losses = time.time(), []
        for b, (x, y, _) in enumerate(train_loader):
            if smoke and b >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            losses.append(loss.item())
        probs = predict_probs(model, val_loader, device, blank_idx, args.mode, args.max_batches)
        yv = val_df["class_idx"].to_numpy()[:len(probs)]
        f1 = metrics.macro_f1(yv, probs.argmax(1))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": f1,
                        "val_accuracy": metrics.accuracy(yv, probs.argmax(1)),
                        "epoch_sec": round(time.time() - t0, 1)})
        # deer task: keep the checkpoint that catches the most deer at >= 99% precision
        sel = f1
        if deer:
            sel = recall_at_precision(yv, probs[:, 1], DEER_PRECISION)
            history[-1]["val_deer_recall_at_p99"] = sel
        improved = sel > best_f1
        if improved:
            best_f1 = sel
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        extra = f" | val deer recall @99% precision {sel:.4f}" if deer else ""
        print(f"epoch {epoch:2d} | train loss {history[-1]['train_loss']:.4f} | "
              f"val macro-F1 {f1:.4f}{extra}{' *' if improved else ''} | "
              f"{history[-1]['epoch_sec']:.0f}s", flush=True)

    if smoke:
        print("smoke run done (no probabilities written)")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(RESULTS_DIR / f"history_{tag}.csv", index=False)

    # Probabilities for every val/test image the evaluation might need.
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True))
    score = df[df.split.isin(["val", "test"])]
    if args.mode == "crop":
        score = score[score.md_conf > 0]
    loader = make_loader(score, args, False)
    probs = predict_probs(model, loader, device, blank_idx, args.mode)
    probs_flip = predict_probs(model, loader, device, blank_idx, args.mode, flip=True)
    prior = np.bincount(train_df["class_idx"], minlength=len(classes)) / len(train_df)
    np.savez_compressed(OUT_DIR / f"probs_{tag}.npz", image_id=score["image_id"].to_numpy(),
                        probs=probs.astype(np.float32), probs_flip=probs_flip.astype(np.float32),
                        train_prior=prior)
    print(f"best val macro-F1 {best_f1:.4f} | wrote probs for {len(score):,} val/test images")


if __name__ == "__main__":
    main()
