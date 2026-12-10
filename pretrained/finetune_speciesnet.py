"""Round 3b: fine-tune SpeciesNet's crop classifier on our crops.

No new head: each of our 14 species' logit is the log-sum-exp of the
SpeciesNet logits mapped to it (see speciesnet_zeroshot.MAP), so training
starts from the zero-shot model and adjusts all of it. Trained on the same
frames as the ConvNeXt crop model (train split, species, top box conf >=
0.2), with box jitter, flips and colour jitter. Blank is never trained; the
detector decides it.

The published crops come from 329 px images, so the default input is 320 px
rather than SpeciesNet's 480 (upscaling adds no detail and costs memory).

Recipe: AdamW lr 5e-5, weight decay 0.05, 1 epoch linear warm-up then cosine,
label smoothing 0.1, fp16 AMP. Keeps the best validation macro-F1 and writes
probs_{tag}.npz like train_classifier.py (plain and flipped).

Usage: python pretrained/finetune_speciesnet.py [--epochs 8] [--size 320] [--seed 42]
       python pretrained/finetune_speciesnet.py --max-batches 20   # speed/memory check
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from common import BLANK, BOXES, CHECKPOINT_DIR, DEFAULT_SOURCE, OUT_DIR, RESULTS_DIR, load_class_names, load_index
from speciesnet_zeroshot import label_matrix, load_speciesnet
from src import metrics
from src.utils import set_seed

TRAIN_CONF = 0.2


class Crops(Dataset):
    """Tight detector crop (optionally jittered), resized square, HWC in [0, 1]."""

    def __init__(self, df, source, size, train):
        self.files, self.source, self.train = df["file"].tolist(), source, train
        self.labels = df["class_idx"].to_numpy()
        self.boxes = df[["x", "y", "w", "h"]].to_numpy(dtype=float)
        aug = [v2.RandomHorizontalFlip(), v2.ColorJitter(0.2, 0.2, 0.2)] if train else []
        self.tf = v2.Compose([v2.ToImage(), v2.Resize((size, size), antialias=True), *aug,
                              v2.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(f"{self.source}/{self.files[i]}") as im:
            im = im.convert("RGB")
            W, H = im.size
            x, y, w, h = self.boxes[i]
            if self.train:  # shift ±5%, scale ±10%
                s = np.random.uniform(0.9, 1.1)
                dx, dy = np.random.uniform(-0.05, 0.05, 2) * (w, h)
                x, y, w, h = x + dx - w * (s - 1) / 2, y + dy - h * (s - 1) / 2, w * s, h * s
            l, t = max(int(x * W), 0), max(int(y * H), 0)
            r, b = min(int((x + w) * W), W), min(int((y + h) * H), H)
            im = im.crop((l, t, max(r, l + 1), max(b, t + 1)))
            return self.tf(im).permute(1, 2, 0), int(self.labels[i])


class Grouped(nn.Module):
    """SpeciesNet with its 2,498 logits pooled into our animal classes."""

    def __init__(self, net, M):
        super().__init__()
        self.net = net
        self.register_buffer("logM", torch.log(M))  # (2498, K): 0 where mapped, -inf elsewhere

    def forward(self, x):
        z = self.net(x).float()
        return torch.logsumexp(z[:, :, None] + self.logM[None], dim=1)


@torch.no_grad()
def predict(model, loader, device, max_batches=None, flip=False):
    model.eval()
    out = []
    for b, (x, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        if flip:
            x = x.flip(2)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.softmax(model(x), 1).cpu())
    return torch.cat(out).numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    p.add_argument("--tag", default=None)
    p.add_argument("--max-batches", type=int, default=None, help="speed/memory check only")
    args = p.parse_args()
    tag = args.tag or f"sn_s{args.seed}_{args.size}_e{args.epochs}"
    smoke = args.max_batches is not None

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = load_class_names()
    animal = [i for i, c in enumerate(classes) if c != BLANK]   # model output k -> class animal[k]
    to_k = {c: k for k, c in enumerate(animal)}
    M = torch.from_numpy(label_matrix(classes)[:, animal])

    df = load_index().merge(pd.read_csv(BOXES, dtype={"image_id": str}), on="image_id")
    fit = df[(df.md_conf >= TRAIN_CONF) & (df.label != BLANK)]
    train_df, val_df = fit[fit.split == "train"], fit[fit.split == "val"]
    print(f"{tag}: train {len(train_df):,} val {len(val_df):,} crops at {args.size}px on {device}")

    model = Grouped(load_speciesnet(device), M).to(device)
    for q in model.parameters():
        q.requires_grad_(True)
    print(f"trainable params {sum(q.numel() for q in model.parameters() if q.requires_grad)/1e6:.1f}M")

    def loader(d, train):
        return DataLoader(Crops(d, args.source, args.size, train), batch_size=args.batch_size,
                          shuffle=train, num_workers=args.workers, pin_memory=True,
                          persistent_workers=args.workers > 0, drop_last=train)

    train_loader, val_loader = loader(train_df, True), loader(val_df, False)
    steps = (args.max_batches or len(train_loader)) * args.epochs
    warm = args.max_batches or len(train_loader)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr,
                            weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(steps - warm, 1))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    yv = np.array([to_k[c] for c in val_df["class_idx"]])

    ckpt = CHECKPOINT_DIR / tag
    ckpt.mkdir(parents=True, exist_ok=True)
    zs = predict(model, val_loader, device, args.max_batches)
    best, history = metrics.macro_f1(yv[:len(zs)], zs.argmax(1)), []
    print(f"epoch  0 (zero-shot) | val macro-F1 {best:.4f}", flush=True)
    torch.save(model.net.state_dict(), ckpt / "best.pt")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for b, (x, y) in enumerate(train_loader):
            if smoke and b >= args.max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = torch.tensor([to_k[int(c)] for c in y], device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        pv = predict(model, val_loader, device, args.max_batches)
        f1 = metrics.macro_f1(yv[:len(pv)], pv.argmax(1))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": f1,
                        "epoch_sec": round(time.time() - t0, 1)})
        improved = f1 > best
        if improved:
            best = f1
            torch.save(model.net.state_dict(), ckpt / "best.pt")
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(f"epoch {epoch:2d} | train loss {history[-1]['train_loss']:.4f} | val macro-F1 {f1:.4f}"
              f"{' *' if improved else ''} | {history[-1]['epoch_sec']:.0f}s | peak {mem:.1f} GB", flush=True)

    if smoke:
        print("smoke run done (no probabilities written)")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(RESULTS_DIR / f"history_{tag}.csv", index=False)

    model.net.load_state_dict(torch.load(ckpt / "best.pt", map_location=device, weights_only=True))
    score = df[df.split.isin(["val", "test"]) & (df.md_conf > 0)]
    sl = loader(score, False)

    def expand(pk):  # back to all classes, blank = 0
        full = np.zeros((len(pk), len(classes)), dtype=np.float32)
        full[:, animal] = pk
        return full

    probs, probs_flip = expand(predict(model, sl, device)), expand(predict(model, sl, device, flip=True))
    prior = np.bincount(train_df["class_idx"], minlength=len(classes)) / len(train_df)
    np.savez_compressed(OUT_DIR / f"probs_{tag}.npz", image_id=score["image_id"].to_numpy(),
                        probs=probs, probs_flip=probs_flip, train_prior=prior)
    print(f"best val macro-F1 {best:.4f} | wrote probs for {len(score):,} val/test images")


if __name__ == "__main__":
    main()
