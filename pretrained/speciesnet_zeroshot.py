"""Round 3a: score Google's SpeciesNet crop classifier on our crops, untrained.

SpeciesNet (EfficientNetV2-M, 480 px, trained on millions of camera-trap
images) predicts 2,498 labels. Each of our 14 species is mapped to the
SpeciesNet labels of its genus (squirrels: the whole squirrel family except
marmots; porcupine: the New World porcupine family). The probabilities of a
species' labels are summed and renormalised over our 14 species; mass on
unrelated labels is dropped. The detector still decides blank.

Writes pretrained/outputs/probs_{tag}.npz in the format train_classifier.py
uses, so evaluate.py can use it as a --crop run.

Download (Kaggle, ~224 MB, needs onnx2torch to unpickle):
  python -c "import kagglehub; kagglehub.model_download('google/speciesnet/pyTorch/v4.0.3a')"

Usage: python pretrained/speciesnet_zeroshot.py [--tag speciesnet_zs]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from common import BLANK, BOXES, DEFAULT_SOURCE, OUT_DIR, load_class_names, load_index

SN_DIR = Path.home() / ".cache/kagglehub/models/google/speciesnet/pyTorch/v4.0.3a/1"
SN_MODEL = SN_DIR / "always_crop_99710272_22x8_v12_epoch_00148.pt"
SN_LABELS = SN_DIR / "always_crop_99710272_22x8_v12_epoch_00148.labels.20260609.txt"
SN_SIZE = 480
TRAIN_CONF = 0.2

# our class -> (taxonomy level, value); level is "genus" or "family"
MAP = {"DEER": ("genus", "odocoileus"), "ELK": ("genus", "cervus"),
       "RACCOON": ("genus", "procyon"), "TURKEY": ("genus", "meleagris"),
       "COTTONTAIL": ("genus", "sylvilagus"), "SNOWSHOEHARE": ("genus", "lepus"),
       "COYOTE": ("genus", "canis"), "FOXGRAY": ("genus", "urocyon"),
       "FOXRED": ("genus", "vulpes"), "BEAR": ("genus", "ursus"),
       "OPOSSUM": ("genus", "didelphis"), "PORCUPINE": ("family", "erethizontidae"),
       "BOBCAT": ("genus", "lynx"), "SQUIRRELSANDCHIPMUNKS": ("family", "sciuridae")}


def label_matrix(classes) -> np.ndarray:
    """(2498, n_classes) 0/1 matrix: which SpeciesNet labels count for which class."""
    cols = ["id", "class", "order", "family", "genus", "species", "common"]
    lab = pd.DataFrame([line.split(";") for line in SN_LABELS.read_text().splitlines()], columns=cols)
    M = np.zeros((len(lab), len(classes)), dtype=np.float32)
    for c, (level, value) in MAP.items():
        hit = lab[level] == value
        if c == "COYOTE":
            hit &= lab.species != "familiaris"  # not domestic dogs
        if c == "SQUIRRELSANDCHIPMUNKS":
            hit &= lab.genus != "marmota"  # woodchucks are not in our class
        M[hit.to_numpy(), classes.index(c)] = 1
    return M


def load_speciesnet(device):
    return torch.load(SN_MODEL, weights_only=False, map_location=device).eval()


class SNCrops(Dataset):
    """Tight detector crop (no padding, as SpeciesNet does), 480 px, HWC in [0, 1]."""

    def __init__(self, df, source):
        self.files, self.source = df["file"].tolist(), source
        self.boxes = df[["x", "y", "w", "h"]].to_numpy(dtype=float)
        self.tf = v2.Compose([v2.ToImage(), v2.Resize((SN_SIZE, SN_SIZE), antialias=False),
                              v2.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(f"{self.source}/{self.files[i]}") as im:
            im = im.convert("RGB")
            W, H = im.size
            x, y, w, h = self.boxes[i]
            l, t = int(x * W), int(y * H)
            cw, ch = max(int(w * W), 1), max(int(h * H), 1)
            im = im.crop((l, t, l + cw, t + ch))
            return self.tf(im).permute(1, 2, 0)  # HWC


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="speciesnet_zs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = load_class_names()
    M = torch.from_numpy(label_matrix(classes)).to(device)
    print("SpeciesNet labels per class:",
          {c: int(M[:, i].sum()) for i, c in enumerate(classes) if c != BLANK})

    df = load_index().merge(pd.read_csv(BOXES, dtype={"image_id": str}), on="image_id")
    score = df[df.split.isin(["val", "test"]) & (df.md_conf > 0)]
    model = load_speciesnet(device)
    loader = DataLoader(SNCrops(score, args.source), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=True)
    out = {"probs": [], "probs_flip": []}
    for b, x in enumerate(loader):
        x = x.to(device, non_blocking=True)
        for key, inp in (("probs", x), ("probs_flip", x.flip(2))):  # dim 2 = width in NHWC
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(inp).float()
            q = torch.softmax(logits, 1) @ M
            out[key].append((q / q.sum(1, keepdim=True).clamp_min(1e-12)).cpu())
        if b % 50 == 0:
            print(f"batch {b}/{len(loader)}", flush=True)
    probs, probs_flip = (torch.cat(out[k]).numpy() for k in ("probs", "probs_flip"))

    train = df[(df.split == "train") & (df.md_conf >= TRAIN_CONF) & (df.label != BLANK)]
    prior = np.bincount(train["class_idx"], minlength=len(classes)) / len(train)
    np.savez_compressed(OUT_DIR / f"probs_{args.tag}.npz", image_id=score["image_id"].to_numpy(),
                        probs=probs.astype(np.float32), probs_flip=probs_flip.astype(np.float32),
                        train_prior=prior)
    det = score.md_conf >= TRAIN_CONF
    sub = score[det & (score.label != BLANK)]
    acc = (probs[(det & (score.label != BLANK)).to_numpy()].argmax(1) == sub.class_idx).mean()
    print(f"wrote probs for {len(score):,} images; crop accuracy on detected animals {acc:.3f}")


if __name__ == "__main__":
    main()
