"""Training loop shared by every experiment. Owner: Model lead.

Rules this file enforces:
  - early stopping and checkpoint choice use VALIDATION macro-F1 only
  - the test set is evaluated exactly once, after training, with the best checkpoint
  - every run writes one row to results/runs.csv (a re-run replaces its row)

Outputs per run (run name = cfg.run_name()):
  checkpoints/<run>/last.pt        resume point, saved every epoch (git-ignored)
  checkpoints/<run>/best.pt        best weights by val macro-F1 (git-ignored)
  results/history/<run>.csv        per-epoch train loss, val loss, val macro-F1, lr
  results/history/<run>_batches.csv  per-batch train loss (loss curve)
  results/predictions/<run>.csv    one row per test image: true, predicted, and the
                                   top-3 classes with their softmax probabilities
  results/runs.csv                 one row per run
Smoke runs (cfg.max_batches set) write under results/smoke/ instead and
never evaluate the test set.

Resume note: after a restart, the DataLoader shuffle order starts again from
the seed, so a resumed run is close to, but not bit-identical with, an
uninterrupted one. Record any resumed runs in the weekly log.
"""

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import metrics
from .config import CHECKPOINT_DIR, RESULTS_DIR, Config
from .data import build_dataloaders
from .models import build_model, count_parameters
from .utils import get_device, git_commit, set_seed


@dataclass
class RunResult:
    best_epoch: int
    epochs_run: int
    val_macro_f1: float
    test_macro_f1: float
    test_accuracy: float
    runtime_sec: float


def out_dir(cfg: Config) -> Path:
    return RESULTS_DIR / "smoke" if cfg.max_batches else RESULTS_DIR


def build_loss(cfg: Config, train_class_counts: torch.Tensor) -> nn.Module:
    """Cross-entropy; with cfg.class_weighted, weight each class by inverse
    training frequency, scaled so the weights average 1 (A5). TRAIN counts only."""
    if not cfg.class_weighted:
        return nn.CrossEntropyLoss()
    counts = train_class_counts.float().clamp(min=1)
    weights = counts.sum() / (len(counts) * counts)
    return nn.CrossEntropyLoss(weight=weights)


def build_optimizer_and_scheduler(cfg: Config, model: nn.Module):
    """AdamW(lr, weight_decay) + cosine schedule over cfg.max_epochs (stepped per epoch)."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs)
    return opt, sched


def _autocast(device: torch.device):
    # Mixed precision on GPU roughly doubles speed on Colab's T4; off on CPU.
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=device.type == "cuda")


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device,
                    max_batches=None) -> list[float]:
    """Train for one epoch; return the loss of every batch (for the loss curve)."""
    model.train()
    losses = []
    for i, (x, y, _) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    return losses


TOP_K = 3  # classes (with softmax probabilities) saved per test image


@torch.no_grad()
def predict(model, loader, device, loss_fn=None, max_batches=None):
    """Return (y_true, y_pred, topk_prob, topk_idx, rows, mean_loss) for a whole loader.

    topk_prob and topk_idx are (n, TOP_K), highest probability first, so
    y_pred == topk_idx[:, 0] and the prediction's confidence is topk_prob[:, 0].
    """
    model.eval()
    ys, preds, probs, idxs, rows, loss_sum, n = [], [], [], [], [], 0.0, 0
    for i, (x, y, r) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _autocast(device):
            logits = model(x)
        if loss_fn is not None:
            loss_sum += loss_fn(logits.float(), y).item() * len(y)
            n += len(y)
        prob = logits.float().softmax(dim=1)
        top_p, top_i = prob.topk(TOP_K, dim=1)
        ys.append(y.cpu()); preds.append(top_i[:, 0].cpu()); rows.append(r)
        probs.append(top_p.cpu()); idxs.append(top_i.cpu())
    cat = lambda t: torch.cat(t).numpy()
    return (cat(ys), cat(preds), cat(probs), cat(idxs), cat(rows),
            loss_sum / n if n else float("nan"))


def save_history(cfg: Config, history: list[dict], batch_losses: list[dict]) -> None:
    d = out_dir(cfg) / "history"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(d / f"{cfg.run_name()}.csv", index=False)
    pd.DataFrame(batch_losses).to_csv(d / f"{cfg.run_name()}_batches.csv", index=False)


def save_test_predictions(cfg: Config, test_index: pd.DataFrame, class_names,
                          y_true, y_pred, topk_prob, topk_idx, rows) -> None:
    """One row per test image, joined to its metadata, so RQ2, the confusion
    matrix and the error gallery can be made without retraining.

    confidence is the predicted class's softmax probability (= top1_prob);
    top{k}_label / top{k}_prob are the k-th most probable class and its
    probability, for k = 1..TOP_K."""
    pred = pd.DataFrame({"row": rows, "y_true": y_true, "y_pred": y_pred,
                         "confidence": topk_prob[:, 0].round(4)})
    for k in range(topk_prob.shape[1]):
        pred[f"top{k + 1}_label"] = [class_names[i] for i in topk_idx[:, k]]
        pred[f"top{k + 1}_prob"] = topk_prob[:, k].round(4)
    keep = [c for c in ("row", "image_id", "label", "capture_id", "group_id",
                        "is_common", "is_night") if c in test_index]
    out = test_index[keep].merge(pred, on="row", how="inner", validate="one_to_one")
    out["pred_label"] = [class_names[i] for i in out["y_pred"]]
    out["correct"] = out["y_true"] == out["y_pred"]
    d = out_dir(cfg) / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"{cfg.run_name()}.csv", index=False)


def append_run(cfg: Config, result: RunResult, n_params: int, device: torch.device) -> None:
    """Write config + metrics + git commit to runs.csv, replacing an earlier row
    for the same run name."""
    path = out_dir(cfg) / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": cfg.run_name(),
        **cfg.to_dict(),
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "val_macro_f1": round(result.val_macro_f1, 5),
        "test_macro_f1": round(result.test_macro_f1, 5),
        "test_accuracy": round(result.test_accuracy, 5),
        "runtime_sec": round(result.runtime_sec, 1),
        "n_params": n_params,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "git_commit": git_commit(),
    }
    runs = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(runs):
        runs = runs[runs["run_name"] != row["run_name"]]
    pd.concat([runs, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


def _rng_state() -> dict:
    s = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def _set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def run_experiment(cfg: Config) -> RunResult:
    """Full pipeline for one config and seed:
    set seed -> data -> model -> train with early stopping on val macro-F1
    (checkpoint every epoch so a Colab disconnect can resume) -> load best
    checkpoint -> evaluate test ONCE -> save predictions, history, runs.csv row.
    """
    set_seed(cfg.seed)
    device = get_device()
    print(f"=== {cfg.run_name()} on {device}")

    data = build_dataloaders(cfg)
    model = build_model(cfg, len(data.class_names)).to(device)
    n_params = count_parameters(model)
    loss_fn = build_loss(cfg, data.train_class_counts).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(cfg, model)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    print(f"params {n_params:,} | train {len(data.train.dataset):,} "
          f"val {len(data.val.dataset):,} test {len(data.test.dataset):,}")

    ckpt_dir = CHECKPOINT_DIR / ("smoke" if cfg.max_batches else "") / cfg.run_name()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"

    start_epoch, best_f1, best_epoch, history, batch_losses = 1, -1.0, 0, [], []
    elapsed_before = 0.0
    if last.exists():
        s = torch.load(last, map_location=device, weights_only=False)
        if s["config"] == cfg.to_dict():
            model.load_state_dict(s["model"])
            optimizer.load_state_dict(s["optimizer"])
            scheduler.load_state_dict(s["scheduler"])
            scaler.load_state_dict(s["scaler"])
            _set_rng_state(s["rng"])
            start_epoch, best_f1, best_epoch = s["epoch"] + 1, s["best_f1"], s["best_epoch"]
            history, batch_losses = s["history"], s["batch_losses"]
            elapsed_before = s["elapsed"]
            print(f"Resuming from epoch {s['epoch']} (best val macro-F1 {best_f1:.4f})")

    t0 = time.time()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, cfg.max_epochs + 1):
        if epoch - best_epoch > cfg.patience and best_epoch > 0:
            break
        te = time.time()
        losses = train_one_epoch(model, data.train, loss_fn, optimizer, scaler, device,
                                 cfg.max_batches)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        yv, pv, _, _, _, val_loss = predict(model, data.val, device, loss_fn, cfg.max_batches)
        val_f1 = metrics.macro_f1(yv, pv)

        batch_losses += [{"epoch": epoch, "batch": i, "loss": l} for i, l in enumerate(losses)]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_loss": val_loss, "val_macro_f1": val_f1,
                        "val_accuracy": metrics.accuracy(yv, pv), "lr": lr,
                        "epoch_sec": round(time.time() - te, 1)})
        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch = val_f1, epoch
            torch.save(model.state_dict(), best)
        print(f"epoch {epoch:2d} | train loss {history[-1]['train_loss']:.4f} | "
              f"val loss {val_loss:.4f} | val macro-F1 {val_f1:.4f}"
              f"{' *' if improved else ''} | {history[-1]['epoch_sec']:.0f}s", flush=True)

        torch.save({"config": cfg.to_dict(), "epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "rng": _rng_state(), "best_f1": best_f1,
                    "best_epoch": best_epoch, "history": history,
                    "batch_losses": batch_losses,
                    "elapsed": elapsed_before + time.time() - t0}, last)
        save_history(cfg, history, batch_losses)

    runtime = elapsed_before + time.time() - t0
    if cfg.max_batches:
        # Smoke runs never touch the test set.
        result = RunResult(best_epoch, len(history), best_f1, float("nan"), float("nan"), runtime)
        append_run(cfg, result, n_params, device)
        print(f"smoke run done | best val macro-F1 {best_f1:.4f} | {runtime / 60:.1f} min")
        return result

    # Test set: once, with the best validation checkpoint.
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    yt, pt, top_p, top_i, rows, _ = predict(model, data.test, device)
    save_test_predictions(cfg, data.test_index, data.class_names, yt, pt, top_p, top_i, rows)

    result = RunResult(best_epoch=best_epoch, epochs_run=len(history), val_macro_f1=best_f1,
                       test_macro_f1=metrics.macro_f1(yt, pt),
                       test_accuracy=metrics.accuracy(yt, pt), runtime_sec=runtime)
    append_run(cfg, result, n_params, device)
    print(f"best epoch {result.best_epoch} | val macro-F1 {result.val_macro_f1:.4f} | "
          f"test macro-F1 {result.test_macro_f1:.4f} | test acc {result.test_accuracy:.4f} | "
          f"{result.runtime_sec / 60:.1f} min")
    return result
