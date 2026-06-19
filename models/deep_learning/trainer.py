"""
models/deep_learning/trainer.py

Training loop for the U-Net segmentation model.
Features: mixed-precision, cosine LR scheduling, early stopping, MLflow logging.
"""
from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.deep_learning.unet import UNet
from utils.logger import get_logger

log = get_logger("unet_trainer")


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------

class DiceLoss(nn.Module):
    """Soft multi-class Dice loss (complementary to CrossEntropy)."""

    def __init__(self, num_classes: int, smooth: float = 1.0):
        super().__init__()
        self.C     = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.softmax(logits, dim=1)   # (B, C, H, W)
        targets_oh = torch.zeros_like(probs).scatter_(1, targets.unsqueeze(1), 1)

        intersection = (probs * targets_oh).sum(dim=(2, 3))
        cardinality  = probs.sum(dim=(2, 3)) + targets_oh.sum(dim=(2, 3))
        dice_per_class = (2 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


class CombinedLoss(nn.Module):
    """Weighted sum of CrossEntropy and Dice losses."""

    def __init__(self, num_classes: int, ce_weight: float = 0.6):
        super().__init__()
        self.ce     = nn.CrossEntropyLoss(ignore_index=255)
        self.dice   = DiceLoss(num_classes)
        self.w_ce   = ce_weight
        self.w_dice = 1.0 - ce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.w_ce * self.ce(logits, targets) + self.w_dice * self.dice(logits, targets)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def pixel_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds   = logits.argmax(dim=1)
    valid   = targets != 255
    correct = (preds[valid] == targets[valid]).sum().item()
    total   = valid.sum().item()
    return correct / (total + 1e-9)


def mean_iou(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    preds = logits.argmax(dim=1).cpu().numpy()
    tgts  = targets.cpu().numpy()
    ious  = []
    for c in range(num_classes):
        pred_c = preds == c
        true_c = tgts  == c
        inter  = (pred_c & true_c).sum()
        union  = (pred_c | true_c).sum()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class UNetTrainer:
    """
    Manages the full training lifecycle for UNet.

    Parameters
    ----------
    model      : UNet instance
    cfg        : project config dict
    device     : torch device (auto-detected if None)
    """

    def __init__(self, model: UNet, cfg: dict, device: str | None = None):
        self.model      = model
        self.cfg        = cfg
        self.u_cfg      = cfg["unet"]
        self.n_classes  = self.u_cfg["num_classes"]
        self.device     = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        log.info(f"UNetTrainer device: {self.device}  |  params: {model.param_count:,}")

    # ------------------------------------------------------------------
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        checkpoint_dir: str | Path = "outputs/checkpoints",
    ) -> None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

        optimizer  = AdamW(self.model.parameters(), lr=self.u_cfg["learning_rate"], weight_decay=1e-4)
        scheduler  = CosineAnnealingLR(optimizer, T_max=self.u_cfg["epochs"], eta_min=1e-6)
        criterion  = CombinedLoss(self.n_classes)
        scaler     = GradScaler(enabled=self.u_cfg.get("mixed_precision", True))

        best_val_iou = 0.0
        patience_ctr = 0
        patience     = self.u_cfg.get("patience", 10)

        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="UNet"):
            mlflow.log_params({k: v for k, v in self.u_cfg.items()})

            for epoch in range(1, self.u_cfg["epochs"] + 1):
                train_loss = self._train_epoch(train_loader, optimizer, criterion, scaler)
                val_loss, val_acc, val_iou = self._val_epoch(val_loader, criterion)
                scheduler.step()

                lr = optimizer.param_groups[0]["lr"]
                log.info(
                    f"Epoch {epoch:03d}/{self.u_cfg['epochs']} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"val_acc={val_acc:.4f} | val_mIoU={val_iou:.4f} | lr={lr:.2e}"
                )

                mlflow.log_metrics({
                    "train_loss": train_loss, "val_loss": val_loss,
                    "val_accuracy": val_acc,  "val_mIoU": val_iou,
                    "lr": lr,
                }, step=epoch)

                # Checkpoint
                if val_iou > best_val_iou:
                    best_val_iou = val_iou
                    patience_ctr = 0
                    ckpt_path = Path(checkpoint_dir) / "unet_best.pt"
                    torch.save(self.model.state_dict(), ckpt_path)
                    log.info(f"  ✔ New best mIoU={best_val_iou:.4f} — saved to {ckpt_path}")
                else:
                    patience_ctr += 1
                    if patience_ctr >= patience:
                        log.info(f"Early stopping at epoch {epoch}")
                        break

            mlflow.log_metric("best_val_mIoU", best_val_iou)
            mlflow.pytorch.log_model(self.model, "unet_model")

        log.info(f"Training complete. Best val mIoU: {best_val_iou:.4f}")

    # ------------------------------------------------------------------
    def _train_epoch(self, loader, optimizer, criterion, scaler) -> float:
        self.model.train()
        total_loss = 0.0

        for imgs, labels in tqdm(loader, desc="Train", leave=False):
            imgs   = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()
            with autocast(enabled=self.u_cfg.get("mixed_precision", True)):
                logits = self.model(imgs)
                loss   = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _val_epoch(self, loader, criterion) -> tuple[float, float, float]:
        self.model.eval()
        total_loss = total_acc = total_iou = 0.0

        for imgs, labels in tqdm(loader, desc="Val  ", leave=False):
            imgs   = imgs.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(imgs)
            loss   = criterion(logits, labels)
            total_loss += loss.item()
            total_acc  += pixel_accuracy(logits, labels)
            total_iou  += mean_iou(logits, labels, self.n_classes)

        n = len(loader)
        return total_loss / n, total_acc / n, total_iou / n

    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """Run inference; returns predicted class map (B, H, W)."""
        self.model.eval()
        images = images.to(self.device)
        logits = self.model(images)
        return logits.argmax(dim=1).cpu()
