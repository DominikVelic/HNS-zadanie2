from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection import MeanAveragePrecision
from torchvision import tv_tensors
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import v2

from .config import *

DEVICE = select_device()

AUG = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomVerticalFlip(),
    v2.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.5, 1.5)),
    v2.ColorJitter(brightness=0.4, saturation=0.7, hue=0.015),
    v2.SanitizeBoundingBoxes(),
])


class WasherDataset(Dataset):
    """Reads <dir>/images + <dir>/labels (YOLO format). Labels are shifted by +1, 0 = background."""

    def __init__(self, folder: Path, augment=False):
        self.images = sorted(p for p in (folder / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        img = tv_tensors.Image(decode_image(str(path), mode=ImageReadMode.RGB))
        h, w = img.shape[-2:]
        label = path.parent.parent / "labels" / f"{path.stem}.txt"
        lines = label.read_text(encoding="utf-8").splitlines() if label.exists() else []
        annotations = [line for line in lines if line.partition("#")[0].strip()]
        a = np.loadtxt(annotations, ndmin=2).reshape(-1, 5) if annotations else np.zeros((0, 5))
        xc, yc, bw, bh = (a[:, 1:] * [w, h, w, h]).T
        boxes = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)
        target = {
            "boxes": tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32), format="XYXY", canvas_size=(h, w)),
            "labels": torch.tensor(a[:, 0], dtype=torch.int64) + 1,
        }
        if self.augment:
            img, target = AUG(img, target)
        return v2.functional.to_dtype(img, torch.float32, scale=True), target


def collate(batch):
    return tuple(zip(*batch))


def loader(folder: Path, augment=False, shuffle=False):
    return DataLoader(WasherDataset(folder, augment), BATCH, shuffle=shuffle, num_workers=4, collate_fn=collate)


def build_model(weights="DEFAULT"):
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None, min_size=IMGSZ,
                                        max_size=IMGSZ, box_score_thresh=0.001)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(NAMES) + 1)
    return model.to(DEVICE)


@torch.no_grad()
def evaluate(model, dl):
    """Precision, Recall, mAP50 and the PR curve (IoU 0.5). P and R are taken at the max-F1 point."""
    model.eval()
    metric = MeanAveragePrecision(iou_thresholds=[0.5], class_metrics=True, extended_summary=True)
    for imgs, targets in dl:
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type != "mps"):
            preds = model([im.to(DEVICE) for im in imgs])
        metric.update([{"boxes": p["boxes"].float().cpu(), "scores": p["scores"].float().cpu(),
                        "labels": p["labels"].cpu()} for p in preds],
                      [{"boxes": t["boxes"].as_subclass(torch.Tensor), "labels": t["labels"]} for t in targets])
    r = metric.compute()
    pr = r["precision"][0, :, :, 0, -1].numpy()  # (101 recall points, classes), -1 = class not present
    pr_mean = np.where(pr < 0, np.nan, pr).mean(1)
    recall = np.linspace(0, 1, 101)
    best = np.nanargmax(2 * pr_mean * recall / (pr_mean + recall + 1e-9))
    return {"P": pr_mean[best], "R": recall[best], "mAP50": r["map"].item(),
            "pr": pr, "classes": r["classes"].numpy() - 1}


def train():
    torch.manual_seed(SEED)
    out = RUNS / "frcnn"
    out.mkdir(parents=True, exist_ok=True)
    train_dl = loader(DATASET / "train", augment=True, shuffle=True)
    val_dl = loader(DATASET / "valid")

    model = build_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=LR0, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    # linear warmup, then linear decay from LR0 to LR0*LRF (same schedule as ultralytics)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: min(1, (e + 1) / WARMUP_EPOCHS) * ((1 - e / EPOCHS) * (1 - LRF) + LRF))

    history, best, best_epoch = [], -1, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for imgs, targets in train_dl:
            imgs = [im.to(DEVICE) for im in imgs]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type != "mps"):
                loss = sum(model(imgs, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()

        m = evaluate(model, val_dl)
        history.append({"epoch": epoch, "train_loss": total / len(train_dl), "precision": m["P"],
                        "recall": m["R"], "mAP50": m["mAP50"]})
        pd.DataFrame(history).to_csv(out / "results.csv", index=False)
        if m["mAP50"] > best:
            best, best_epoch = m["mAP50"], epoch
            torch.save(model.state_dict(), out / "best.pt")
        print(f"epoch {epoch}/{EPOCHS}  loss {history[-1]['train_loss']:.4f}  "
              f"P {m['P']:.3f}  R {m['R']:.3f}  mAP50 {m['mAP50']:.3f}")
        if epoch - best_epoch >= PATIENCE:
            print(f"early stopping: no improvement for {PATIENCE} epochs, best epoch {best_epoch}")
            break


def load():
    model = build_model(weights=None)
    model.load_state_dict(torch.load(RUNS / "frcnn" / "best.pt", map_location=DEVICE))
    return model.eval()
