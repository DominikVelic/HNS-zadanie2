from ultralytics import YOLO
import albumentations as alb

from .config import *

NO_AUG = dict(
    hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0, scale=0, shear=0, perspective=0,
    flipud=0, fliplr=0, mosaic=0, mixup=0, cutmix=0, copy_paste=0, erasing=0, augmentations=[], auto_augment=None
)
# Washers are round, so vertical flips and rotations keep the labels valid.
AUG = dict(
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=15, translate=0.1, scale=0.5,
    flipud=0.5, fliplr=0.5, mosaic=1.0, mixup=0.1, erasing=0.0, augmentations=[alb.Blur(blur_limit=7, p=0.5)]
)


def train(augment: bool):
    device = select_device()
    YOLO("yolov8s.pt").train(
        data=str(DATASET / "data.yaml"),
        device=device, deterministic=device.type != "mps",
        epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, optimizer="SGD", lr0=LR0, lrf=LRF,
        momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, warmup_epochs=WARMUP_EPOCHS, patience=PATIENCE, seed=SEED,
        project=str(RUNS), name="yolov8s_aug" if augment else "yolov8s_noaug", exist_ok=True,
        **(AUG if augment else NO_AUG),
    )
