import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from . import frcnn
from .config import *

YOLO_RUNS = ["yolov8s_noaug", "yolov8s_aug"]
SPLITS = {"val": "valid", "test": "test"}


def plot_frcnn_pr(m, split):
    """PR curve per class + mean, like ultralytics' PR_curve.png."""
    recall = np.linspace(0, 1, 101)
    for i, c in enumerate(m["classes"]):
        plt.plot(recall, m["pr"][:, i], linewidth=1, label=NAMES[c])
    plt.plot(recall, np.where(m["pr"] < 0, np.nan, m["pr"]).mean(1), "k", linewidth=3,
             label=f"all classes mAP50={m['mAP50']:.3f}")
    plt.xlabel("Recall"), plt.ylabel("Precision"), plt.xlim(0, 1), plt.ylim(0, 1.02)
    plt.title(f"Faster R-CNN - Precision-Recall ({split})"), plt.legend(loc="lower left")
    plt.savefig(RUNS / "eval" / f"frcnn_{split}_PR_curve.png", dpi=150), plt.close()


def plot_learning_curves():
    """Faster R-CNN learning curves + validation mAP50 per epoch of all three runs.
    (YOLO's own learning curves are in runs/<run>/results.png.)"""
    f = pd.read_csv(RUNS / "frcnn" / "results.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(f["epoch"], f["train_loss"])
    ax[0].set(title="Faster R-CNN train loss", xlabel="epoch")
    for col in ["precision", "recall", "mAP50"]:
        ax[1].plot(f["epoch"], f[col], label=col)
    ax[1].set(title="Faster R-CNN validation metrics", xlabel="epoch", ylim=(0, 1)), ax[1].legend()
    fig.savefig(RUNS / "eval" / "frcnn_learning_curves.png", dpi=150), plt.close(fig)

    for run in YOLO_RUNS:
        y = pd.read_csv(RUNS / run / "results.csv")
        plt.plot(y["epoch"], y["metrics/mAP50(B)"], label=run)
    plt.plot(f["epoch"], f["mAP50"], label="frcnn")
    plt.xlabel("epoch"), plt.ylabel("validation mAP50"), plt.ylim(0, 1), plt.legend()
    plt.savefig(RUNS / "eval" / "val_mAP50_comparison.png", dpi=150), plt.close()


def run():
    (RUNS / "eval").mkdir(parents=True, exist_ok=True)
    rows = []
    for split, folder in SPLITS.items():
        for run in YOLO_RUNS:  # ultralytics saves PR_curve.png etc. to runs/eval/<run>_<split>/
            b = YOLO(RUNS / run / "weights" / "best.pt").val(
                data=str(DATASET / "data.yaml"), split=split, imgsz=IMGSZ, batch=BATCH,
                project=str(RUNS / "eval"), name=f"{run}_{split}", exist_ok=True).box
            rows.append({"model": run, "split": split, "Precision": b.mp, "Recall": b.mr, "mAP50": b.map50})

        m = frcnn.evaluate(frcnn.load(), frcnn.loader(DATASET / folder))
        plot_frcnn_pr(m, split)
        rows.append({"model": "frcnn", "split": split, "Precision": m["P"], "Recall": m["R"], "mAP50": m["mAP50"]})

    plot_learning_curves()
    table = pd.DataFrame(rows)
    table.to_csv(RUNS / "eval" / "metrics.csv", index=False)
    print(table.round(3).to_string(index=False))
