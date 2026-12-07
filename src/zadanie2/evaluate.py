from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from . import frcnn
from .config import *

YOLO_RUNS = ["yolov8s_noaug", "yolov8s_aug"]
SPLITS = {"val": "valid", "test": "test"}


def plot_frcnn_pr(m, split, output):
    """PR curve per class + mean, like ultralytics' PR_curve.png."""
    recall = np.linspace(0, 1, 101)
    for i, c in enumerate(m["classes"]):
        plt.plot(recall, m["pr"][:, i], linewidth=1, label=NAMES[c])
    plt.plot(recall, np.where(m["pr"] < 0, np.nan, m["pr"]).mean(1), "k", linewidth=3,
             label=f"all classes mAP50={m['mAP50']:.3f}")
    plt.xlabel("Recall"), plt.ylabel("Precision"), plt.xlim(0, 1), plt.ylim(0, 1.02)
    plt.title(f"Faster R-CNN - Precision-Recall ({split})"), plt.legend(loc="lower left")
    plt.savefig(output / f"frcnn_{split}_PR_curve.png", dpi=150), plt.close()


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


def evaluate_split(data_yaml, folder, split, output, dataset_split):
    rows = []
    device = select_device()
    for i, run in enumerate(YOLO_RUNS):
        print(f"Run {i}: {run}")
        b = YOLO(RUNS / run / "weights" / "best.pt").val(
            data=str(data_yaml), split=dataset_split, imgsz=IMGSZ, batch=BATCH, device=device,
            project=str(output), name=f"{run}_{split}", exist_ok=True, rect=False).box
        rows.append({"model": run, "split": split, "Precision": b.mp, "Recall": b.mr, "mAP50": b.map50})

    m = frcnn.evaluate(frcnn.load(), frcnn.loader(folder))
    plot_frcnn_pr(m, split, output)
    rows.append({"model": "frcnn", "split": split, "Precision": m["P"], "Recall": m["R"], "mAP50": m["mAP50"]})
    return rows


def save_metrics(rows, output):
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics.csv", index=False)
    print(table.round(3).to_string(index=False))


def run():
    output = RUNS / "eval"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, folder in SPLITS.items():
        rows.extend(evaluate_split(DATASET / "data.yaml", DATASET / folder, split, output, split))
    plot_learning_curves()
    save_metrics(rows, output)


def run_custom(folder):
    images = frcnn.WasherDataset(folder).images
    if not images:
        raise SystemExit(f"No JPG, JPEG, or PNG images found in {folder / 'images'}")
    for image in images:
        label = folder / "labels" / f"{image.stem}.txt"
        if not label.is_file():
            raise SystemExit(f"Missing annotation for {image.name}: {label}")

    checkpoints = [RUNS / run / "weights" / "best.pt" for run in YOLO_RUNS]
    checkpoints.append(RUNS / "frcnn" / "best.pt")
    missing = [str(path) for path in checkpoints if not path.is_file()]
    if missing:
        raise SystemExit("Missing trained checkpoints:\n" + "\n".join(missing))

    # Ultralytics requires train and val entries when validating the dataset YAML.
    # Only the test split is evaluated here.
    config = {"path": str(folder), "train": "images", "val": "images", "test": "images", "names": NAMES}
    output = RUNS / "eval_custom"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp_dir:
        data_yaml = Path(temp_dir) / "data.yaml"
        data_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")
        rows = evaluate_split(data_yaml, folder, "custom", output, "test")
    save_metrics(rows, output)
