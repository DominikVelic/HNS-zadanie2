import argparse


def main():
    parser = argparse.ArgumentParser(prog="zadanie2", description="YOLOv8 vs. Faster R-CNN on washer defects")
    parser.add_argument("command", nargs="?", default="all",
                        choices=["yolo", "frcnn", "eval", "eval-custom", "all"])
    cmd = parser.parse_args().command

    if cmd in ("yolo", "all"):
        from . import yolo
        print("----------------------------------------------------- STARTING YOLO TRAINING WITH NO AUGMENTATION -----------------------------------------------------")
        yolo.train(augment=False)
        print("----------------------------------------------------- STARTING YOLO TRAINING WITH AUGMENTATION -----------------------------------------------------")
        yolo.train(augment=True)

    if cmd in ("frcnn", "all"):
        from . import frcnn

        print("----------------------------------------------------- STARTING FRCNN TRAINING -----------------------------------------------------")
        frcnn.train()
    if cmd in ("eval", "all"):
        from . import evaluate

        print("----------------------------------------------------- STARTING EVALUATION -----------------------------------------------------")
        evaluate.run()

    if cmd in ("eval-custom", "all"):
        from .config import DATASET

        folder = DATASET / "custom"
        if any(not (folder / name).is_dir() for name in ("images", "labels")):
            parser.error("dataset/custom must contain images/ and labels/ directories")
        from . import evaluate

        print("----------------------------------------------------- STARTING CUSTOM IMAGES EVALUATION -----------------------------------------------------")
        evaluate.run_custom(folder)
