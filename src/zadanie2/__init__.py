import argparse


def main():
    parser = argparse.ArgumentParser(prog="zadanie2", description="YOLOv8 vs. Faster R-CNN on washer defects")
    parser.add_argument("command", nargs="?", default="all",
                        choices=["yolo", "frcnn", "eval", "eval-custom", "all"])
    cmd = parser.parse_args().command

    if cmd == "eval-custom":
        from .config import DATASET

        folder = DATASET / "custom"
        if any(not (folder / name).is_dir() for name in ("images", "labels")):
            parser.error("dataset/custom must contain images/ and labels/ directories")
        from . import evaluate

        evaluate.run_custom(folder)

    if cmd in ("yolo", "all"):
        from . import yolo

        yolo.train(augment=False)
        yolo.train(augment=True)
    if cmd in ("frcnn", "all"):
        from . import frcnn

        frcnn.train()
    if cmd in ("eval", "all"):
        from . import evaluate

        evaluate.run()
