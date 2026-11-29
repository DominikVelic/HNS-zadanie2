import argparse


def main():
    parser = argparse.ArgumentParser(prog="zadanie2", description="YOLOv8 vs. Faster R-CNN on washer defects")
    parser.add_argument("command", nargs="?", default="all", choices=["yolo", "frcnn", "eval", "all"])
    cmd = parser.parse_args().command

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
