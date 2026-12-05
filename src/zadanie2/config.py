from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
RUNS = ROOT / "runs"
NAMES = ["burr", "circular_cavity", "excess_material", "scratch"]  # order from dataset/data.yaml

# Hyperparameters shared by YOLO and Faster R-CNN (optimizer: SGD for both)
EPOCHS = 100
IMGSZ = 512
BATCH = 8
LR0 = 0.01  # initial learning rate
LRF = 0.01  # final lr = LR0 * LRF, linear decay
MOMENTUM = 0.937
WEIGHT_DECAY = 5e-4
WARMUP_EPOCHS = 3
PATIENCE = 20  # early stopping: stop after 20 epochs without improvement on val
SEED = 42


def select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
