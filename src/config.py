"""All the settings of the project in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # images (not pushed to GitHub)
SPLIT_FILE = ROOT / "data" / "splits.csv"  # which image goes to train / val / test
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RESULTS_FILE = ROOT / "reports" / "results.csv"

SEED = 42
CLASSES = ["Healthy", "Aculus olearius", "Peacock spot"]   # label 0, 1, 2

ANN_SIZE = 64     # 64 x 64 x 3 = 12288 inputs for the ANN
CNN_SIZE = 128    # image size for our CNN
TL_SIZE = 160     # image size for MobileNetV2
BATCH_SIZE = 32
