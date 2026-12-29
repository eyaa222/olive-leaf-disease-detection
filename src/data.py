"""Download, clean, split and load the olive leaf images."""
import hashlib
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import RAW_DIR, ROOT, SEED, SPLIT_FILE

KAGGLE_DATASET = "habibulbasher01644/olive-leaf-image-dataset"
MANUAL_ZIP = ROOT / "data" / "archive.zip"   # optional: the zip downloaded by hand from Kaggle

# folder in the dataset -> label (0 = Healthy, 1 = Aculus olearius, 2 = Peacock spot)
FOLDERS = {
    "train/Healthy": 0,
    "train/aculus_olearius": 1,
    "train/olive_peacock_spot": 2,
    "test/Healthy": 0,
    "test/aculus_olearius": 1,
    "test/olive_peacock_spot": 2,
}


def download_dataset():
    """Get the images from Kaggle and put them in data/raw/train and data/raw/test."""
    if all((RAW_DIR / f).exists() for f in FOLDERS):
        print("Dataset already here: data/raw")
        return
    if MANUAL_ZIP.exists():                 # way 1: archive.zip downloaded by hand
        print("Extracting data/archive.zip")
        temp = ROOT / "data" / "temp"
        with zipfile.ZipFile(MANUAL_ZIP) as z:
            z.extractall(temp)
        shutil.copytree(temp / "dataset", RAW_DIR, dirs_exist_ok=True)
        shutil.rmtree(temp)
    else:                                   # way 2: automatic download
        import kagglehub
        path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        shutil.copytree(path / "dataset", RAW_DIR, dirs_exist_ok=True)
    print("Dataset ready: data/raw")


def list_images():
    """One row per image: path, label, md5 (to find identical images)."""
    rows = []
    for folder, label in FOLDERS.items():
        for p in sorted((RAW_DIR / folder).iterdir()):
            pixels = cv2.imread(str(p))
            rows.append({
                "path": f"{folder}/{p.name}",
                "label": label,
                "original_split": "test" if folder.startswith("test") else "train",
                "md5": hashlib.md5(pixels.tobytes()).hexdigest(),
            })
    return pd.DataFrame(rows)


def add_leaf_groups(df, max_gap=20, block=10):
    """Put the photos that probably show the SAME leaf in the same group.

    The authors photographed each leaf several times in a row.
    - phone photos (IMG_date_time): a new group starts after a pause > max_gap seconds
    - numbered photos (B-101, A33, 57...): blocks of `block` consecutive numbers
    """
    df = df.copy()
    names = df["path"].str.split("/").str[-1]
    groups = pd.Series(index=df.index, dtype=object)

    times = {}
    for i, name in names.items():
        m = re.match(r"IMG_(\d{8})_(\d{6})", name)
        if m:
            times[i] = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S")
        else:
            prefix, number = re.match(r"([A-Za-z_-]*)(\d+)", name).groups()
            groups[i] = f"{prefix.upper()}{int(number) // block}"

    previous, g = None, 0
    for i in sorted(times, key=times.get):
        if previous is not None and (times[i] - previous).total_seconds() > max_gap:
            g += 1
        groups[i] = f"IMG{g}"
        previous = times[i]
    df["group"] = groups
    return df


def make_splits():
    """Clean the data and create a 70 / 15 / 15 split without leakage."""
    df = add_leaf_groups(list_images())
    n = len(df)
    df = df.drop_duplicates("md5").reset_index(drop=True)
    print(f"{n} images, {n - len(df)} exact copies removed -> {len(df)} images")

    # 20 folds of 5% : 3 for test, 3 for validation, 14 for training
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    df["split"] = "train"
    for k, (_, idx) in enumerate(folds.split(df, df["label"], df["group"])):
        if k < 3:
            df.loc[idx, "split"] = "test"
        elif k < 6:
            df.loc[idx, "split"] = "val"

    # safety check: a group must never be in two splits
    assert df.groupby("group")["split"].nunique().max() == 1
    df.drop(columns="md5").to_csv(SPLIT_FILE, index=False)
    return df


def load_images(df, size):
    """Read the images of a table -> X (n, size, size, 3) in RGB 0-255, y (n,)."""
    X = np.empty((len(df), size, size, 3), dtype="uint8")
    for i, path in enumerate(df["path"]):
        img = cv2.imread(str(RAW_DIR / path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        X[i] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return X, df["label"].to_numpy()


def load_split(name, size):
    """name = 'train', 'val' or 'test'."""
    df = pd.read_csv(SPLIT_FILE)
    return load_images(df[df["split"] == name], size)
