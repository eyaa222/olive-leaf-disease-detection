"""Metrics, plots and the results table: identical for every model."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .config import CLASSES, FIG_DIR, RESULTS_FILE, ROOT, SEED, SPLIT_FILE

PRED_DIR = ROOT / "reports" / "predictions"


def plot_history(history, title, filename=None):
    """Learning curves: loss and accuracy, train vs validation."""
    h = history if isinstance(history, dict) else history.history
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, key in zip(ax, ["loss", "accuracy"]):
        epochs = range(1, len(h[key]) + 1)
        a.plot(epochs, h[key], label="Train")
        a.plot(epochs, h["val_" + key], label="Validation")
        a.set_title(f"{title} - {key}"); a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
    plt.tight_layout()
    if filename:
        fig.savefig(FIG_DIR / filename, dpi=150)
    plt.show()


def plot_confusion(y, y_pred, title, filename=None):
    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(3), CLASSES, rotation=20); ax.set_yticks(range(3), CLASSES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.tight_layout()
    if filename:
        fig.savefig(FIG_DIR / filename, dpi=150)
    plt.show()


def f1_interval(y, y_pred, groups, n=1000):
    """95% interval of the macro F1 by bootstrap (we draw groups of photos, not single photos)."""
    rng = np.random.default_rng(SEED)
    index = [np.where(groups == g)[0] for g in np.unique(groups)]
    scores = []
    for _ in range(n):
        idx = np.concatenate([index[k] for k in rng.integers(0, len(index), len(index))])
        scores.append(f1_score(y[idx], y_pred[idx], average="macro"))
    return np.percentile(scores, [2.5, 97.5])


def evaluate(model, name, val, test, seconds, history=None, slug=None):
    """Predict, print the report, plot the confusion matrix and save one line of results."""
    slug = slug or name.lower().replace(" ", "_")
    p_val = model.predict(val[0], verbose=0)
    p_test = model.predict(test[0], verbose=0)
    y, y_pred = test[1], p_test.argmax(axis=1)

    split = pd.read_csv(SPLIT_FILE)
    low, high = f1_interval(y, y_pred, split.loc[split["split"] == "test", "group"].to_numpy())
    row = {
        "model": name,
        "parameters": model.count_params(),
        "train_minutes": round(seconds / 60, 1),
        "val_accuracy": accuracy_score(val[1], p_val.argmax(axis=1)),
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y, y_pred, average="macro"),
        "f1": f1_score(y, y_pred, average="macro"),
        "f1_low": low, "f1_high": high,
        "roc_auc": roc_auc_score(y, p_test, multi_class="ovr", average="macro"),
    }
    print(classification_report(y, y_pred, target_names=CLASSES, digits=3, zero_division=0))
    plot_confusion(y, y_pred, f"Confusion matrix - {name}", f"cm_{slug}.png")
    if history is not None:
        plot_history(history, name, f"curves_{slug}.png")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(PRED_DIR / f"{slug}.npz", p_val=p_val, p_test=p_test)
    table = pd.read_csv(RESULTS_FILE) if RESULTS_FILE.exists() else pd.DataFrame()
    if len(table):
        table = table[table["model"] != name]
    pd.concat([table, pd.DataFrame([row])]).to_csv(RESULTS_FILE, index=False)
    return row
