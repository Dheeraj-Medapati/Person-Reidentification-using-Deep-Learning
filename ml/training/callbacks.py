"""
Training callbacks for the ReID fine-tuning loop.

Provides lightweight callbacks that are called at the end of each training
epoch.  These are optional add-ons that do not break existing code if unused.

Usage (inside train_reid.py):
    from ml.training.callbacks import EarlyStopping, LossLogger

    early_stop = EarlyStopping(patience=3)
    logger = LossLogger()

    for epoch in range(epochs):
        ...
        logger(epoch, loss)
        if early_stop(loss):
            print("[train] Early stopping triggered")
            break
"""

from __future__ import annotations

import time
from pathlib import Path


class EarlyStopping:
    """
    Stop training when the loss has not improved for `patience` epochs.

    Args:
        patience:  Number of epochs to wait without improvement.
        min_delta: Minimum absolute reduction in loss to count as improvement.
    """

    def __init__(self, patience: int = 3, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self._best: float | None = None
        self._wait: int = 0

    def __call__(self, current_loss: float) -> bool:
        """
        Returns True  → stop training.
        Returns False → continue.
        """
        if self._best is None or current_loss < self._best - self.min_delta:
            self._best = current_loss
            self._wait = 0
            return False

        self._wait += 1
        if self._wait >= self.patience:
            return True

        return False

    @property
    def best_loss(self) -> float | None:
        return self._best


class LossLogger:
    """
    Prints loss information at the end of each epoch and optionally
    appends it to a log file.

    Args:
        log_path: Optional path to a plain-text log file.
    """

    def __init__(self, log_path: str | Path | None = None):
        self._path = Path(log_path) if log_path else None
        self._start = time.time()
        self._history: list[dict] = []

    def __call__(self, epoch: int, loss: float, **extra) -> None:
        elapsed = time.time() - self._start
        entry = {
            "epoch": epoch + 1,
            "loss": round(loss, 6),
            "elapsed_sec": round(elapsed, 1),
            **extra,
        }
        self._history.append(entry)

        parts = [f"Epoch {entry['epoch']:3d}", f"loss={entry['loss']:.6f}",
                 f"({entry['elapsed_sec']:.1f}s)"]
        if extra:
            parts += [f"{k}={v}" for k, v in extra.items()]
        print(f"[LossLogger] " + "  ".join(parts))

        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a", encoding="utf-8") as f:
                f.write("  ".join(parts) + "\n")

    @property
    def history(self) -> list[dict]:
        """All logged epoch records."""
        return list(self._history)


class ModelCheckpoint:
    """
    Saves the model weights whenever the loss improves.

    Args:
        path:      Path to save the checkpoint (.pth file).
        min_delta: Minimum improvement to trigger a save.
    """

    def __init__(self, path: str | Path, min_delta: float = 1e-5):
        import torch  # local import so the module loads without torch
        self._path = Path(path)
        self._min_delta = min_delta
        self._best: float | None = None
        self._torch = torch

    def __call__(self, model, current_loss: float) -> bool:
        """
        Saves checkpoint if loss improved.

        Returns True if a checkpoint was saved.
        """
        if self._best is None or current_loss < self._best - self._min_delta:
            self._best = current_loss
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._torch.save(model.state_dict(), str(self._path))
            print(f"[Checkpoint] Saved best model (loss={current_loss:.6f}) → {self._path}")
            return True
        return False
