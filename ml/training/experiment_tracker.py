"""
Lightweight experiment tracker for ReID fine-tuning runs.

Logs per-epoch metrics (loss, lr, etc.) to:
  - Console (always)
  - A JSONL file under  ml/logs/<experiment_name>/metrics.jsonl
  - A human-readable summary text file

No heavyweight frameworks required — pure Python / stdlib only.

Usage:
    tracker = ExperimentTracker("finetune_run_001")
    tracker.log_params({"epochs": 5, "lr": 1e-5, "batch_size": 8})
    for epoch in range(5):
        loss = train_one_epoch(...)
        tracker.log_epoch(epoch, {"loss": loss})
    tracker.finish({"final_loss": loss})
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

# ── Default log directory ───────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOGS_DIR = _PROJECT_ROOT / "ml" / "logs"


class ExperimentTracker:
    """
    Logs training hyperparameters, per-epoch metrics, and a final summary
    for a single fine-tuning run.

    Args:
        name: Human-readable experiment name (used as the subdirectory).
    """

    def __init__(self, name: str | None = None):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.name = name or f"run_{ts}"
        self.run_dir = LOGS_DIR / self.name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._metrics_path = self.run_dir / "metrics.jsonl"
        self._summary_path = self.run_dir / "summary.txt"
        self._start_time = time.time()
        self._params: dict = {}
        self._epoch_records: list[dict] = []

        print(f"[ExperimentTracker] Logging to {self.run_dir}")

    # ── Public API ───────────────────────────────────────

    def log_params(self, params: dict) -> None:
        """Record hyperparameters (called once before training)."""
        self._params = params
        params_path = self.run_dir / "params.json"
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2, default=str)
        print(f"[ExperimentTracker] Params: {params}")

    def log_epoch(self, epoch: int, metrics: dict) -> None:
        """Record metrics at the end of an epoch."""
        record = {"epoch": epoch + 1, "elapsed_sec": round(time.time() - self._start_time, 1), **metrics}
        self._epoch_records.append(record)

        # Append to JSONL
        with open(self._metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # Pretty-print to console
        parts = [f"Epoch {record['epoch']:3d}"]
        parts += [f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
                  for k, v in metrics.items()]
        parts.append(f"({record['elapsed_sec']}s)")
        print(f"[ExperimentTracker] " + "  ".join(parts))

    def finish(self, final_metrics: dict | None = None) -> None:
        """Write final summary (called after training completes)."""
        elapsed = round(time.time() - self._start_time, 1)
        summary = {
            "name": self.name,
            "started_at": datetime.fromtimestamp(self._start_time).isoformat(),
            "total_epochs": len(self._epoch_records),
            "total_sec": elapsed,
            "params": self._params,
            "final_metrics": final_metrics or {},
            "epoch_history": self._epoch_records,
        }

        with open(self._summary_path, "w", encoding="utf-8") as f:
            f.write(f"Experiment: {self.name}\n")
            f.write(f"Duration:   {elapsed}s\n")
            f.write(f"Epochs:     {len(self._epoch_records)}\n")
            f.write(f"\nParams:\n")
            for k, v in self._params.items():
                f.write(f"  {k}: {v}\n")
            if final_metrics:
                f.write(f"\nFinal metrics:\n")
                for k, v in final_metrics.items():
                    f.write(f"  {k}: {v}\n")
            if self._epoch_records:
                f.write(f"\nEpoch history:\n")
                for rec in self._epoch_records:
                    f.write(f"  {rec}\n")

        summary_json_path = self.run_dir / "summary.json"
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"[ExperimentTracker] Run complete — summary saved to {self.run_dir}")

    @property
    def epoch_records(self) -> list[dict]:
        return list(self._epoch_records)
