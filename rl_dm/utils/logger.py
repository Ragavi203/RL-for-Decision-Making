from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from torch.utils.tensorboard import SummaryWriter


class TensorboardLogger:
    def __init__(self, log_dir: str, run_name: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir / run_name))

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = "") -> None:
        for key, value in metrics.items():
            tag = f"{prefix}/{key}" if prefix else key
            self.writer.add_scalar(tag, value, step)

    def log_config(self, config: Dict) -> None:
        (self.log_dir / "config.json").write_text(json.dumps(config, indent=2))

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()
