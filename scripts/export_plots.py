from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


def load_scalars(event_file: Path) -> dict:
    ea = event_accumulator.EventAccumulator(str(event_file))
    ea.Reload()
    scalars = {}
    for tag in ea.Tags().get("scalars", []):
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        vals = [e.value for e in events]
        scalars[tag] = (steps, vals)
    return scalars


def plot_scalars(event_files: List[Path], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    merged = {}
    for f in event_files:
        scalars = load_scalars(f)
        for tag, (steps, vals) in scalars.items():
            merged.setdefault(tag, []).append((steps, vals))

    for tag, series_list in merged.items():
        plt.figure(figsize=(6, 4))
        for idx, (steps, vals) in enumerate(series_list):
            plt.plot(steps, vals, label=f"run{idx}")
        plt.title(tag)
        plt.xlabel("step")
        plt.ylabel(tag)
        if len(series_list) > 1:
            plt.legend()
        plt.tight_layout()
        out_path = output_dir / f"{tag.replace('/', '_')}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TensorBoard scalars to PNG plots.")
    parser.add_argument("--run_dir", type=str, required=True, help="Directory containing TB event files.")
    parser.add_argument("--output_dir", type=str, default="plots", help="Where to save PNGs.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    event_files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        print(f"No event files found in {run_dir}")
        return

    plot_scalars(event_files, Path(args.output_dir))


if __name__ == "__main__":
    main()
