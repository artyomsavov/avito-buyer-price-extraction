"""Rebuild the 13 numeric channels from CPU and GPU training outputs."""
import argparse
import io
from pathlib import Path
import zipfile

import numpy as np

from src.preprocessing import prepare


def collect(run_dir, folds, cpu_file):
    channels = [np.load(cpu_file, allow_pickle=False)]
    for version in (3, 4, 5, 6):
        fields = {5: ("p", "shortp"), 6: ("p", "masked")}.get(version, ("p",))
        with zipfile.ZipFile(run_dir / f"avito_gpu{version:03d}.zip") as archive:
            for field in fields:
                for variant in (0, 1):
                    epochs = []
                    for epoch in (2, 3):
                        scores = np.zeros(len(folds))
                        for k in range(5):
                            path = f"base/v{variant}_f{k}_e{epoch}.npz"
                            with np.load(io.BytesIO(archive.read(path)), allow_pickle=False) as a:
                                idx = a["idx"]
                                assert np.array_equal(idx, np.flatnonzero((folds < 0) | (folds == k)))
                                scores[idx] += a[field] * np.where(folds[idx] < 0, .2, 1.)
                        epochs.append(scores)
                    channels.append(np.mean(epochs, axis=0))
    scores = np.column_stack(channels)
    assert scores.shape == (39592, 13) and np.isfinite(scores).all()
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--cpu", type=Path, default=Path("runs/cpu2/rel_svm05_lr0.1.npy"))
    parser.add_argument("--output", default="runs/scores.npz")
    args = parser.parse_args()
    _, folds, _, _, _, _, owner, _ = prepare("data")
    scores = collect(args.runs, folds[owner], args.cpu)
    np.savez_compressed(args.output, scores=scores)
    print("Saved", args.output, scores.shape)
