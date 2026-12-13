"""Train from competition CSV files, or replay the submitted run explicitly."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.inference import REFERENCE, run

CACHE = Path("artifacts/scores.npz")
FRESH = Path("runs/scores.npz")
CACHE_SHA = "a14f109bf77373d581410c76381d41e86b624b8caee3e7c0485d082fc85e7d91"


def train(resume=False):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training needs CUDA. For CPU replay use python reproduce.py --replay")
    if os.getenv("AVITO_INPUT") or os.getenv("AVITO_OUTPUT"):
        raise ValueError("Unset AVITO_INPUT and AVITO_OUTPUT for the local pipeline")
    if not resume and any(Path("runs").glob("avito_gpu*.zip")):
        raise FileExistsError("Move previous runs/ aside for a fresh run or pass --resume")
    Path("runs").mkdir(exist_ok=True)
    for module in ("train_cpu", "gpu003", "gpu004", "gpu005", "gpu006", "collect"):
        start = time.monotonic()
        print(f"Starting {module}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "training." + module],
                       env=dict(os.environ, PYTHONHASHSEED="42", USE_TF="0", USE_FLAX="0"),
                       check=True)
        print(f"{module} completed in {time.monotonic() - start:.1f}s", flush=True)
    return FRESH


def scores_for(mode):
    if mode == "replay":
        if hashlib.sha256(CACHE.read_bytes()).hexdigest() != CACHE_SHA:
            raise ValueError("Reference score archive changed")
        return CACHE
    if mode in ("full", "resume"):
        return train(resume=mode == "resume")
    raise ValueError(mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true", help="use archived scores on CPU")
    modes.add_argument("--resume", action="store_true", help="restart CPU, reuse completed GPU folds")
    args = parser.parse_args()
    mode = "replay" if args.replay else "resume" if args.resume else "full"
    scores = scores_for(mode)
    metrics = run(scores=scores)
    digest = hashlib.sha256(Path("answer.csv").read_bytes()).hexdigest()
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{mode}.json").write_text(json.dumps(
        dict(mode=mode, scores=str(scores), sha256=digest, metrics=metrics), indent=2
    ), encoding="utf-8")
    if args.replay and digest != REFERENCE:
        raise RuntimeError("Output differs from the submitted file. Check dependencies.")
