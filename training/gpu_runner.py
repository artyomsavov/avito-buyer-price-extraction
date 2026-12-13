"""Schedule two model variants per fold and checkpoint predictions atomically."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile


def launch(script, output, folder, read, prepare, repo, batch_size):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for fine-tuning")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = devices.split(",") if devices else [str(i) for i in range(torch.cuda.device_count())]
    started = time.monotonic()
    fingerprint = hashlib.sha256(script.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    log = dict(script=fingerprint, torch=str(torch.__version__), models={}, done=[])
    files = {}
    if output.exists():
        with ZipFile(output) as archive:
            log = json.loads(archive.read("manifest.json"))
            if log["script"] != fingerprint or log["torch"] != str(torch.__version__):
                raise ValueError(f"Different training version. Move {output} aside.")
            files = {n: archive.read(n) for n in archive.namelist() if n.endswith(".npz")}
    if len(log["done"]) == 10:
        return

    folder.mkdir(exist_ok=True, parents=True)
    revision = prepare(repo, folder, *read())
    model = dict(repo=repo, revision=revision)
    if log["models"].get("base", model) != model:
        raise ValueError("Checkpoint uses a different model")
    log["models"]["base"] = model

    def start(variant, fold, size):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[variant % len(devices)])
        args = [sys.executable, str(script), str(folder), str(variant), str(fold), str(size)]
        return subprocess.Popen(args, env=env)

    def save(variant, fold):
        for epoch in range(1, 4):
            name = f"v{variant}_f{fold}_e{epoch}.npz"
            files["base/" + name] = (folder / name).read_bytes()
        log["done"].append(f"base_{variant}_{fold}")
        log["elapsed_this_run"] = round(time.monotonic() - started)
        tmp = output.with_suffix(".tmp")
        with ZipFile(tmp, "w") as archive:
            archive.writestr("manifest.json", json.dumps(log, indent=2))
            for name, blob in files.items():
                archive.writestr(name, blob)
        tmp.replace(output)
        print(output, len(log["done"]), "/ 10", flush=True)

    for k in range(5):
        pending = [v for v in (0, 1) if f"base_{v}_{k}" not in log["done"]]
        jobs = {v: start(v, k, batch_size) for v in pending} if len(devices) >= 2 else {}
        failed = []
        for v in pending:
            job = jobs.get(v) or start(v, k, batch_size)
            if job.wait() != 0 and start(v, k, batch_size // 2).wait() != 0:
                failed.append(v)
            else:
                save(v, k)
        if failed:
            raise RuntimeError(f"Fold {k}, variants {failed} failed. Check log and resume.")
