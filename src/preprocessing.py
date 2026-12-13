"""Read the competition files and keep candidate offsets in the original text."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import re
import zipfile

import numpy as np

from .extractor import rich

VERTICALS = ("Goods", "Realty", "Services", "Transport")
HASHES = {
    "train": "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70",
    "val": "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6",
    "test": "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
}


def load(path):
    path = Path(path)
    if path.is_dir() and not (path / "train.csv").exists():
        archives = list(path.glob("*.zip"))
        if len(archives) != 1:
            raise ValueError("Put the original ZIP or the three CSV files in data/")
        path = archives[0]
    splits = {}
    for split, expected in HASHES.items():
        name = split + ".csv"
        if path.is_dir():
            raw = (path / name).read_bytes()
        else:
            with zipfile.ZipFile(path) as archive:
                raw = archive.read(name)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{name} differs from the original release. Check file order and encoding.")
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
        for row in rows:
            row["m"] = json.loads(row.pop("payload"))
            row["b"] = [t["text"] for t in row["m"] if not t["side"]]
        splits[split] = rows
    return splits


def key(row):
    return tuple((m["side"], m["text"]) for m in row["m"])


def group_hash(obj, n):
    raw = json.dumps(obj, ensure_ascii=False).encode()
    return int(hashlib.sha256(raw).hexdigest(), 16) % n


def prepare(path):
    data = load(path)
    blocked = set(map(key, data["val"]))
    groups = defaultdict(list)
    for row in data["train"]:
        groups[key(row)].append(row)
    train = [g[0] for k, g in groups.items() if k not in blocked
             and len({(r["vertical"], r["target"]) for r in g}) == 1]
    rows = train + data["val"] + data["test"]
    buyer_keys = [tuple(" ".join(t.casefold().split()) for t in r["b"]) for r in rows]
    folds = np.array([group_hash([42, k], 5) for k in buyer_keys[:len(train)]] +
                     [-1] * len(data["val"]) + [-2] * len(data["test"]))
    sub = np.array([group_hash(k, 3) for k in buyer_keys])
    vert = np.array([VERTICALS.index(r["vertical"]) for r in rows])
    truth = np.array([r.get("target", "") for r in rows])
    spans = [(i, *c) for i, r in enumerate(rows) for c in rich(r)]
    owner = np.array([c[0] for c in spans])
    target = np.array([c[-1] for c in spans]) == truth[owner]
    assert (len(train), len(rows), len(spans)) == (19859, 26829, 39592)
    return rows, folds, sub, vert, truth, spans, owner, target


def price_forms(rows, spans, folds, truth):
    """Learn whether the final period belongs to an abbreviation, excluding held-out labels."""
    forms = np.array([c[-1] for c in spans], dtype="U100")
    variants = []
    for j, (i, turn, _, end, s) in enumerate(spans):
        if rows[i]["m"][turn]["text"][end:end+1] == ".":
            fmt = re.sub(r"\d+", "n", s.casefold()).replace(" ", "").replace("\xa0", "")
            variants.append((j, i, s, fmt))
    for k in range(6):
        counts = Counter()
        for j, i, s, fmt in variants:
            if folds[i] >= 0 and folds[i] != k and truth[i] in (s, s + "."):
                counts[fmt, truth[i] == s + "."] += 1
        for j, i, s, fmt in variants:
            if (folds[i] == k if k < 5 else folds[i] < 0):
                if counts[fmt, True] >= 3 and counts[fmt, True] > counts[fmt, False] + 1:
                    forms[j] = s + "."
    return forms


def context(rows, spans):
    result = []
    for i, j, a, b, s in spans:
        m = rows[i]["m"]
        def render(part):
            return " ".join(("Продавец" if t["side"] else "Покупатель") + ": " +
                            t["text"].replace("[MASK]", " ") for t in part)
        left = render(m[max(0, j-5):j])[-720:] + " Покупатель: " + m[j]["text"][:a]
        right = m[j]["text"][b:] + " " + render(m[j+1:j+6])[:720]
        result.append((i, left[-850:].replace("[MASK]", " "), s, right[:850].replace("[MASK]", " ")))
    return result
