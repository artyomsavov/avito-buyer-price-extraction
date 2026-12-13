"""Run from the root with python -m src.inference."""
import argparse
import csv
import hashlib
import io
import re
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .preprocessing import prepare, price_forms, context, VERTICALS
from .ensemble import decide
from .postprocess import norm, refine, fix


def evaluate(y, truth, vert, mask):
    result = {}
    for v, name in enumerate(VERTICALS):
        a, b = truth[mask & (vert == v)], y[mask & (vert == v)]
        result[name] = 2 * sum((a == b) & (a != "NONE")) / (sum(a != "NONE") + sum(b != "NONE"))
    result["Macro-F1"] = np.mean(list(result.values()))
    return {k: round(float(x), 6) for k, x in result.items()}


def export(rows, y, test, output):
    result = []
    for i in np.flatnonzero(test):
        value = y[i]
        if not value or (value != "NONE" and not any(value in s for s in rows[i]["b"])):
            raise ValueError(f"Invalid prediction at row {i}")
        result.append((rows[i]["chat_id"], str(value)))
    assert len(result) == len(set(k for k, _ in result)) == 3349
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(["chat_id", "target_price"])
    writer.writerows(result)
    raw = buf.getvalue().encode("utf-8")
    Path(output).write_bytes(raw)
    validate_csv(rows, test, output, y)


REFERENCE = "7d8c9142ff62ae6c666410394e34c2a5ec3f208d78acef2afec0400d38fdd234"


def validate_csv(rows, test, output, predictions=None):
    raw = Path(output).read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""))
    assert next(reader) == ["chat_id", "target_price"]
    expected = {rows[i]["chat_id"]: i for i in np.flatnonzero(test)}
    seen = set()
    for chat_id, price in reader:
        assert chat_id in expected and chat_id not in seen and price.strip()
        i = expected[chat_id]
        assert price == "NONE" or any(price in text for text in rows[i]["b"])
        if predictions is not None:
            assert price == predictions[i]
        seen.add(chat_id)
    assert seen == set(expected) and len(seen) == 3349
    digest = hashlib.sha256(raw).hexdigest()
    print(output, len(seen), digest, "matches submission:", digest == REFERENCE)
    return digest


def postprocess(rows, spans, forms, vert, owner, y, selected, cuts, main):
    y = y.copy()
    ctx = context(rows, spans)
    for a, b, j in zip(cuts[:-1], cuts[1:], selected):
        i = owner[j]
        if VERTICALS[vert[i]] == "Services":
            confirmed = re.search(r"\b(запишите|записывайте|подтверждаю|забронируйте|записываюсь)\b",
                                  norm(" ".join(rows[i]["b"])))
            y[i], _ = refine(confirmed, forms, ctx, j, a, b, y[i], main[j])
    final = np.array([fix(r["b"], str(price)) for r, price in zip(rows, y)])
    return final


def run(data="data", scores="artifacts/scores.npz", output="answer.csv"):
    rows, folds, sub, vert, truth, spans, owner, target = prepare(data)
    forms = price_forms(rows, spans, folds, truth)
    with np.load(scores, allow_pickle=False) as cache:
        raw = cache["scores"]
    assert raw.shape == (len(forms), 13) and np.isfinite(raw).all()
    with threadpool_limits(limits=1):
        y, selected, cuts, main = decide(raw, folds, sub, vert, truth, owner, target, forms)
    final = postprocess(rows, spans, forms, vert, owner, y, selected, cuts, main)
    metrics = {}
    for label, mask in [("OOF", folds >= 0), ("Validation", folds == -1)]:
        metrics[label] = evaluate(final, truth, vert, mask)
        print(label, metrics[label])
    export(rows, final, folds == -2, output)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--scores", default="artifacts/scores.npz")
    parser.add_argument("--output", default="answer.csv")
    run(**vars(parser.parse_args()))
