"""Dialogue-level diagnostics. Only aggregate counts leave this module."""
import numpy as np
from .preprocessing import VERTICALS


def coverage(forms, owner, truth):
    hit = np.zeros(len(truth), dtype=bool)
    hit[owner[forms == truth[owner]]] = True
    return hit


def error_table(rows, vert, truth, mask, owner, forms, selected, final):
    top = np.full(len(rows), "NONE", dtype=forms.dtype)
    top[owner[selected]] = forms[selected]
    hit = coverage(forms, owner, truth)
    available = np.array([any(t in m for m in r["b"]) for r, t in zip(rows, truth)])
    table = []
    for k, name in enumerate(VERTICALS):
        group = mask & (vert == k)
        wrong = group & (truth != final)
        positive = group & (truth != "NONE")
        ef = wrong & positive
        counts = {
            "unavailable": int(sum(ef & ~available)),
            "extraction": int(sum(ef & available & ~hit)),
            "ranking": int(sum(ef & available & hit & (top != truth))),
            "dropped": int(sum(ef & available & hit & (top == truth))),
            "false_offer": int(sum(wrong & ~positive)),
        }
        assert sum(counts.values()) == wrong.sum()
        t, h = int(positive.sum()), int(sum(positive & hit))
        table.append(dict(vertical=name, positives=t, found=h, recall=round(h / t, 4),
                          oracle=round(2 * h / (t + h), 4), errors=int(wrong.sum()), **counts))
    return table
