"""Calibration, constrained blending, prior adjustment and the NONE decision."""
import warnings
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def logits(p):
    return logit(np.clip(p, 1e-5, 1 - 1e-5))


def partitions(fold, sub):
    # Second-stage models use two thirds of the same held-out base fold.
    for k in range(5):
        for j in range(3):
            yield (fold == k) & (sub != j), (fold == k) & (sub == j)
    yield fold >= 0, fold < 0


def fit_weights(x, y):
    def objective(w):
        p = expit(x @ w)
        correct = np.where(y, p, 1 - p)
        return -np.log(np.clip(correct, 1e-8, 1)).mean() + .002 * (w @ w)

    n = x.shape[1]
    result = minimize(objective, np.ones(n) / n, method="SLSQP",
                      bounds=[(0, 1)] * n,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, tol=1e-7)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def fit_scores(raw, fold, sub, target):
    """Fit Platt scaling and the verification blend using only training labels."""
    x = logits(raw)
    z = np.zeros_like(raw)
    verifier = np.zeros(len(x))
    splits = list(partitions(fold, sub))
    for tr, ev in splits:
        for j in range(x.shape[1]):
            clf = LogisticRegression(C=10, max_iter=400)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
                clf.fit(x[tr, j, None], target[tr].astype(int))
            z[ev, j] = clf.predict_proba(x[ev, j, None])[:, 1]
    lz = logits(z)
    for tr, ev in splits:
        weights = fit_weights(lz[tr], target[tr])
        verifier[ev] = expit(lz[ev] @ weights)
    primary = (.35 * z[:, 0] + .25 * z[:, 3:5].mean(axis=1)
               + .15 * z[:, 5:7].mean(axis=1) + .25 * z[:, 7:9].mean(axis=1))
    return primary, verifier, z[:, 0]


def adjust(scores, fold, vertical, target):
    """Estimate the class prior per split without using its labels."""
    out = scores.copy()
    for k in np.unique(fold):
        for v in range(4):
            group = vertical == v
            tr = group & (fold >= 0) & (fold != k)
            ev = group & (fold == k)
            prior = target[tr].mean()
            ratio = prior
            x = logits(scores[ev])
            for _ in range(30):
                ratio = expit(x + logits(ratio) - logits(prior)).mean()
            out[ev] = expit(x + .5 * (logits(ratio) - logits(prior)))
    return out


def thresholds(p, owner, forms, folds, vert, truth, cuts):
    selected = np.array([a + p[a:b].argmax() for a, b in zip(cuts[:-1], cuts[1:])])
    chats = owner[selected]
    score = np.full(len(folds), -1.)
    correct = np.zeros(len(folds), bool)
    score[chats] = p[selected]
    correct[chats] = forms[selected] == truth[chats]
    grid = np.arange(15, 76, 2) / 100
    threshold = np.zeros(len(folds))
    for k in range(6):
        for v in range(4):
            tr = (vert == v) & (folds >= 0) & (folds != k)
            ev = (vert == v) & ((folds == k) if k < 5 else (folds < 0))
            offered = score[tr, None] >= grid
            f1 = 2 * offered[correct[tr]].sum(0) / (offered.sum(0) + (truth[tr] != "NONE").sum())
            threshold[ev] = grid[gaussian_filter1d(f1, 2, mode="nearest").argmax()]
    return threshold, selected


def decide(raw, folds, sub, vert, truth, owner, target, forms, diagnostics=None):
    x, z, cpu = fit_scores(raw, folds[owner], sub[owner], target)
    main, verify = [adjust(p, folds[owner], vert[owner], target) for p in (x, z)]
    cuts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1, len(owner)]
    first, selected = thresholds(main, owner, forms, folds, vert, truth, cuts)
    second, _ = thresholds(verify, owner, forms, folds, vert, truth, cuts)
    if diagnostics is not None:
        cpu = adjust(cpu, folds[owner], vert[owner], target)
        for label, scores in [("CPU", cpu), ("Primary", main)]:
            threshold, ids = thresholds(scores, owner, forms, folds, vert, truth, cuts)
            chats = owner[ids]
            result = np.full(len(folds), "NONE", dtype="U100")
            result[chats] = np.where(scores[ids] >= threshold[chats], forms[ids], "NONE")
            diagnostics[label] = result
    answer = np.full(len(folds), "NONE", dtype="U100")
    for a, b, j in zip(cuts[:-1], cuts[1:], selected):
        i = owner[j]
        support = verify[a:b][forms[a:b] == forms[j]].max()
        if main[j] >= first[i] or support >= second[i]:
            answer[i] = forms[j]
    return answer, selected, cuts, main
