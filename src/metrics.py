import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score, precision_score, recall_score


def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def eer(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def best_f1_threshold(y, s):
    ths = np.unique(np.round(s, 4))
    if len(ths) > 200:
        ths = np.quantile(s, np.linspace(0.01, 0.99, 199))
    best, bt = -1, 0.5
    for t in ths:
        f = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f > best:
            best, bt = f, float(t)
    return bt


def clip_metrics(y, s, thr):
    y, s = np.asarray(y).astype(int), np.asarray(s)
    p = (s >= thr).astype(int)
    return dict(AUC=safe_auc(y, s), EER=eer(y, s), ACC=float(accuracy_score(y, p)),
                F1=float(f1_score(y, p, zero_division=0)), Precision=float(precision_score(y, p, zero_division=0)),
                Recall=float(recall_score(y, p, zero_division=0)), threshold=float(thr))


# ----------------------------------------------------------------------------- temporal localisation
def segments(binary):
    b = np.concatenate([[0], np.asarray(binary).astype(np.int8), [0]])
    d = np.diff(b)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))  # [start, end)


def proposals(prob, thrs=(0.3, 0.5, 0.7)):
    props = []
    for t in thrs:
        for s, e in segments(prob >= t):
            props.append((s, e, float(prob[s:e].mean())))
    # de-duplicate identical segments, keep max score
    best = {}
    for s, e, sc in props:
        best[(s, e)] = max(sc, best.get((s, e), 0))
    return [(s, e, sc) for (s, e), sc in best.items()]


def tiou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def average_precision(all_props, all_gts, iou_thr):
    """all_props: list (per clip) of (s,e,score); all_gts: list (per clip) of (s,e)."""
    flat = [(sc, ci, (s, e)) for ci, ps in enumerate(all_props) for s, e, sc in ps]
    flat.sort(key=lambda x: -x[0])
    n_gt = sum(len(g) for g in all_gts)
    if n_gt == 0:
        return float("nan")
    used = [np.zeros(len(g), bool) for g in all_gts]
    tp, fp = [], []
    for sc, ci, seg in flat:
        gts = all_gts[ci]
        best, bj = 0, -1
        for j, g in enumerate(gts):
            o = tiou(seg, g)
            if o > best and not used[ci][j]:
                best, bj = o, j
        if best >= iou_thr:
            used[ci][bj] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    # VOC-style all-point interpolation
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def average_recall(all_props, all_gts, k=100, thrs=np.linspace(0.5, 0.95, 10)):
    recs = []
    for t in thrs:
        hit, n = 0, 0
        for ps, gts in zip(all_props, all_gts):
            top = sorted(ps, key=lambda x: -x[2])[:k]
            for g in gts:
                n += 1
                hit += any(tiou((s, e), g) >= t for s, e, _ in top)
        recs.append(hit / max(n, 1))
    return float(np.mean(recs))


def boundary_f1(all_props, all_gts, tol=2, score_thr=0.5):
    tp = fp = fn = 0
    for ps, gts in zip(all_props, all_gts):
        pb = sorted({b for s, e, sc in ps if sc >= score_thr for b in (s, e)})
        gb = sorted({b for s, e in gts for b in (s, e)})
        used = set()
        for b in pb:
            m = [j for j, g in enumerate(gb) if abs(g - b) <= tol and j not in used]
            if m:
                used.add(m[0]); tp += 1
            else:
                fp += 1
        fn += len(gb) - len(used)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return float(2 * p * r / max(p + r, 1e-9))


def localisation_metrics(P, Y):
    """P: (N,T) fused manipulation probabilities, Y: (N,T) frame labels."""
    P, Y = np.asarray(P), np.asarray(Y).astype(int)
    props = [proposals(p) for p in P]
    gts = [segments(y) for y in Y]
    return dict(
        frame_AUC=safe_auc(Y.ravel(), P.ravel()),
        frame_F1=float(f1_score(Y.ravel(), (P.ravel() >= 0.5).astype(int), zero_division=0)),
        AP50=average_precision(props, gts, 0.5), AP70=average_precision(props, gts, 0.7),
        AP75=average_precision(props, gts, 0.75),
        AR100=average_recall(props, gts, 100), Boundary_F1=boundary_f1(props, gts))
