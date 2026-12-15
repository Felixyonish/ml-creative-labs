"""Метрики очереди проверки для проекта AML GNN + XAI (ЛР 7).

Этот же файл считает метрики baseline и всех следующих моделей (ЛР 8-9), поэтому числа сравнимы.
Метки: 1 незаконная, 0 законная. Транзакции без метки сюда не передаются: они не считаются законными.
Очередь строится по убыванию оценки, при равных оценках по возрастанию номера транзакции.
"""
import numpy as np
from scipy.stats import rankdata


def check_inputs(y, scores, ids=None):
    """Проверяет метки, оценки и номера транзакций, возвращает их как массивы numpy."""
    y = np.asarray(y)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape:
        raise ValueError("метки и оценки должны быть одномерными массивами одной длины")
    if len(y) == 0:
        raise ValueError("пустая выборка: метрика не определена")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("метки должны быть 0 или 1: транзакции без метки в метрики не входят")
    if not np.isfinite(s).all():
        raise ValueError("в оценках есть NaN или бесконечность")
    if ids is not None:
        ids = np.asarray(ids)
        if ids.shape != y.shape:
            raise ValueError("номеров транзакций должно быть столько же, сколько меток")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("номера транзакций повторяются: порядок при равных оценках не определен")
    return y.astype(np.int64), s, ids


def need_both_classes(y):
    positives = int(np.sum(y))
    if positives == 0 or positives == len(y):
        raise ValueError("нужны оба класса: без незаконных или без законных транзакций метрика не определена")


def queue_order(scores, ids):
    """Порядок очереди: по убыванию оценки, при равных оценках по возрастанию номера транзакции."""
    return np.lexsort((np.asarray(ids), -np.asarray(scores, dtype=np.float64)))


def _thresholds(y, s):
    """Пороги по убыванию: каждая группа равных оценок дает один порог. Возвращает число найденных и отмеченных."""
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    last = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]   # последний элемент каждой группы равных оценок
    found = np.cumsum(ys)[last]
    flagged = last + 1
    return found, flagged, ss[last]


def average_precision(y, scores):
    """PR-AUC как средняя точность: сумма (R_n-R_(n-1))*P_n по порогам, как average_precision_score в scikit-learn."""
    y, s, _ = check_inputs(y, scores)
    need_both_classes(y)
    found, flagged, _ = _thresholds(y, s)
    precision = found / flagged
    recall = found / found[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y, scores):
    """Площадь под ROC-кривой через ранги (статистика Манна-Уитни), равные оценки получают средний ранг."""
    y, s, _ = check_inputs(y, scores)
    need_both_classes(y)
    ranks = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top_k(y, scores, ids, k):
    """Первые k транзакций очереди: сколько среди них незаконных, точность и полнота."""
    y, s, ids = check_inputs(y, scores, ids)
    if ids is None:
        raise ValueError("для очереди нужны номера транзакций")
    if not 1 <= k <= len(y):
        raise ValueError(f"k = {k} вне диапазона от 1 до {len(y)}")
    if y.sum() == 0:
        raise ValueError("нет незаконных транзакций: полнота не определена")
    found = int(y[queue_order(s, ids)[:k]].sum())
    return {"k": int(k), "найдено": found, "precision": found / k, "recall": found / int(y.sum())}


def tie_at_k(scores, ids, k):
    """Сколько транзакций имеют ту же оценку, что k-я в очереди, и сколько из них попало в первые k."""
    s = np.asarray(scores, dtype=np.float64)
    order = queue_order(s, ids)
    same = s == s[order[k - 1]]
    return {"равных оценок": int(same.sum()), "из них в первых k": int(same[order[:k]].sum())}


def expected_precision_at_k(y, scores, k):
    """Точность первых k, если внутри группы равных оценок на границе порядок случайный (ожидаемое значение)."""
    y, s, _ = check_inputs(y, scores)
    if not 1 <= k <= len(y):
        raise ValueError(f"k = {k} вне диапазона от 1 до {len(y)}")
    border = np.sort(s)[::-1][k - 1]
    above = s > border
    same = s == border
    expected_found = y[above].sum() + (k - above.sum()) * y[same].mean()
    return float(expected_found / k)


def at_threshold(y, scores, threshold):
    """Решение «передать на проверку», если оценка не ниже порога: отмеченные, точность, полнота, F1."""
    y, s, _ = check_inputs(y, scores)
    flag = s >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    return {
        "порог": float(threshold), "отмечено": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
    }


def recall_at_precision(y, scores, target):
    """Наибольшая полнота среди порогов, при которых точность не ниже target (при равной полноте берется меньшая очередь)."""
    y, s, _ = check_inputs(y, scores)
    need_both_classes(y)
    found, flagged, values = _thresholds(y, s)
    precision = found / flagged
    recall = found / int(y.sum())
    ok = precision >= target
    if not ok.any():
        return {"target": target, "recall": 0.0, "precision": float("nan"), "порог": float("nan"), "отмечено": 0}
    i = int(np.argmax(np.where(ok, recall, -1.0)))
    return {"target": target, "recall": float(recall[i]), "precision": float(precision[i]),
            "порог": float(values[i]), "отмечено": int(flagged[i])}


def bootstrap_ci(y, scores, ids, k=100, n_boot=2000, seed=7, level=0.95):
    """Перцентильный интервал для PR-AUC и Precision@k: транзакции выбираются с возвращением.

    Связь транзакций внутри одного шага не учитывается, поэтому настоящая неопределенность скорее больше.
    """
    y, s, ids = check_inputs(y, scores, ids)
    key = np.argsort(np.argsort(ids, kind="mergesort"), kind="mergesort")   # порядок номеров для равных оценок
    rng = np.random.default_rng(seed)
    ap = np.full(n_boot, np.nan)
    pk = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, sb = y[idx], s[idx]
        if 0 < yb.sum() < len(yb):
            ap[b] = average_precision(yb, sb)
        pk[b] = yb[np.lexsort((key[idx], -sb))[:k]].mean()
    lo, hi = 50 * (1 - level), 50 * (1 + level)
    return {"PR-AUC": [float(np.nanpercentile(ap, lo)), float(np.nanpercentile(ap, hi))],
            f"Precision@{k}": [float(np.percentile(pk, lo)), float(np.percentile(pk, hi))],
            "повторов": n_boot, "seed": seed}


def pr_curve(y, scores):
    """Точки PR-кривой по порогам (для рисунка): полнота и точность."""
    y, s, _ = check_inputs(y, scores)
    need_both_classes(y)
    found, flagged, values = _thresholds(y, s)
    return found / int(y.sum()), found / flagged, values
