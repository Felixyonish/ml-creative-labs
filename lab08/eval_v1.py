"""Оценка очереди по периодам и сегментам для проекта AML GNN + XAI (ЛР 8, тот же код нужен ЛР 9).

Спецификация метрик (подробно в metric_spec.md), зафиксирована до обучения новых моделей:
- единица оценки: размеченная транзакция периода; очередь идет по убыванию оценки, равные по txId;
- релевантность: 1 незаконная, 0 законная; транзакции без метки не оцениваются и законными не считаются;
- главная метрика: Recall@k при фиксированной нагрузке k = 640 из 4 330 размеченных транзакций валидации
  (14,8% очереди периода): доля незаконных, которые специалист найдет, проверив первые k транзакций;
- защитные: Precision@100 и Recall@k незаконных без размеченных соседей не ниже, чем у baseline,
  больше чем на 0,03; утечек 0;
- блоки шагов (тест): порог фиксируется на валидации как оценка k-й транзакции очереди, по каждому блоку
  считаются нагрузка, Recall и Precision;
- пустая очередь или ничего не отмечено за период с незаконными: Recall = 0 и Precision = 0;
- период без незаконных: Recall не определен и в среднее по периодам не входит, ложные тревоги считаются.

Метрики самой очереди (PR-AUC, Precision@k и другие) берутся из ../lab07/metrics_v1.py без изменений.
Здесь только правила для периодов и блоков, сегменты с интервалами, защитные метрики, парный бутстреп
по группам связанных незаконных транзакций и разбор соседей для анализа ошибок.
"""
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB07 = HERE.parent / "lab07"
if str(LAB07) not in sys.path:
    sys.path.insert(0, str(LAB07))
import metrics_v1 as mt  # noqa: E402

VERSION = "metric_spec_v1"
K_VAL, N_VAL = 640, 4330          # нагрузка на валидации: столько транзакций baseline отмечает при точности 0,80
K_TOP = 100                       # начало очереди: Precision@100 из ЛР 2
GUARD_TOLERANCE = 0.03            # допуск защитных метрик: меньшее падение не отличить от шума одной валидации
TARGET_PRECISION = 0.80           # для вспомогательной метрики «Recall при Precision от 0,80» из ЛР 2
BOOT = {"повторов": 2000, "seed": 7}
METRICS = ("Recall@k", "Precision@100", "PR-AUC", "Recall при P от 0,80")
Z95 = 1.959963984540054


def workload(n):
    """Нагрузка для очереди из n размеченных транзакций: та же доля, что 640 из 4 330 на валидации."""
    if n < 0:
        raise ValueError("число транзакций не может быть отрицательным")
    return int(round(n * K_VAL / N_VAL))


def _empty(n_illicit, k):
    if n_illicit is None:
        raise ValueError("пустая очередь: нужно число незаконных за период (n_illicit)")
    if n_illicit == 0:
        return {"статус": "нет незаконных", "k": 0, "найдено": 0, "незаконных": 0,
                "Recall@k": float("nan"), "Precision@k": float("nan"), "ложных тревог": 0}
    return {"статус": "пустая очередь", "k": int(k), "найдено": 0, "незаконных": int(n_illicit),
            "Recall@k": 0.0, "Precision@k": 0.0, "ложных тревог": 0}


def period_metrics(y, scores, ids, k, n_illicit=None):
    """Главная метрика на одном периоде: Recall@k и Precision@k с правилами для крайних случаев.

    Пустая очередь (оценок нет, например сбой) при незаконных за период: Recall = 0 и Precision = 0.
    Для пустой очереди нужно передать n_illicit, иначе нельзя решить, есть ли что пропускать.
    Период без незаконных: Recall не определен (NaN), ложные тревоги считаются.
    Если очередь короче k, проверяется вся очередь.
    """
    if len(y) == 0:
        return _empty(n_illicit, k)
    y, s, ids = mt.check_inputs(y, scores, ids)
    if ids is None:
        raise ValueError("для очереди нужны номера транзакций")
    if k < 1:
        raise ValueError("нагрузка должна быть не меньше 1")
    k_eff = min(int(k), len(y))
    found = int(y[mt.queue_order(s, ids)[:k_eff]].sum())
    pos = int(y.sum())
    return {"статус": "ok" if pos else "нет незаконных", "k": k_eff, "найдено": found, "незаконных": pos,
            "Recall@k": found / pos if pos else float("nan"), "Precision@k": found / k_eff,
            "ложных тревог": k_eff - found}


def threshold_at_k(scores, ids, k=K_VAL):
    """Рабочий порог: оценка k-й транзакции очереди валидации. На тесте он не меняется."""
    s = np.asarray(scores, dtype=np.float64)
    if not 1 <= k <= len(s):
        raise ValueError(f"k = {k} вне диапазона от 1 до {len(s)}")
    return float(s[mt.queue_order(s, ids)[k - 1]])


def block_at_threshold(y, scores, threshold, n_illicit=None):
    """Блок шагов при пороге с валидации (так модель будет работать на тесте): нагрузка, Recall, Precision.

    Ничего не отмечено или нет оценок при незаконных в блоке: Recall = 0 и Precision = 0, чтобы модель
    не проходила требование к точности, ничего не отметив (в metrics_v1.at_threshold точность тогда NaN).
    Блок без незаконных: Recall не определен, ложные тревоги считаются.
    """
    if len(y) == 0:
        r = _empty(n_illicit, 0)
        return {"статус": r["статус"], "отмечено": 0, "найдено": 0, "незаконных": r["незаконных"],
                "Recall": r["Recall@k"], "Precision": r["Precision@k"], "ложных тревог": 0}
    y, s, _ = mt.check_inputs(y, scores)
    flag = s >= threshold
    flagged, found, pos = int(flag.sum()), int(y[flag].sum()), int(y.sum())
    if pos == 0:
        status, recall, precision = "нет незаконных", float("nan"), (0.0 if flagged else float("nan"))
    elif flagged == 0:
        status, recall, precision = "ничего не отмечено", 0.0, 0.0
    else:
        status, recall, precision = "ok", found / pos, found / flagged
    return {"статус": status, "отмечено": flagged, "найдено": found, "незаконных": pos,
            "Recall": recall, "Precision": precision, "ложных тревог": flagged - found}


def mean_over_periods(rows, key="Recall@k"):
    """Среднее по периодам: периоды без незаконных не входят, пустые очереди входят с нулем."""
    values = [r[key] for r in rows if r["статус"] != "нет незаконных"]
    return float(np.mean(values)) if values else float("nan")


def in_first_k(scores, ids, k):
    """Признак «транзакция среди первых k очереди» в исходном порядке строк."""
    order = mt.queue_order(scores, ids)
    flag = np.zeros(len(order), dtype=bool)
    flag[order[:k]] = True
    return flag


def recall_without(y, scores, ids, drop):
    """Главная метрика без части транзакций (например, без двух больших схем), нагрузка в той же доле."""
    keep = ~np.asarray(drop, dtype=bool)
    y, s, ids = np.asarray(y)[keep], np.asarray(scores)[keep], np.asarray(ids)[keep]
    return period_metrics(y, s, ids, workload(len(y)), n_illicit=int(np.sum(y)))


def wilson(found, n, z=Z95):
    """95% интервал Уилсона для доли found из n: для малых сегментов честнее, чем p +- 2 ошибки."""
    if n == 0:
        return float("nan"), float("nan")
    p = found / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def segment_table(labels, in_queue, segments, order=None):
    """По сегментам: сколько незаконных найдено в первых k (с интервалом) и сколько законных туда попало."""
    df = pd.DataFrame({"y": np.asarray(labels), "q": np.asarray(in_queue, dtype=bool), "seg": np.asarray(segments)})
    if not df["y"].isin((0, 1)).all():
        raise ValueError("в сегменты передаются только размеченные транзакции")
    rows = []
    for key in (order if order is not None else list(pd.unique(df["seg"]))):
        g = df[df["seg"] == key]
        n1, f1 = int((g["y"] == 1).sum()), int(((g["y"] == 1) & g["q"]).sum())
        n0, f0 = int((g["y"] == 0).sum()), int(((g["y"] == 0) & g["q"]).sum())
        lo, hi = wilson(f1, n1)
        rows.append({"сегмент": key, "незаконных": n1, "найдено": f1,
                     "Recall@k": f1 / n1 if n1 else float("nan"), "ДИ 95% от": lo, "ДИ 95% до": hi,
                     "законных": n0, "законных в первых k": f0,
                     "доля законных в первых k": f0 / n0 if n0 else float("nan")})
    return pd.DataFrame(rows)


def guard_checks(y, ids, base, new, isolated, k=K_VAL, k_top=K_TOP, tol=GUARD_TOLERANCE):
    """Защитные метрики: новая модель не должна ухудшить начало очереди и незаконные без размеченных соседей.

    isolated: признак «у транзакции нет размеченных соседей». Утечки проверяются отдельно, по входам модели.
    """
    y, ids = np.asarray(y), np.asarray(ids)
    rows = []
    pb = mt.top_k(y, base, ids, k_top)["precision"]
    pn = mt.top_k(y, new, ids, k_top)["precision"]
    rows.append({"защитная метрика": f"Precision@{k_top}", "baseline": pb, "новая модель": pn, "граница": pb - tol})
    m = np.asarray(isolated, dtype=bool) & (y == 1)
    if not m.any():
        raise ValueError("в сегменте нет незаконных транзакций")
    rb = in_first_k(base, ids, k)[m].mean()
    rn = in_first_k(new, ids, k)[m].mean()
    rows.append({"защитная метрика": f"Recall@{k} без размеченных соседей", "baseline": rb, "новая модель": rn,
                 "граница": rb - tol})
    out = pd.DataFrame(rows)
    out["выполнена"] = out["новая модель"] >= out["граница"] - 1e-12
    return out


def bootstrap_units(labels, groups):
    """Единицы бутстрепа: группа связанных незаконных транзакций целиком или одна законная транзакция.

    Связанные незаконные транзакции одной схемы не независимы (серия из 100 на шаге 32 одна схема),
    поэтому они выбираются вместе.
    """
    labels, groups = np.asarray(labels), np.asarray(groups)
    if np.any((labels == 1) & (groups < 0)):
        raise ValueError("у каждой незаконной транзакции должна быть группа")
    unit = np.where(labels == 1, groups, -1 - np.arange(len(labels)))
    return np.unique(unit, return_inverse=True)[1]


def _found_first(y, s, ids, k):
    return int(y[np.lexsort((ids, -s))[:k]].sum())


def paired_bootstrap(labels, scores, ids, units, n_boot=BOOT["повторов"], seed=BOOT["seed"], k_top=K_TOP):
    """Парный бутстреп: в каждом повторе одни и те же единицы для всех моделей.

    scores: словарь «имя модели: оценки». Нагрузка в повторе пересчитывается в той же доле, что 640 из 4 330.
    Возвращает таблицу по повторам: метрики METRICS для каждой модели.
    """
    y, ids, units = np.asarray(labels).astype(np.int64), np.asarray(ids), np.asarray(units)
    n_units = int(units.max()) + 1
    members = np.split(np.argsort(units, kind="stable"), np.cumsum(np.bincount(units, minlength=n_units))[:-1])
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, n_units, n_units)])
        yb, ib = y[idx], ids[idx]
        pos = int(yb.sum())
        if pos == 0 or pos == len(yb):
            continue
        k = max(1, workload(len(idx)))
        row = {"транзакций": len(idx), "незаконных": pos, "k": k}
        for name, s in scores.items():
            sb = np.asarray(s, dtype=np.float64)[idx]
            row[f"{name}: Recall@k"] = _found_first(yb, sb, ib, k) / pos
            row[f"{name}: Precision@100"] = _found_first(yb, sb, ib, k_top) / k_top
            row[f"{name}: PR-AUC"] = mt.average_precision(yb, sb)
            row[f"{name}: Recall при P от 0,80"] = mt.recall_at_precision(yb, sb, TARGET_PRECISION)["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_summary(boot, base, other=None, level=0.95):
    """Интервалы по повторам бутстрепа; если задана вторая модель, то и интервал разности «другая минус base»."""
    lo, hi = (1 - level) / 2, (1 + level) / 2
    rows = []
    for metric in METRICS:
        a = boot[f"{base}: {metric}"]
        row = {"метрика": metric, "от": float(a.quantile(lo)), "до": float(a.quantile(hi)), "ст. откл.": float(a.std())}
        if other is not None:
            d = boot[f"{other}: {metric}"] - a
            row.update({"разность: от": float(d.quantile(lo)), "разность: до": float(d.quantile(hi)),
                        "доля повторов с ростом": float((d > 0).mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def neighbour_max(n_nodes, src, dst, values):
    """Наибольшее значение у соседей каждой вершины (ребра берутся в обе стороны), NaN без соседей.

    Для разбора ошибок сюда передаются оценки baseline: метки соседей не используются.
    """
    a, c = np.r_[src, dst], np.r_[dst, src]
    v = np.asarray(values, dtype=np.float64)[c]
    ok = ~np.isnan(v)
    out = np.full(n_nodes, -np.inf)
    np.maximum.at(out, a[ok], v[ok])
    out[np.isinf(out)] = np.nan
    return out


def full_queue_composition(labels_all, scores_all, ids_all, ks):
    """Состав начала полной очереди периода, где стоят и транзакции без метки (так ее увидит специалист)."""
    y = np.asarray(labels_all)[mt.queue_order(scores_all, ids_all)]
    return pd.DataFrame([{"первые": k, "без метки": int((y[:k] == -1).sum()), "незаконных": int((y[:k] == 1).sum()),
                          "законных": int((y[:k] == 0).sum())} for k in ks])


def pick_examples(df, mask, n=1, seed=BOOT["seed"]):
    """Примеры для таксономии выбираются случайно с фиксированным seed, а не вручную."""
    pool = df[np.asarray(mask, dtype=bool)].sort_values("txId")
    if len(pool) == 0:
        return pool
    rng = np.random.default_rng(seed)
    return pool.iloc[np.sort(rng.choice(len(pool), min(n, len(pool)), replace=False))]
