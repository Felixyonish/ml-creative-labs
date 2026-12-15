"""Эксперимент E01 (ЛР 9): проверка гипотезы H1 из ЛР 8 для проекта AML GNN + XAI.

H1: если к 165 признакам транзакции добавить 165 средних значений тех же признаков по ее соседям в графе,
логистическая регрессия с настройками ЛР 7 найдет в первых 640 местах валидации не меньше 533 незаконных
транзакций из 690 (Recall@640 от 0,772 вместо 0,742), а защитные метрики не ухудшатся больше допуска 0,03.
Карточка гипотезы, конфигурация и правило решения записаны в experiment_plan.md до обучения модели H1.

Запуск из папки lab09 (рядом должны лежать папки lab05-lab08):
    python experiment_h1.py run                   оба режима, правило решения, таблицы в results/
    python experiment_h1.py run --mode baseline   только baseline: повтор модели ЛР 7 после эксперимента
    python experiment_h1.py run --mode h1         только модель H1, без сравнения и решения

Данные задаются, как в ЛР 7: AML_PREPARED_DIR (массивы v2 из ЛР 6) или AML_DATA_DIR (исходные CSV).

Единственный изменяемый фактор: признаки. Данные, разбиение, модель и ее настройки, метрики, нагрузка, порядок
равных оценок и бутстреп берутся из ЛР 7 и ЛР 8 и перед обучением сверяются по хешам с
../lab08/results/h1_conditions.json. Метки теста скрыты, тестовые транзакции не оцениваются, средние по соседям
для них не считаются. Оценки по отдельным транзакциям не сохраняются: производные данных Elliptic по лицензии
не публикуются, в results/ только сводные таблицы и несколько примеров.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
LAB06, LAB07, LAB08 = HERE.parent / "lab06", HERE.parent / "lab07", HERE.parent / "lab08"
for folder in (LAB06, LAB07, LAB08):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import baseline as b  # noqa: E402  (данные, модель и настройки ЛР 7)
import eval_v1 as ev  # noqa: E402  (правила оценки ЛР 8)
import metrics_v1 as mt  # noqa: E402  (метрики очереди ЛР 7)
import prepare_v2 as p  # noqa: E402  (версия данных v2 ЛР 6: соседи по меткам нужны только для сегментов)

VERSION = "experiment_h1_v1"
FEATURES_VERSION = "neighbour_mean_v1"
EXPERIMENT = "E01"
MODES = ("baseline", "h1")
NEED_GAIN = 0.03          # условие 1: прирост Recall@640 в абсолютных единицах
MIN_STEPS = 4             # условие 5: найдено не меньше, чем у baseline, хотя бы на 4 шагах из 5
STEPS = tuple(range(31, 36))
EXAMPLES_PER_GROUP = 2

CONDITIONS = LAB08 / "results" / "h1_conditions.json"
PLAN = HERE / "experiment_plan.md"
# sha256 карточки гипотезы, записанный при ее фиксации 15.12.2026 в 11:00, до обучения модели H1.
# Если карточку изменить, эксперимент не запустится: правило нельзя поменять после просмотра результата.
PLAN_SHA256 = "8966d18f25e9b38d4a4f2b3ec925d0c210c582463882431575e865a36beaadf4"
RESULTS = HERE / "results"
CODE_LR8 = {"eval_v1.py": LAB08 / "eval_v1.py", "test_eval_v1.py": LAB08 / "test_eval_v1.py",
            "../lab07/metrics_v1.py": LAB07 / "metrics_v1.py", "../lab07/baseline.py": LAB07 / "baseline.py"}
CODE_LR9 = ("experiment_h1.py", "test_experiment_h1.py")
DECISIONS = ("включить", "не включать", "проверить дополнительно")


# ---------------------------------------------------------------- хеши

def file_sha256(path):
    """sha256 текстового файла с переводами строк LF, чтобы хеш не зависел от системы."""
    return b.sha256_text(Path(path).read_text(encoding="utf-8").replace("\r\n", "\n"))


def array_fingerprint(values, digits=6):
    """Отпечаток массива чисел, округленных до digits знаков (последние знаки могут зависеть от машины)."""
    return hashlib.sha256((np.round(np.asarray(values, dtype=np.float64), digits) + 0.0).tobytes()).hexdigest()


# ---------------------------------------------------------------- признаки (единственный изменяемый фактор)

def adjacency(n, src, dst):
    """Матрица соседства без направлений: ребро в любую сторону делает транзакции соседями, каждый сосед один раз."""
    src, dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
    if len(src) != len(dst):
        raise ValueError("массивы концов ребер разной длины")
    if len(src) and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError("номер транзакции в ребре вне диапазона")
    keep = src != dst                                   # петля не делает транзакцию своим соседом
    rows, cols = np.r_[src[keep], dst[keep]], np.r_[dst[keep], src[keep]]
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    adj.data[:] = 1.0                                   # повтор или встречное ребро не удваивает соседа
    return adj


def neighbour_mean(X, src, dst, rows=None):
    """Среднее признаков по соседям для строк rows (по умолчанию для всех).

    Метки сюда не передаются и не используются. Транзакция без соседей дает ошибку: пропуски не заполняются молча.
    Возвращает средние и число соседей.
    """
    X = np.asarray(X, dtype=np.float64)
    rows = np.arange(X.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
    part = adjacency(X.shape[0], src, dst)[rows]
    degree = np.asarray(part.sum(axis=1)).ravel()
    if (degree == 0).any():
        raise ValueError(f"у {int((degree == 0).sum())} транзакций нет соседей")
    return np.asarray(part @ X) / degree[:, None], degree.astype(np.int64)


def standardize(Z, fit_rows):
    """Каждый столбец к среднему 0 и стандартному отклонению 1 по строкам fit_rows (у H1 это все транзакции шагов 1-30)."""
    Z = np.asarray(Z, dtype=np.float64)
    fit_rows = np.asarray(fit_rows, dtype=bool)
    if len(fit_rows) != len(Z) or not fit_rows.any():
        raise ValueError("нужна маска строк для среднего и разброса той же длины, что и данные")
    mean, std = Z[fit_rows].mean(axis=0), Z[fit_rows].std(axis=0)
    std[std == 0] = 1.0
    return (Z - mean) / std, {"mean": mean, "std": std}


def build_features(mode, X, src, dst, fit_rows, out_rows):
    """Матрица признаков режима для строк out_rows.

    baseline: 165 признаков транзакции, как в ЛР 7.
    h1: те же признаки и 165 средних по соседям; среднее и разброс средних оцениваются по строкам fit_rows
    (все транзакции шагов 1-30). Средние считаются только для строк fit_rows и out_rows, тестовые строки сюда
    не попадают, а ребер между шагами нет, поэтому тест на признаки не влияет.
    """
    if mode not in MODES:
        raise ValueError(f"неизвестный режим: {mode}")
    X = np.asarray(X, dtype=np.float64)
    out_rows = np.asarray(out_rows, dtype=np.int64)
    if mode == "baseline":
        return X[out_rows], {}
    fit_idx = np.flatnonzero(np.asarray(fit_rows, dtype=bool))
    rows = np.union1d(fit_idx, out_rows)
    Z, degree = neighbour_mean(X, src, dst, rows)
    Zs, params = standardize(Z, np.isin(rows, fit_idx))
    at = np.searchsorted(rows, out_rows)
    info = {"соседей": degree[at], "параметры": params,
            "sha256 параметров стандартизации": array_fingerprint(np.r_[params["mean"], params["std"]], 8)}
    return np.hstack([X[out_rows], Zs[at]]), info


def feature_names(mode, names):
    names = list(names)
    return names if mode == "baseline" else names + [f"среднее соседей: {n}" for n in names]


# ---------------------------------------------------------------- модель

def fit_recorded(X, y, settings=b.SETTINGS):
    """Обучение, как b.fit в ЛР 7, но несходимость записывается как результат и не обрывает эксперимент."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    if not np.isfinite(X).all():
        raise ValueError("в признаках есть NaN или бесконечность")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("в обучение попали транзакции без метки")
    model = b.make_model(settings).fit(X, y)
    iterations = int(model.n_iter_[0])
    return model, {"итераций": iterations, "сошелся": iterations < settings["модель"]["max_iter"]}


# ---------------------------------------------------------------- сверка условий

def check_conditions(conditions, manifest_sha, settings_sha, code_sha):
    """Сверяет условия запуска с записанными в ЛР 8 (h1_conditions.json). При расхождении эксперимент не идет."""
    problems = []
    if conditions["спецификация"] != ev.VERSION:
        problems.append("версия спецификации метрик")
    if conditions["данные"]["sha256 манифеста"] != manifest_sha:
        problems.append("манифест данных v2")
    if conditions["модель"]["настройки ЛР 7 (sha256)"] != settings_sha:
        problems.append("настройки модели ЛР 7")
    for name, expected in conditions["код (sha256)"].items():
        if code_sha.get(name) != expected:
            problems.append(f"код {name}")
    if conditions["нагрузка k"] != ev.K_VAL:
        problems.append("нагрузка k")
    if (conditions["бутстреп"]["повторов"], conditions["бутстреп"]["seed"]) != (ev.BOOT["повторов"], ev.BOOT["seed"]):
        problems.append("настройки бутстрепа")
    if problems:
        raise RuntimeError("условия H1 не совпадают с записанными в ЛР 8: " + ", ".join(problems))


def check_baseline(nums, fingerprint, conditions):
    """Baseline этой работы должен совпасть с baseline ЛР 7 и с числами, записанными в ЛР 8."""
    c = conditions["baseline"]
    got = {"отпечаток": fingerprint, "найдено": nums["найдено"], "Precision@100": round(nums["Precision@100"], 6),
           "без соседей": [nums["без размеченных соседей: найдено"], nums["без размеченных соседей: незаконных"]],
           "без схем": [nums["без двух больших схем: k"], nums["без двух больших схем: найдено"],
                        nums["без двух больших схем: незаконных"]],
           "по шагам": nums["найдено по шагам"]}
    want = {"отпечаток": conditions["модель"]["отпечаток baseline"], "найдено": c["найдено в первых 640"],
            "Precision@100": round(c["Precision@100"], 6), "без соседей": list(c["без размеченных соседей"]),
            "без схем": [c["без двух больших схем"]["k"], c["без двух больших схем"]["найдено"],
                         c["без двух больших схем"]["незаконных"]],
            "по шагам": {str(k): int(v) for k, v in c["найдено по шагам"].items()}}
    bad = [key for key in want if got[key] != want[key]]
    if bad:
        raise RuntimeError("baseline не совпал с ЛР 7 и ЛР 8: " + ", ".join(bad))


def leak_checks(arrays, names, roles):
    """Защитное условие 4в: метки теста скрыты, во входах только признаки из списка ЛР 5, ребра только внутри шага."""
    y, split, step = arrays["elliptic_y"], arrays["elliptic_split"], arrays["elliptic_step"]
    src, dst = arrays["elliptic_edge_src"], arrays["elliptic_edge_dst"]
    out = {"метки теста скрыты": bool((y[split == b.SPLIT_CODE["test"]] == -1).all()),
           "запрещенных полей во входах": len(set(names) & set(roles["not_features"])),
           "ребра только внутри шага": bool((step[src] == step[dst]).all())}
    out["утечек"] = int(not out["метки теста скрыты"]) + out["запрещенных полей во входах"] + \
        int(not out["ребра только внутри шага"])
    return out


# ---------------------------------------------------------------- числа модели и правило решения

def model_numbers(y, s, ids, isolated, big, steps, k=ev.K_VAL):
    """Все числа одной модели на валидации, нужные правилу решения и сравнению. Метрики из ЛР 7 и ЛР 8."""
    y, s, ids, steps = np.asarray(y), np.asarray(s, dtype=np.float64), np.asarray(ids), np.asarray(steps)
    q = ev.in_first_k(s, ids, k)
    main = ev.period_metrics(y, s, ids, k)
    wo = ev.recall_without(y, s, ids, big)
    iso = np.asarray(isolated, dtype=bool) & (y == 1)
    order = mt.queue_order(s, ids)
    return {
        "найдено": main["найдено"], "незаконных": main["незаконных"], "Recall@640": main["Recall@k"],
        "Precision@640": main["Precision@k"], "ложных тревог в первых 640": main["ложных тревог"],
        "Precision@100": mt.top_k(y, s, ids, ev.K_TOP)["precision"],
        "без размеченных соседей: найдено": int(q[iso].sum()), "без размеченных соседей: незаконных": int(iso.sum()),
        "без двух больших схем: k": wo["k"], "без двух больших схем: найдено": wo["найдено"],
        "без двух больших схем: незаконных": wo["незаконных"], "без двух больших схем: Recall": wo["Recall@k"],
        "найдено по шагам": {str(t): int((q & (y == 1) & (steps == t)).sum()) for t in STEPS},
        "PR-AUC": mt.average_precision(y, s), "ROC-AUC": mt.roc_auc(y, s),
        "Recall при P от 0,80": mt.recall_at_precision(y, s, ev.TARGET_PRECISION)["recall"],
        "порог 640-й транзакции": ev.threshold_at_k(s, ids, k),
        # равные оценки на границе делятся по txId; если их нет, порядок внутри равных не влияет на метрики
        f"равные оценки на границе {ev.K_TOP}": bool(s[order[ev.K_TOP - 1]] == s[order[ev.K_TOP]]),
        f"равные оценки на границе {k}": bool(s[order[k - 1]] == s[order[k]]),
    }


def _dec(x, digits=3, sign=False):
    return (f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}").replace(".", ",")


def rule_table(base, cand, diff_low, leaks, tol=ev.GUARD_TOLERANCE):
    """Правило решения из ЛР 8 (условия 1-5). base и cand: числа моделей из model_numbers.

    diff_low: нижняя граница 95% интервала разности Recall@640 «H1 минус baseline» в бутстрепе по группам.
    """
    need = int(np.ceil(base["найдено"] + NEED_GAIN * base["незаконных"]))
    p100_bound = base["Precision@100"] - tol
    iso_total = base["без размеченных соседей: незаконных"]
    iso_b = base["без размеченных соседей: найдено"] / iso_total
    iso_n = cand["без размеченных соседей: найдено"] / iso_total
    steps_ok = sum(cand["найдено по шагам"][t] >= base["найдено по шагам"][t] for t in base["найдено по шагам"])
    wo_n = base["без двух больших схем: незаконных"]
    rows = [
        ("1", "Recall@640 вырос не меньше чем на 0,03", f"найдено от {need}", f"{base['найдено']}",
         f"{cand['найдено']}", cand["найдено"] >= need),
        ("2", "Нижняя граница 95% интервала разности Recall@640 (бутстреп по группам) больше 0", "больше 0", "",
         _dec(diff_low, 3, True), diff_low > 0),
        ("3", "Без двух больших схем Recall не ниже, чем у baseline",
         f"от {base['без двух больших схем: найдено']} из {wo_n}", f"{base['без двух больших схем: найдено']} из {wo_n}",
         f"{cand['без двух больших схем: найдено']} из {wo_n}",
         cand["без двух больших схем: Recall"] >= base["без двух больших схем: Recall"]),
        ("4а", "Защитная: Precision@100", f"от {_dec(p100_bound, 2)}", _dec(base["Precision@100"], 2),
         _dec(cand["Precision@100"], 2), cand["Precision@100"] >= p100_bound - 1e-12),
        ("4б", "Защитная: Recall@640 без размеченных соседей", f"от {_dec(iso_b - tol)}",
         f"{base['без размеченных соседей: найдено']} из {iso_total}",
         f"{cand['без размеченных соседей: найдено']} из {iso_total}", iso_n >= iso_b - tol - 1e-12),
        ("4в", "Защитная: утечки", "0", "0", str(leaks), leaks == 0),
        ("5", "Найдено не меньше, чем у baseline, хотя бы на 4 шагах из 5", f"от {MIN_STEPS} шагов", "",
         f"{steps_ok} из {len(base['найдено по шагам'])}", steps_ok >= MIN_STEPS),
    ]
    return pd.DataFrame(rows, columns=["№", "условие", "граница", "baseline", "H1", "выполнено"])


def decide(met, converged):
    """Решение по таблице из experiment_plan.md: первая подходящая строка. met: словарь «номер условия: выполнено»."""
    failed = [c for c, ok in met.items() if not ok]
    if not converged:
        return "проверить дополнительно", "оптимизатор не сошелся за 20 000 итераций"
    if any(c.startswith("4") for c in failed):
        return "не включать", "не выполнено защитное условие " + ", ".join(c for c in failed if c.startswith("4"))
    if "1" in failed:
        return "не включать", "прирост Recall@640 меньше 0,03"
    if failed:
        return "проверить дополнительно", "условия 1 и 4 выполнены, не выполнено условие " + ", ".join(failed)
    return "включить", "выполнены все условия 1-5"


def verdict(met, converged):
    """Итог для журнала: подтверждена ли гипотеза и отрицательный ли результат по критерию ЛР 8."""
    decision, reason = decide(met, converged)
    return {"гипотеза": "подтверждена" if converged and all(met.values()) else "не подтверждена",
            "отрицательный результат": not all(met[c] for c in ("1", "2", "3")),
            "решение": decision, "причина решения": reason}


# ---------------------------------------------------------------- сравнение по сегментам и примеры

def segment_cuts(y, nbh, groups, degree, steps, copy_flag):
    """Те же разрезы, что в ЛР 8: окружение в графе, размер схемы, число связей, шаг, копия признаков."""
    scheme = np.select([y == 0, groups == 1, groups <= 9, groups == 45],
                       ["законная", "одиночная", "группа 2-9", "группа из 45, шаг 31"], "серия из 100, шаг 32")
    deg_seg = pd.cut(degree, [0, 1, 2, 5, 10, 10 ** 6],
                     labels=["1 связь", "2 связи", "3-5 связей", "6-10 связей", "11 и больше"]).astype(str)
    return {
        "окружение в графе": (nbh, ["есть незаконный сосед", "только законные соседи", "нет размеченных соседей"]),
        "схема": (scheme, ["одиночная", "группа 2-9", "группа из 45, шаг 31", "серия из 100, шаг 32"]),
        "число связей": (np.asarray(deg_seg), ["1 связь", "2 связи", "3-5 связей", "6-10 связей", "11 и больше"]),
        "шаг": (np.asarray(steps).astype(str), [str(t) for t in STEPS]),
        "копия признаков": (np.where(copy_flag, "есть копия", "нет копии"), ["есть копия", "нет копии"]),
    }


def segment_comparison(y, ids, s_base, s_new, cuts, k=ev.K_VAL):
    """Сколько незаконных найдено и сколько законных попало в первые k у обеих моделей, по сегментам."""
    qb, qn = ev.in_first_k(s_base, ids, k), ev.in_first_k(s_new, ids, k)
    parts = []
    for cut, (values, order) in cuts.items():
        tb, tn = ev.segment_table(y, qb, values, order), ev.segment_table(y, qn, values, order)
        parts.append(pd.DataFrame({
            "разрез": cut, "сегмент": tb["сегмент"], "незаконных": tb["незаконных"],
            "найдено baseline": tb["найдено"], "найдено H1": tn["найдено"], "разность": tn["найдено"] - tb["найдено"],
            "Recall baseline": tb["Recall@k"], "Recall H1": tn["Recall@k"],
            "H1: ДИ 95% от": tn["ДИ 95% от"], "H1: ДИ 95% до": tn["ДИ 95% до"], "законных": tb["законных"],
            "законных в первых 640 baseline": tb["законных в первых k"], "законных в первых 640 H1": tn["законных в первых k"]}))
    return pd.concat(parts, ignore_index=True)


def transitions(y, q_base, q_new):
    """Кто из транзакций сменил сторону границы 640: для незаконных это находки, для законных ложные тревоги."""
    y, qb, qn = np.asarray(y), np.asarray(q_base, dtype=bool), np.asarray(q_new, dtype=bool)
    rows = []
    for label, name in ((1, "незаконные"), (0, "законные")):
        m = y == label
        rows.append({"метка": name, "в первых 640 у обеих": int((m & qb & qn).sum()),
                     "только у baseline": int((m & qb & ~qn).sum()), "только у H1": int((m & ~qb & qn).sum()),
                     "ни у одной": int((m & ~qb & ~qn).sum()), "всего": int(m.sum())})
    return pd.DataFrame(rows)


def ranks(scores, ids):
    order = mt.queue_order(scores, ids)
    out = np.empty(len(order), dtype=np.int64)
    out[order] = np.arange(1, len(order) + 1)
    return out


def example_table(frame, q_base, q_new, n=EXAMPLES_PER_GROUP, seed=ev.BOOT["seed"]):
    """Случайные примеры незаконных транзакций (seed 7): изменившиеся и неизменившиеся относительно границы 640."""
    ill = frame["метка"].to_numpy() == 1
    qb, qn = np.asarray(q_base, dtype=bool), np.asarray(q_new, dtype=bool)
    groups = {"H1 подняла в первые 640": ill & ~qb & qn, "H1 опустила ниже 640": ill & qb & ~qn,
              "в первых 640 у обеих": ill & qb & qn, "ниже 640 у обеих": ill & ~qb & ~qn}
    parts = [ev.pick_examples(frame, mask, n, seed).assign(группа=name) for name, mask in groups.items()]
    out = pd.concat(parts, ignore_index=True)
    return out[["группа"] + [c for c in out.columns if c != "группа"]]


# ---------------------------------------------------------------- запуск

def _clean(obj):
    """Числа numpy в обычные, дробные округляются до 6 знаков: сводка должна совпадать при повторном запуске."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else round(float(obj), 6)
    return obj


def write_json(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def run(prepared_dir=None, data_dir=None, mode="both", results_dir=RESULTS, quiet=False):
    """Эксперимент по experiment_plan.md. mode: both (оба режима и решение), baseline или h1 (один режим)."""
    say = (lambda *a: None) if quiet else print
    if mode not in ("both",) + MODES:
        raise ValueError(f"неизвестный режим запуска: {mode}")
    plan_sha = file_sha256(PLAN)
    if plan_sha != PLAN_SHA256:
        raise RuntimeError("experiment_plan.md изменен после фиксации: правило решения нельзя менять")
    conditions = json.loads(CONDITIONS.read_text(encoding="utf-8"))
    code_sha = {name: file_sha256(path) for name, path in CODE_LR8.items()}
    check_conditions(conditions, file_sha256(b.MANIFEST_V2), b.settings_sha256(), code_sha)

    arrays, check, _ = b.load_v2(prepared_dir, data_dir)     # при изменении данных load_v2 останавливает запуск
    if len(check) != conditions["данные"]["массивов сверено"]:
        raise RuntimeError("число массивов v2 не совпало с ЛР 8")
    names, cols = b.elliptic_features()
    with open(b.FEATURE_ROLES, encoding="utf-8") as fh:
        roles = json.load(fh)["elliptic"]
    leaks = leak_checks(arrays, names, roles)
    X = arrays["elliptic_X_nn"][:, cols]
    y_full = arrays["elliptic_y"].astype(np.int64)
    tx, step = arrays["elliptic_txId"], arrays["elliptic_step"].astype(np.int64)
    src, dst = arrays["elliptic_edge_src"], arrays["elliptic_edge_dst"]
    n = len(y_full)
    masks = b.elliptic_masks(arrays)
    tr, va = np.flatnonzero(masks["train"]), np.flatnonzero(masks["val_all"])
    vi = np.flatnonzero(masks["val"])
    at_vi = np.searchsorted(va, vi)
    fit_rows = arrays["elliptic_split"] == b.SPLIT_CODE["train"]
    y, ids, st = y_full[vi], tx[vi], step[vi]
    if (len(y), int(y.sum())) != (conditions["валидация"]["транзакций с меткой"], conditions["валидация"]["незаконных"]):
        raise RuntimeError("валидация не совпала с ЛР 8")

    counts = p.neighbour_counts(n, src, dst, y_full)        # метки соседей: только для сегментов, не для модели
    nbh = np.select([counts["ill"][vi] > 0, counts["lic"][vi] > 0], ["есть незаконный сосед", "только законные соседи"],
                    "нет размеченных соседей")
    isolated = nbh == "нет размеченных соседей"
    comp, gsize = b.illicit_groups(y_full, src, dst)
    big = gsize[vi] >= 10
    out_rows = np.r_[tr, va]

    models, numbers, info, scores, scores_all = {}, {}, {}, {}, {}
    for m in (MODES if mode == "both" else (mode,)):
        F, extra = build_features(m, X, src, dst, fit_rows, out_rows)
        model, fit_info = fit_recorded(F[:len(tr)], y_full[tr])
        s_all = b.score(model, F[len(tr):])
        models[m], scores_all[m], scores[m] = model, s_all, s_all[at_vi]
        numbers[m] = model_numbers(y, scores[m], ids, isolated, big, st)
        info[m] = {"признаков": F.shape[1], **fit_info, "отпечаток модели": b.model_fingerprint(model),
                   "отпечаток оценок валидации": array_fingerprint(scores[m])}
        if m == "h1":
            info[m]["sha256 параметров стандартизации"] = extra["sha256 параметров стандартизации"]
            info[m]["соседей у транзакции валидации: медиана"] = float(np.median(extra["соседей"][len(tr):][at_vi]))
        say(f"{m}: признаков {F.shape[1]}, итераций {fit_info['итераций']}, сошелся: {fit_info['сошелся']}, "
            f"найдено в первых 640: {numbers[m]['найдено']} из {numbers[m]['незаконных']}")
        del F
    if "baseline" in models:
        check_baseline(numbers["baseline"], info["baseline"]["отпечаток модели"], conditions)
        say("baseline совпал с ЛР 7 и ЛР 8: отпечаток", info["baseline"]["отпечаток модели"][:16])

    out = {"режим": mode, "числа": numbers, "модели": info, "утечки": leaks, "план sha256": plan_sha}
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if mode != "both":
        write_json({"режим": mode, "план sha256": plan_sha, "утечки": leaks, "модель": info[mode],
                    "числа": numbers[mode]}, results_dir / f"repeat_{mode}.json")
        return out

    # сравнение: парный бутстреп, правило, решение
    units = ev.bootstrap_units(y, comp[vi])
    pair = {"baseline": scores["baseline"], "H1": scores["h1"]}
    boot_g = ev.paired_bootstrap(y, pair, ids, units)
    boot_t = ev.paired_bootstrap(y, pair, ids, np.arange(len(y)))
    sum_g, sum_t = ev.bootstrap_summary(boot_g, "baseline", "H1"), ev.bootstrap_summary(boot_t, "baseline", "H1")
    guards = ev.guard_checks(y, ids, scores["baseline"], scores["h1"], isolated)
    rule = rule_table(numbers["baseline"], numbers["h1"], float(sum_g["разность: от"][0]), leaks["утечек"])
    assert bool(rule["выполнено"][3]) == bool(guards["выполнена"][0]) and bool(rule["выполнено"][4]) == bool(guards["выполнена"][1])
    met = dict(zip(rule["№"], rule["выполнено"].astype(bool)))
    result = verdict(met, info["h1"]["сошелся"])
    say("Правило:", ", ".join(f"{c} {'да' if ok else 'нет'}" for c, ok in met.items()))
    say("Гипотеза", result["гипотеза"], "| решение:", result["решение"], f"({result['причина решения']})")

    # таблицы для сравнения
    bb, nn = numbers["baseline"], numbers["h1"]
    for d in (bb, nn):
        d["Recall@640 без размеченных соседей"] = d["без размеченных соседей: найдено"] / d["без размеченных соседей: незаконных"]
        d["Recall без двух больших схем"] = d["без двух больших схем: Recall"]
    overall_rows = [("Recall@640", "главная"), ("Recall без двух больших схем", "условие 3"),
                    ("Precision@100", "защитная"), ("Recall@640 без размеченных соседей", "защитная"),
                    ("PR-AUC", "вспомогательная"), ("ROC-AUC", "вспомогательная"),
                    ("Recall при P от 0,80", "вспомогательная"), ("Precision@640", "вспомогательная")]
    overall = pd.DataFrame([{"метрика": k, "роль": role, "baseline": bb[k], "H1": nn[k], "разность": nn[k] - bb[k]}
                            for k, role in overall_rows])

    boot_rows = []
    for unit, bt, sm in (("группа", boot_g, sum_g), ("транзакция", boot_t, sum_t)):
        for i, m in enumerate(ev.METRICS):
            boot_rows.append({"единица": unit, "метрика": m.replace("@k", "@640"),
                              "baseline: от": sm["от"][i], "baseline: до": sm["до"][i],
                              "H1: от": float(bt[f"H1: {m}"].quantile(0.025)), "H1: до": float(bt[f"H1: {m}"].quantile(0.975)),
                              "разность: от": sm["разность: от"][i], "разность: до": sm["разность: до"][i],
                              "доля повторов с ростом": sm["доля повторов с ростом"][i]})
    boot_table = pd.DataFrame(boot_rows)

    degree = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
    cuts = segment_cuts(y, nbh, gsize[vi], degree[vi], st, arrays["elliptic_copy_flag"].astype(bool)[vi])
    segments = segment_comparison(y, ids, scores["baseline"], scores["h1"], cuts)
    q_base, q_new = ev.in_first_k(scores["baseline"], ids, ev.K_VAL), ev.in_first_k(scores["h1"], ids, ev.K_VAL)
    trans = transitions(y, q_base, q_new)

    step_rows = []
    for t in STEPS:                       # условие 5: каждая модель в своих первых 640 местах общей очереди
        m_, ill = st == t, (st == t) & (y == 1)
        fb, fn = int((q_base & ill).sum()), int((q_new & ill).sum())
        step_rows.append({"шаг": t, "незаконных": int(ill.sum()), "найдено baseline": fb, "найдено H1": fn,
                          "разность": fn - fb, "не хуже baseline": "да" if fn >= fb else "нет",
                          "мест в первых 640 baseline": int((q_base & m_).sum()), "мест в первых 640 H1": int((q_new & m_).sum()),
                          "Recall baseline": fb / ill.sum(), "Recall H1": fn / ill.sum()})
    steps_df = pd.DataFrame(step_rows)
    assert steps_df["найдено H1"].tolist() == [nn["найдено по шагам"][str(t)] for t in STEPS]

    rk_b, rk_n = ranks(scores["baseline"], ids), ranks(scores["h1"], ids)
    frame = pd.DataFrame({"txId": ids, "шаг": st, "метка": y, "место baseline": rk_b, "место H1": rk_n,
                          "оценка baseline": scores["baseline"], "оценка H1": scores["h1"],
                          "Н": counts["ill"][vi], "З": counts["lic"][vi], "без метки": counts["unk"][vi],
                          "связей": degree[vi], "размер схемы": gsize[vi]})
    examples = example_table(frame, q_base, q_new)

    coef = pd.DataFrame({"признак": feature_names("h1", names) + ["свободный член"],
                         "блок": ["транзакция"] * len(names) + ["среднее соседей"] * len(names) + [""],
                         "коэффициент": np.r_[models["h1"].coef_[0], models["h1"].intercept_]})
    queue = pd.concat([ev.full_queue_composition(y_full[va], scores_all[m], tx[va], (100, 640)).assign(модель=name)
                       for m, name in (("baseline", "baseline"), ("h1", "H1"))], ignore_index=True)
    queue = queue[["модель", "первые", "без метки", "незаконных", "законных"]]

    tables = {"comparison_overall.csv": overall, "decision_rule.csv": rule, "bootstrap_h1.csv": boot_table,
              "segments_h1.csv": segments, "steps_h1.csv": steps_df, "transitions.csv": trans,
              "examples_h1.csv": examples, "coefficients_h1.csv": coef, "full_queue_h1.csv": queue}
    for name, df in tables.items():
        b.to_csv(df, results_dir / name)
    write_json(b.environment(), results_dir / "environment.json")
    code9 = {name: file_sha256(HERE / name) for name in CODE_LR9 if (HERE / name).exists()}
    summary = {
        "эксперимент": EXPERIMENT, "версия кода": VERSION, "признаки H1": FEATURES_VERSION,
        "план": {"файл": "experiment_plan.md", "sha256": plan_sha},
        "условия ЛР 8": {"файл": "../lab08/results/h1_conditions.json", "sha256": file_sha256(CONDITIONS),
                         "совпали": True},
        "данные": {"версия": "v2", "массивов сверено": int(len(check)), "транзакций с меткой на валидации": int(len(y)),
                   "незаконных": int(y.sum()), "транзакций валидации всего": int(len(va))},
        "утечки": leaks, "код (sha256)": {**code_sha, **code9},
        "модели": info, "бутстреп": {**ev.BOOT, "единица": "группа связанных незаконных или законная транзакция"},
        "числа": numbers,
        "разность Recall@640 по группам": {"от": sum_g["разность: от"][0], "до": sum_g["разность: до"][0],
                                            "доля повторов с ростом": sum_g["доля повторов с ростом"][0]},
        "правило": rule.assign(выполнено=rule["выполнено"].map({True: "да", False: "нет"})).to_dict("records"),
        **result,
        "тест": "не открывался",
        "файлы": sorted(tables) + ["environment.json"],
    }
    write_json(summary, results_dir / "summary.json")
    out.update({"правило": rule, "итог": result, "бутстреп по группам": boot_g, "бутстреп по транзакциям": boot_t,
                "таблицы": tables, "оценки": scores, "кадр": frame, "сегменты": cuts,
                "summary sha256": file_sha256(results_dir / "summary.json")})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Эксперимент E01 ЛР 9: признаки соседей (H1) против baseline ЛР 7")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--mode", choices=["both", "baseline", "h1"], default="both")
    parser.add_argument("--prepared", default=os.environ.get("AML_PREPARED_DIR"))
    parser.add_argument("--data", default=os.environ.get("AML_DATA_DIR"))
    parser.add_argument("--results", default=str(RESULTS))
    args = parser.parse_args(argv)
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Начало:", datetime.now().strftime("%d.%m.%Y %H:%M:%S"), "| режим:", args.mode)
    out = run(args.prepared, args.data, args.mode, args.results)
    if args.mode == "both":
        print("summary.json sha256:", out["summary sha256"])
    print("Конец:", datetime.now().strftime("%d.%m.%Y %H:%M:%S"))


if __name__ == "__main__":
    main()
