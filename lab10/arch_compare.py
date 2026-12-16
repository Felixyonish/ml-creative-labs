"""ЛР 10. Сравнение вариантов архитектуры на одном сценарии (план и правило выбора: comparison_plan.md).

А: логистическая регрессия на 165 признаках транзакции (baseline ЛР 7).
Б: та же модель и 165 средних признаков соседей по графу (H1, ЛР 9).
В: графовая нейросеть GraphSAGE из прототипа диссертации (gnn_sage.py).
Г (внешний сервис) не запускается: обязательные условия он не проходит, это видно без запуска.

Команды (из папки lab10, рядом папки lab05-lab09 этого репозитория):
  python arch_compare.py gnn [--seeds 1,2,3,4,5] [--periods P1,P2,P3,P4,P5]   обучить В, оценки в кэш (долго)
  python arch_compare.py run                                                  А и Б, сбор В, правило, таблицы
  python arch_compare.py repeat                                               повтор В на P5 с seed 1, время
Массивы версии v2: переменная AML_PREPARED_DIR (или AML_DATA_DIR с исходными CSV).
Кэш оценок В (это оценки отдельных транзакций, в репозиторий они не кладутся): переменная AML_LR10_CACHE,
по умолчанию папка lr10_cache рядом с папкой массивов v2.
"""
import argparse
import importlib.metadata as md
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import triu

HERE = Path(__file__).resolve().parent
for _lab in ("lab06", "lab07", "lab08", "lab09"):
    _path = str(HERE.parent / _lab)
    if _path not in sys.path:
        sys.path.insert(0, _path)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import baseline as b  # noqa: E402
import eval_v1 as ev  # noqa: E402
import experiment_h1 as h1  # noqa: E402
import metrics_v1 as mt  # noqa: E402
import prepare_v2 as p  # noqa: E402

VERSION = "arch_compare_v1"
PLAN = HERE / "comparison_plan.md"
PLAN_SHA256 = "efdd9a214bf687ed09832b73b46ad06304a76b33f42142cb9379b7798f3c7cf8"
LR9_SUMMARY = HERE.parent / "lab09" / "results" / "summary.json"
LR9_RULE = HERE.parent / "lab09" / "results" / "decision_rule.csv"
RESULTS = HERE / "results"
CODE_LR9 = {"eval_v1.py": HERE.parent / "lab08" / "eval_v1.py",
            "../lab07/metrics_v1.py": HERE.parent / "lab07" / "metrics_v1.py",
            "../lab07/baseline.py": HERE.parent / "lab07" / "baseline.py",
            "experiment_h1.py": HERE.parent / "lab09" / "experiment_h1.py"}
OWN_CODE = {"arch_compare.py": HERE / "arch_compare.py", "gnn_sage.py": HERE / "gnn_sage.py",
            "test_arch_compare.py": HERE / "test_arch_compare.py",
            "../lab06/prepare_v2.py": HERE.parent / "lab06" / "prepare_v2.py"}

# периоды из таблицы 2 плана: код, последний шаг обучения, шаги оценки
PERIODS = (("P1", 10, (11, 15)), ("P2", 15, (16, 20)), ("P3", 20, (21, 25)), ("P4", 25, (26, 30)),
           ("P5", 30, (31, 35)))
VALIDATION = "P5"
VARIANTS = {"А": "baseline", "Б": "h1"}
SEEDS = (1, 2, 3, 4, 5)
NEED_GAIN = 0.03                  # условие 1
TOL = ev.GUARD_TOLERANCE          # условия 4а и 4б, 0,03
MIN_STEPS = 4                     # условие 5: не хуже А хотя бы на 4 шагах из 5
MIN_SEEDS = 4                     # у В условие выполнено, если выполнено у 4 из 5 seeds
MIN_PERIODS = 3                   # кандидат проходит, если пройдено 3 периода из 5
CONDITIONS = ("1", "4а", "4б", "4в", "5")
CONDITION_NAMES = {"1": "прирост найденных не меньше 0,03 от числа незаконных",
                   "4а": "Precision@100 не ниже, чем у А, минус 0,03",
                   "4б": "Recall@k без размеченных соседей не ниже, чем у А, минус 0,03",
                   "4в": "утечек 0", "5": "не хуже А хотя бы на 4 шагах из 5"}
EDGE_KEEP = (0.75, 0.5)           # доля оставленных связей в проверке на неполном графе
EDGE_SEED = 7
REPEAT = ("P5", 1)


# ---------------------------------------------------------------- сверка входов

def file_sha256(path):
    return h1.file_sha256(path)


def check_inputs_unchanged():
    """План не менялся после фиксации, код признаков и метрик тот же, что в ЛР 9."""
    plan_sha = file_sha256(PLAN)
    if plan_sha != PLAN_SHA256:
        raise RuntimeError("comparison_plan.md изменен после фиксации: правило выбора нельзя менять")
    lr9 = json.loads(LR9_SUMMARY.read_text(encoding="utf-8"))
    code = {name: file_sha256(path) for name, path in CODE_LR9.items()}
    for name, sha in code.items():
        if lr9["код (sha256)"].get(name) != sha:
            raise RuntimeError(f"{name} отличается от кода, записанного в ЛР 9")
    return plan_sha, lr9, code


def load_scenario(prepared_dir=None, data_dir=None):
    """Данные v2 (load_v2 останавливается, если они изменились), признаки из списка ЛР 5, граф без направлений."""
    arrays, check, source = b.load_v2(prepared_dir, data_dir)
    names, cols = b.elliptic_features()
    with open(b.FEATURE_ROLES, encoding="utf-8") as fh:
        roles = json.load(fh)["elliptic"]
    y = arrays["elliptic_y"].astype(np.int64)
    step = arrays["elliptic_step"].astype(np.int64)
    src, dst = arrays["elliptic_edge_src"], arrays["elliptic_edge_dst"]
    n = len(y)
    counts = p.neighbour_counts(n, src, dst, y)          # метки соседей только для сегмента, не для моделей
    return {"массивов сверено": len(check), "источник": source, "признаки": names,
            "утечки": h1.leak_checks(arrays, names, roles),
            "X_nn": arrays["elliptic_X_nn"][:, cols], "X_raw": arrays["elliptic_X_raw"][:, cols],
            "y": y, "step": step, "tx": arrays["elliptic_txId"], "split": arrays["elliptic_split"],
            "src": src, "dst": dst, "n": n, "adj": h1.adjacency(n, src, dst),
            "без размеченных соседей": (counts["ill"] == 0) & (counts["lic"] == 0),
            "sha256 манифеста": file_sha256(b.MANIFEST_V2)}


# ---------------------------------------------------------------- периоды и признаки

def period_features(sc, t_end):
    """Признаки периода. P5: массив X_nn версии v2 (как в ЛР 7-9). P1-P4: та же обрезка по квантилям 0,1% и 99,9%
    и стандартизация функцией ЛР 6, но по транзакциям шагов обучения периода: будущие шаги на признаки не влияют."""
    if t_end == 30:
        return sc["X_nn"]
    return p.apply_clip_scale(sc["X_raw"], p.fit_clip_scale(sc["X_raw"], sc["step"] <= t_end))


def period_frame(sc, code, t_end, block):
    """Строки периода: обучение (с меткой, шаги до t_end), оценка (все транзакции шагов block и размеченные)."""
    y, step = sc["y"], sc["step"]
    if not 1 <= t_end < block[0] <= block[1] <= 35:
        raise ValueError("период должен идти после шагов обучения и не заходить в тест")
    in_block = (step >= block[0]) & (step <= block[1])
    eval_all = np.flatnonzero(in_block)
    eval_lab = np.flatnonzero(in_block & (y >= 0))
    if (sc["split"][eval_all] == b.SPLIT_CODE["test"]).any():
        raise RuntimeError("в периоде оценки оказались транзакции теста")
    return {"код": code, "t_end": t_end, "block": block, "train": np.flatnonzero((step <= t_end) & (y >= 0)),
            "eval_all": eval_all, "eval_lab": eval_lab, "at_lab": np.searchsorted(eval_all, eval_lab),
            "k": ev.workload(len(eval_lab)), "y": y[eval_lab], "ids": sc["tx"][eval_lab], "steps": step[eval_lab],
            "isolated": sc["без размеченных соседей"][eval_lab], "fit_rows": step <= t_end}


def period_row(sc, fr):
    s1 = inner_split(fr["t_end"])
    y = fr["y"]
    return {"период": fr["код"], "обучение": f"1-{fr['t_end']}", "оценка": f"{fr['block'][0]}-{fr['block'][1]}",
            "транзакций в оценке": len(fr["eval_all"]), "с меткой": len(y), "незаконных": int(y.sum()), "k": fr["k"],
            "потолок Recall@k": min(fr["k"], int(y.sum())) / int(y.sum()),
            "незаконных без размеченных соседей": int((fr["isolated"] & (y == 1)).sum()),
            "ранняя остановка В, шаги": f"{s1 + 1}-{fr['t_end']}" if s1 + 1 < fr["t_end"] else str(fr["t_end"])}


def inner_split(t_end, share=0.85):
    """То же правило прототипа, что gnn_sage.inner_split (здесь без torch): steps[int(len(steps) * 0,85)]."""
    steps = list(range(1, int(t_end) + 1))
    return steps[int(len(steps) * share)]


def fit_logreg(sc, fr, X, variant, keep_features=False):
    """А или Б на одном периоде: признаки, обучение на шагах до периода, оценки транзакций периода."""
    F, extra = h1.build_features(VARIANTS[variant], X, sc["src"], sc["dst"], fr["fit_rows"],
                                 np.r_[fr["train"], fr["eval_all"]])
    ntr = len(fr["train"])
    model, info = h1.fit_recorded(F[:ntr], sc["y"][fr["train"]])
    s_all = b.score(model, F[ntr:])
    out = {"модель": model, "оценки всех": s_all, "оценки": s_all[fr["at_lab"]], "сошелся": info["сошелся"],
           "итераций": info["итераций"], "признаков": F.shape[1], "отпечаток модели": b.model_fingerprint(model),
           "отпечаток оценок": h1.array_fingerprint(s_all[fr["at_lab"]])}
    if variant == "Б":
        out["параметры"] = extra["параметры"]
    if keep_features:
        out["F оценки"] = F[ntr:]
    return out


# ---------------------------------------------------------------- числа и условия

def period_numbers(fr, scores):
    """Числа одной модели на одном периоде по спецификации ЛР 8 (нагрузка k периода)."""
    y, ids, k = fr["y"], fr["ids"], fr["k"]
    s = np.asarray(scores, dtype=np.float64)
    q = ev.in_first_k(s, ids, k)
    main = ev.period_metrics(y, s, ids, k)
    iso = fr["isolated"] & (y == 1)
    order = mt.queue_order(s, ids)
    t0, t1 = fr["block"]
    return {"k": main["k"], "найдено": main["найдено"], "незаконных": main["незаконных"],
            "Recall@k": main["Recall@k"], "Precision@k": main["Precision@k"],
            "Precision@100": mt.top_k(y, s, ids, ev.K_TOP)["precision"],
            "без соседей: найдено": int(q[iso].sum()), "без соседей: незаконных": int(iso.sum()),
            "по шагам": {str(t): int((q & (y == 1) & (fr["steps"] == t)).sum()) for t in range(t0, t1 + 1)},
            "PR-AUC": mt.average_precision(y, s), "ROC-AUC": mt.roc_auc(y, s),
            "равные оценки на границе k": bool(k < len(s) and s[order[k - 1]] == s[order[k]])}


def period_conditions(base, cand, leaks, ok=True):
    """Условия таблицы 4 плана для одного запуска кандидата против А. ok=False (не сошлось, NaN): ни одного условия."""
    need = base["найдено"] + math.ceil(round(NEED_GAIN * base["незаконных"], 9))
    if not ok or cand is None:
        return {**{c: False for c in CONDITIONS}, "нужно найти": need, "шагов не хуже": 0}
    iso_n = base["без соседей: незаконных"]
    steps_ok = sum(cand["по шагам"][t] >= base["по шагам"][t] for t in base["по шагам"])
    return {"1": cand["найдено"] >= need,
            "4а": cand["Precision@100"] >= base["Precision@100"] - TOL - 1e-12,
            "4б": cand["без соседей: найдено"] / iso_n >= base["без соседей: найдено"] / iso_n - TOL - 1e-12,
            "4в": leaks == 0, "5": steps_ok >= MIN_STEPS, "нужно найти": need, "шагов не хуже": steps_ok}


def aggregate_seeds(per_seed, min_seeds=MIN_SEEDS):
    """Для В: условие на периоде выполнено, если оно выполнено не меньше чем у min_seeds запусков."""
    counts = {c: int(sum(bool(r[c]) for r in per_seed)) for c in CONDITIONS}
    return {c: counts[c] >= min_seeds for c in CONDITIONS}, counts


def period_passed(met):
    return all(bool(met[c]) for c in CONDITIONS)


def decide(candidate, passed, leaks_any):
    """Таблица 6 плана: первая подходящая строка для кандидата. passed: сколько периодов из 5 пройдено."""
    if candidate not in ("Б", "В"):
        raise ValueError(f"неизвестный кандидат: {candidate}")
    if leaks_any:
        return "не включать", "утечки"
    if candidate == "Б":
        if passed >= MIN_PERIODS:
            return "включить в ядро", f"пройдено {passed} периодов из 5; А остается резервным режимом"
        return "не включать", f"пройдено {passed} периодов из 5, нужно не меньше {MIN_PERIODS}"
    if passed >= MIN_PERIODS:
        return ("следующий кандидат в ядро",
                f"пройдено {passed} периодов из 5; ядром станет только после компонента объяснений (О4)")
    return "не включать в alpha", f"пройдено {passed} периодов из 5, нужно не меньше {MIN_PERIODS}"


def core_choice(decision_b):
    return "Б" if decision_b[0] == "включить в ядро" else "А"


# ---------------------------------------------------------------- неполный граф и объяснения

def edge_pairs(sc, block):
    """Неповторяющиеся пары связанных транзакций (i < j) внутри шагов block."""
    up = triu(sc["adj"], k=1).tocoo()
    st = sc["step"][up.row]
    m = (st >= block[0]) & (st <= block[1])
    return up.row[m].astype(np.int64), up.col[m].astype(np.int64)


def reduced_graphs(sc, block, keeps=EDGE_KEEP, seed=EDGE_SEED):
    """Матрицы соседства шагов block, где оставлена доля keep связей. Связи убираются в одном случайном порядке,
    поэтому убранные при 25% входят в убранные при 50%."""
    i, j = edge_pairs(sc, block)
    order = np.random.default_rng(seed).permutation(len(i))
    out = {}
    for keep in keeps:
        kept = np.ones(len(i), dtype=bool)
        kept[order[:int(round((1 - keep) * len(i)))]] = False
        out[f"{int(round(keep * 100))}%"] = h1.adjacency(sc["n"], i[kept], j[kept])
    return out


def neighbour_block(adj, X, rows, params):
    """Средние соседей Б для строк rows по матрице adj, стандартизованные параметрами обучения.
    У строки без соседей блок равен 0 (среднее обучения). Возвращает блок и число соседей."""
    X = np.asarray(X, dtype=np.float64)
    part = adj[np.asarray(rows, dtype=np.int64)]
    degree = np.asarray(part.sum(axis=1)).ravel()
    Z = np.zeros((len(rows), X.shape[1]))
    has = degree > 0
    Z[has] = (np.asarray(part[has] @ X) / degree[has, None] - params["mean"]) / params["std"]
    return Z, degree


def explanation_check(model, F, first):
    """Объяснение А и Б: вклад признака = коэффициент × значение. Сумма вкладов и свободного члена должна дать
    логит модели. first: строки первых мест очереди, для них считается доля вклада блока соседей (у Б)."""
    F = np.asarray(F, dtype=np.float64)
    contrib = b.contributions(model, F)
    err = float(np.abs(contrib.sum(axis=1) + model.intercept_[0] - model.decision_function(F)).max())
    out = {"признаков": F.shape[1], "наибольшее расхождение с логитом": err, "совпадает до 1e-9": err < 1e-9}
    if F.shape[1] > 165:
        a = np.abs(contrib[first])
        out["доля блока соседей во вкладе, медиана по первым местам"] = float(np.median(a[:, 165:].sum(1) / a.sum(1)))
    return out


# ---------------------------------------------------------------- вариант В: обучение и кэш

def cache_dir(prepared_dir=None, cache=None):
    if cache:
        return Path(cache)
    if os.environ.get("AML_LR10_CACHE"):
        return Path(os.environ["AML_LR10_CACHE"])
    base = prepared_dir or os.environ.get("AML_PREPARED_DIR")
    if not base:
        raise FileNotFoundError("не задана папка кэша В: AML_LR10_CACHE или AML_PREPARED_DIR")
    return Path(base).resolve().parent / "lr10_cache"


def gnn_identity():
    """Что должно совпасть у кэша В и текущего кода: план и файл gnn_sage.py (в нем и настройки сети)."""
    return {"план sha256": PLAN_SHA256, "sha256 gnn_sage.py": file_sha256(HERE / "gnn_sage.py")}


def labels_until(sc, t_end):
    """Метки только шагов обучения: метки периода оценки и теста в сеть не передаются вообще."""
    return np.where(sc["step"] <= t_end, sc["y"], -1)


def run_gnn(prepared_dir=None, data_dir=None, seeds=SEEDS, periods=None, cache=None, quiet=False):
    """Обучение В на периодах и seeds; оценки транзакций периода и сведения об обучении пишутся в кэш."""
    import gnn_sage as g
    import torch
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    check_inputs_unchanged()
    sc = load_scenario(prepared_dir, data_dir)
    if sc["утечки"]["утечек"]:
        raise RuntimeError("проверка утечек не пройдена")
    cdir = cache_dir(prepared_dir, cache)
    cdir.mkdir(parents=True, exist_ok=True)
    ident = gnn_identity()
    for code, t_end, block in PERIODS:
        if periods and code not in periods:
            continue
        X = period_features(sc, t_end)
        fr = period_frame(sc, code, t_end, block)
        extra = reduced_graphs(sc, block) if code == VALIDATION else {}
        y_train = labels_until(sc, t_end)
        for seed in seeds:
            res = g.fit_period(X, y_train, sc["step"], sc["adj"], t_end, block, seed, extra)
            if not np.array_equal(res["узлы оценки"], fr["eval_all"]):
                raise RuntimeError("узлы оценки В не совпали с периодом")
            s_lab = res["оценки"][fr["at_lab"]]
            info = {**ident, "период": code, "seed": int(seed), "сбой": res["сбой"],
                    "sha256 манифеста": sc["sha256 манифеста"], "настройки В": g.CONFIG,
                    "последний шаг этапа 1": res["последний шаг этапа 1"],
                    "узлов: этап 1": res["узлов: этап 1"], "узлов: остановка": res["узлов: остановка"],
                    "узлов: этап 2": res["узлов: этап 2"], "параметров": g.n_parameters(res["модель"]),
                    "эпох этапа 1": res["этап 1"]["эпох пройдено"], "лучшая эпоха": res["этап 1"]["лучшая эпоха"],
                    "лучшая потеря остановки": res["этап 1"]["лучшая потеря остановки"],
                    "эпох этапа 2": res["этап 2"]["эпох пройдено"],
                    "последняя потеря этапа 2": res["этап 2"]["последняя потеря обучения"],
                    "отпечаток оценок": h1.array_fingerprint(s_lab), "время": res["время"],
                    "потоков": torch.get_num_threads(), "torch": torch.__version__}
            stem = cdir / f"{code}_s{seed}"
            arrays = {"scores": res["оценки"], "nodes": res["узлы оценки"],
                      "loss1": np.asarray(res["этап 1"]["потеря обучения"]),
                      "stop1": np.asarray(res["этап 1"]["потеря остановки"]),
                      "loss2": np.asarray(res["этап 2"]["потеря обучения"])}
            arrays.update({f"keep_{name}": v for name, v in res["оценки на измененном графе"].items()})
            np.savez(str(stem) + ".tmp.npz", **arrays)
            os.replace(str(stem) + ".tmp.npz", str(stem) + ".npz")
            h1.write_json(info, str(stem) + ".json")
            say(f"В {code} seed {seed}: эпох этапа 1 {info['эпох этапа 1']}, лучшая {info['лучшая эпоха']}, "
                f"этап 2 {info['эпох этапа 2']}, сбой: {'да' if info['сбой'] else 'нет'}, "
                f"{sum(res['время'].values()):.0f} с")
            del res
    return cdir


def load_gnn_run(cdir, code, seed, fr, ident):
    """Оценки В из кэша с проверкой, что кэш получен этим кодом, этим планом и на этом периоде."""
    stem = Path(cdir) / f"{code}_s{seed}"
    if not (Path(str(stem) + ".npz").exists() and Path(str(stem) + ".json").exists()):
        raise FileNotFoundError(f"нет запуска В {code} seed {seed}: сначала python arch_compare.py gnn")
    info = json.loads(Path(str(stem) + ".json").read_text(encoding="utf-8"))
    for key, value in ident.items():
        if info.get(key) != value:
            raise RuntimeError(f"кэш В {code} seed {seed} получен с другим «{key}»: запустите gnn заново")
    z = np.load(str(stem) + ".npz")
    if not np.array_equal(z["nodes"], fr["eval_all"]):
        raise RuntimeError(f"кэш В {code} seed {seed}: другие транзакции периода")
    s_lab = z["scores"][fr["at_lab"]]
    if h1.array_fingerprint(s_lab) != info["отпечаток оценок"]:
        raise RuntimeError(f"кэш В {code} seed {seed}: оценки не совпали со своим отпечатком")
    failed = bool(info["сбой"]) or not np.isfinite(s_lab).all()
    return {"оценки": s_lab, "оценки всех": z["scores"], "сбой": failed, "info": info,
            "измененный граф": {k[5:]: z[k] for k in z.files if k.startswith("keep_")}}


# ---------------------------------------------------------------- основной запуск

def _num_row(code, variant, seed, nums, extra):
    row = {"период": code, "вариант": variant, "seed": seed if seed is not None else ""}
    if nums is None:
        row.update({"сбой": True})
        return {**row, **extra}
    row.update({"k": nums["k"], "незаконных": nums["незаконных"], "найдено": nums["найдено"],
                "Recall@k": nums["Recall@k"], "Precision@k": nums["Precision@k"], "Precision@100": nums["Precision@100"],
                "без соседей: найдено": nums["без соседей: найдено"],
                "без соседей: незаконных": nums["без соседей: незаконных"]})
    for i, (t, v) in enumerate(nums["по шагам"].items(), start=1):
        row[f"шаг {i} ({t}): найдено"] = v
    row.update({"PR-AUC": nums["PR-AUC"], "ROC-AUC": nums["ROC-AUC"],
                "равные оценки на границе k": nums["равные оценки на границе k"], "сбой": False})
    return {**row, **extra}


def to_csv(df, path):
    df.round(6).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def environment():
    env = b.environment()
    try:
        import torch
        import torch_geometric
        env.update({"torch": torch.__version__, "torch_geometric": torch_geometric.__version__})
    except ImportError:
        env.update({"torch": "не установлен", "torch_geometric": "не установлен"})
    import matplotlib
    env["matplotlib"] = matplotlib.__version__
    return env


def run(prepared_dir=None, data_dir=None, cache=None, results_dir=RESULTS, quiet=False):
    """А и Б на пяти периодах, В из кэша, условия, правило выбора, проверки на P5. Таблицы в results_dir."""
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    plan_sha, lr9, code_sha = check_inputs_unchanged()
    sc = load_scenario(prepared_dir, data_dir)
    leaks = sc["утечки"]["утечек"]
    cdir = cache_dir(prepared_dir, cache)
    ident = gnn_identity()
    lr9_models = lr9["модели"]

    period_rows, run_rows, rule_rows, train_rows = [], [], [], []
    numbers, passed, p5 = {}, {"Б": 0, "В": 0}, {}
    for code, t_end, block in PERIODS:
        X = period_features(sc, t_end)
        fr = period_frame(sc, code, t_end, block)
        period_rows.append(period_row(sc, fr))
        res = {v: fit_logreg(sc, fr, X, v, keep_features=(code == VALIDATION)) for v in VARIANTS}
        nums = {v: period_numbers(fr, res[v]["оценки"]) for v in VARIANTS}
        gnn = [load_gnn_run(cdir, code, seed, fr, ident) for seed in SEEDS]
        nums_c = [None if r["сбой"] else period_numbers(fr, r["оценки"]) for r in gnn]
        ok_a = res["А"]["сошелся"]
        cond_b = period_conditions(nums["А"], nums["Б"], leaks, ok=ok_a and res["Б"]["сошелся"])
        cond_c = [period_conditions(nums["А"], nc, leaks, ok=ok_a and nc is not None) for nc in nums_c]
        met_c, counts_c = aggregate_seeds(cond_c)
        met_b = {c: cond_b[c] for c in CONDITIONS}
        passed["Б"] += period_passed(met_b)
        passed["В"] += period_passed(met_c)
        numbers[code] = {"А": nums["А"], "Б": nums["Б"], "В": nums_c}

        for v in VARIANTS:
            run_rows.append(_num_row(code, v, None, nums[v], {"итераций или эпох": res[v]["итераций"],
                                                              "сошелся": res[v]["сошелся"],
                                                              "отпечаток оценок": res[v]["отпечаток оценок"][:16]}))
        for seed, r, nc in zip(SEEDS, gnn, nums_c):
            run_rows.append(_num_row(code, "В", seed, nc, {"итераций или эпох": r["info"]["эпох этапа 2"],
                                                           "сошелся": not r["сбой"],
                                                           "отпечаток оценок": r["info"]["отпечаток оценок"][:16]}))
            train_rows.append({"период": code, "seed": seed, "последний шаг этапа 1": r["info"]["последний шаг этапа 1"],
                               "эпох этапа 1": r["info"]["эпох этапа 1"], "лучшая эпоха": r["info"]["лучшая эпоха"],
                               "лучшая потеря остановки": r["info"]["лучшая потеря остановки"],
                               "эпох этапа 2": r["info"]["эпох этапа 2"],
                               "последняя потеря этапа 2": r["info"]["последняя потеря этапа 2"], "сбой": r["сбой"]})
        for c in CONDITIONS:
            rule_rows.append({"период": code, "кандидат": "Б", "условие": c, "что проверяется": CONDITION_NAMES[c],
                              "выполнено": bool(cond_b[c]), "seeds с условием": ""})
            rule_rows.append({"период": code, "кандидат": "В", "условие": c, "что проверяется": CONDITION_NAMES[c],
                              "выполнено": bool(met_c[c]), "seeds с условием": f"{counts_c[c]} из {len(SEEDS)}"})
        rule_rows.append({"период": code, "кандидат": "Б", "условие": "итог", "что проверяется": "период пройден",
                          "выполнено": period_passed(met_b), "seeds с условием": ""})
        rule_rows.append({"период": code, "кандидат": "В", "условие": "итог", "что проверяется": "период пройден",
                          "выполнено": period_passed(met_c), "seeds с условием": ""})
        say(f"{code}: А {nums['А']['найдено']}, Б {nums['Б']['найдено']}, "
            f"В {[None if nc is None else nc['найдено'] for nc in nums_c]} из {nums['А']['незаконных']} "
            f"(k {fr['k']}); Б пройден: {period_passed(met_b)}, В пройден: {period_passed(met_c)}")
        if code == VALIDATION:
            p5 = {"fr": fr, "X": X, "res": res, "gnn": gnn, "nums": nums, "nums_c": nums_c}
        else:
            del res

    decision = {c: decide(c, passed[c], leaks > 0) for c in ("Б", "В")}
    core = core_choice(decision["Б"])
    say("Пройдено периодов:", passed, "| решение Б:", decision["Б"][0], "| решение В:", decision["В"][0],
        "| ядро alpha:", core)

    checks, lr9_rule, robust, explain = validation_checks(sc, p5, lr9_models, leaks)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    to_csv(pd.DataFrame(period_rows), results_dir / "periods.csv")
    to_csv(pd.DataFrame(run_rows), results_dir / "runs.csv")
    to_csv(pd.DataFrame(rule_rows), results_dir / "period_rule.csv")
    to_csv(pd.DataFrame(train_rows), results_dir / "gnn_training.csv")
    to_csv(lr9_rule, results_dir / "lr9_rule_p5.csv")
    to_csv(robust, results_dir / "robustness.csv")
    to_csv(pd.DataFrame(explain), results_dir / "explain_check.csv")
    h1.write_json(environment(), results_dir / "environment.json")

    summary = {
        "версия кода": VERSION, "план": {"файл": PLAN.name, "sha256": plan_sha},
        "код ЛР 7-9 (sha256), совпал с ЛР 9": code_sha,
        "код ЛР 10 (sha256)": {name: file_sha256(path) for name, path in OWN_CODE.items() if path.exists()},
        "данные": {"версия": "v2", "sha256 манифеста": sc["sha256 манифеста"], "массивов сверено": sc["массивов сверено"]},
        "утечки": sc["утечки"], "периоды": period_rows,
        "В": {**ident, "seeds": list(SEEDS), "настройки": p5["gnn"][0]["info"]["настройки В"]},
        "числа": numbers, "пройдено периодов из 5": passed,
        "решение": {c: {"решение": d[0], "причина": d[1]} for c, d in decision.items()}, "ядро alpha": core,
        "проверки на P5": checks, "тест": "не открывался",
        "файлы": ["periods.csv", "runs.csv", "period_rule.csv", "gnn_training.csv", "lr9_rule_p5.csv",
                  "robustness.csv", "explain_check.csv", "environment.json"],
    }
    h1.write_json(summary, results_dir / "summary.json")
    summary["sha256 summary.json"] = file_sha256(results_dir / "summary.json")
    return {"summary": summary, "numbers": numbers, "passed": passed, "decision": decision, "core": core,
            "checks": checks, "p5": p5, "sc": sc}


def validation_checks(sc, p5, lr9_models, leaks):
    """P5: совпадение А и Б с ЛР 9, правило ЛР 9 для Б и В, неполный граф, точность объяснений."""
    fr, X, res, gnn, nums, nums_c = (p5[k] for k in ("fr", "X", "res", "gnn", "nums", "nums_c"))
    checks = {"А совпала с ЛР 9": res["А"]["отпечаток модели"] == lr9_models["baseline"]["отпечаток модели"]
              and res["А"]["отпечаток оценок"] == lr9_models["baseline"]["отпечаток оценок валидации"],
              "Б совпала с ЛР 9": res["Б"]["отпечаток модели"] == lr9_models["h1"]["отпечаток модели"]
              and res["Б"]["отпечаток оценок"] == lr9_models["h1"]["отпечаток оценок валидации"]}
    if not (checks["А совпала с ЛР 9"] and checks["Б совпала с ЛР 9"]):
        raise RuntimeError("А или Б на P5 не совпали с ЛР 9: проверить версии библиотек и данные")
    # P1-P4 пересчитывают масштаб из X_raw (float32); на шагах 1-30 это должно совпасть с X_nn версии v2
    recomputed = p.apply_clip_scale(sc["X_raw"], p.fit_clip_scale(sc["X_raw"], sc["step"] <= 30))
    # X_raw хранится в float32, поэтому расхождения порядка 1e-5 ожидаемы; больше 1e-3 уже другое значение признака
    diff = np.abs(recomputed.astype(np.float64) - sc["X_nn"].astype(np.float64)).max(axis=0)
    off = np.flatnonzero(diff > 1e-3)
    checks["пересчет масштаба против X_nn: признаки с расхождением больше 0,001"] = {
        sc["признаки"][i]: {"значения в X_nn": [float(v) for v in np.unique(sc["X_nn"][:, i])[:3]],
                            "значения при пересчете": [float(v) for v in np.unique(recomputed[:, i])[:3]]} for i in off}
    checks["пересчет масштаба против X_nn: наибольшее расхождение в остальных признаках"] = float(
        f"{np.delete(diff, off).max():.1e}")
    del recomputed

    # правило ЛР 9 (условия 1-5) на P5: Б должна повторить таблицу ЛР 9, для В по каждому seed
    y, ids, steps = fr["y"], fr["ids"], fr["steps"]
    comp, gsize = b.illicit_groups(sc["y"], sc["src"], sc["dst"])
    big = gsize[fr["eval_lab"]] >= 10
    pair = {"А": res["А"]["оценки"], "Б": res["Б"]["оценки"]}
    pair.update({f"В{seed}": r["оценки"] for seed, r in zip(SEEDS, gnn) if not r["сбой"]})
    boot = ev.paired_bootstrap(y, pair, ids, ev.bootstrap_units(y, comp[fr["eval_lab"]]))
    base = h1.model_numbers(y, pair["А"], ids, fr["isolated"], big, steps)
    tables = []
    for name in pair:
        if name == "А":
            continue
        low = float(ev.bootstrap_summary(boot, "А", name)["разность: от"][0])
        t = h1.rule_table(base, h1.model_numbers(y, pair[name], ids, fr["isolated"], big, steps), low, leaks)
        tables.append(t.rename(columns={"baseline": "А", "H1": "кандидат"}).assign(кандидат_код=name))
    lr9_rule = pd.concat(tables, ignore_index=True)
    lr9_rule = lr9_rule[["кандидат_код"] + [c for c in lr9_rule.columns if c != "кандидат_код"]]
    lr9_rule = lr9_rule.rename(columns={"кандидат_код": "вариант"})
    old = pd.read_csv(LR9_RULE, encoding="utf-8")
    mine = lr9_rule[lr9_rule["вариант"] == "Б"]["выполнено"].astype(bool).tolist()
    checks["правило ЛР 9 для Б повторилось"] = mine == [str(v) == "True" for v in old["выполнено"]]
    if not checks["правило ЛР 9 для Б повторилось"]:
        raise RuntimeError("таблица правила ЛР 9 для Б не повторилась")

    # неполный граф: доля транзакций без соседей и числа А, Б, В
    rows = []
    full = {"100%": sc["adj"]}
    full.update(reduced_graphs(sc, fr["block"]))
    model_b, params = res["Б"]["модель"], res["Б"]["параметры"]
    for level, adj in full.items():
        Z, degree = neighbour_block(adj, X, fr["eval_all"], params)
        F = np.hstack([np.asarray(X[fr["eval_all"]], dtype=np.float64), Z])
        if level == "100%":
            same = float(np.abs(F - res["Б"]["F оценки"]).max())
            checks["блок соседей Б пересчитан без расхождений"] = same == 0.0
            if same != 0.0:
                raise RuntimeError("пересчет блока соседей Б разошелся с признаками ЛР 9")
        s_b = b.score(model_b, F)[fr["at_lab"]]
        nb = period_numbers(fr, s_b)
        c_found, c_p100 = [], []
        for r in gnn:
            if r["сбой"]:
                continue
            s_c = r["оценки"] if level == "100%" else r["измененный граф"][level][fr["at_lab"]]
            nc = period_numbers(fr, s_c)
            c_found.append(nc["найдено"])
            c_p100.append(nc["Precision@100"])
        rows.append({"связей оставлено": level, "транзакций без соседей": float((degree == 0).mean()),
                     "с меткой без соседей": float((degree[fr["at_lab"]] == 0).mean()),
                     "А: найдено": nums["А"]["найдено"], "А: Precision@100": nums["А"]["Precision@100"],
                     "Б: найдено": nb["найдено"], "Б: Precision@100": nb["Precision@100"],
                     "В: найдено, медиана": float(np.median(c_found)), "В: найдено, от": min(c_found),
                     "В: найдено, до": max(c_found), "В: Precision@100, медиана": float(np.median(c_p100)),
                     "незаконных": nums["А"]["незаконных"]})
    robust = pd.DataFrame(rows)

    # объяснения А и Б: точность вкладов и доля блока соседей у первых 640
    explain = []
    for v in VARIANTS:
        F_lab = res[v]["F оценки"][fr["at_lab"]]
        first = ev.in_first_k(res[v]["оценки"], ids, fr["k"])
        explain.append({"вариант": v, **explanation_check(res[v]["модель"], F_lab, first)})
    explain.append({"вариант": "В", "признаков": 165, "наибольшее расхождение с логитом": float("nan"),
                    "совпадает до 1e-9": False})
    return checks, lr9_rule, robust, explain


# ---------------------------------------------------------------- повтор В и замер времени

def _median_time(fn, repeats=5):
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


def _dist_size(name, seen=None):
    """Объем установленного пакета и его обязательных зависимостей, МБ (по записям RECORD)."""
    seen = set() if seen is None else seen
    key = re.sub(r"[-_.]+", "-", name).lower()
    if key in seen:
        return 0.0
    seen.add(key)
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return 0.0
    size = sum((f.size or 0) for f in (dist.files or [])) / 2 ** 20
    for req in dist.requires or []:
        if "extra ==" in req:
            continue
        dep = re.split(r"[\s;<>=!~\[(]", req.strip(), maxsplit=1)[0]
        if dep:
            size += _dist_size(dep, seen)
    return size


def run_repeat(prepared_dir=None, data_dir=None, cache=None, results_dir=RESULTS, quiet=False):
    """Повтор В на P5 с seed 1 отдельным последовательным запуском и замер времени А, Б и В на P5."""
    import gnn_sage as g
    import torch
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    check_inputs_unchanged()
    sc = load_scenario(prepared_dir, data_dir)
    code, seed = REPEAT
    t_end, block = next((t, bl) for c, t, bl in PERIODS if c == code)
    fr = period_frame(sc, code, t_end, block)
    X = period_features(sc, t_end)
    cached = load_gnn_run(cache_dir(prepared_dir, cache), code, seed, fr, gnn_identity())
    res = g.fit_period(X, labels_until(sc, t_end), sc["step"], sc["adj"], t_end, block, seed)
    same = h1.array_fingerprint(res["оценки"][fr["at_lab"]]) == cached["info"]["отпечаток оценок"]
    say(f"Повтор В {code} seed {seed}: отпечаток оценок совпал: {'да' if same else 'нет'}")
    model_c = res["модель"]
    xe = torch.from_numpy(np.ascontiguousarray(X[fr["eval_all"]], dtype=np.float32))
    ids_all = sc["tx"][fr["eval_all"]]

    timing = [{"вариант": "В", "что": "обучение: этап 1 (выбор числа эпох)", "секунд": res["время"]["этап 1, с"]},
              {"вариант": "В", "что": "обучение: этап 2", "секунд": res["время"]["этап 2, с"]},
              {"вариант": "В", "что": "очередь периода 31-35",
               "секунд": _median_time(lambda: mt.queue_order(g.score(model_c, xe, g.subgraph_edges(sc["adj"],
                                                                                                    fr["eval_all"])),
                                                             ids_all))}]
    for v in VARIANTS:
        t0 = time.perf_counter()
        r = fit_logreg(sc, fr, X, v)
        fit_time = time.perf_counter() - t0
        model = r["модель"]
        rows = fr["eval_all"]

        def queue(model=model, v=v, r=r):
            F = np.asarray(X[rows], dtype=np.float64)
            if v == "Б":
                F = np.hstack([F, neighbour_block(sc["adj"], X, rows, r["параметры"])[0]])
            return mt.queue_order(b.score(model, F), ids_all), F

        order, F_all = queue()

        def explain(model=model, F_all=F_all, order=order):
            top = order[:fr["k"]]
            contrib = b.contributions(model, F_all[top])
            return np.argsort(-np.abs(contrib), axis=1)[:, :3]

        timing += [{"вариант": v, "что": "признаки и обучение на шагах 1-30", "секунд": fit_time},
                   {"вариант": v, "что": "очередь периода 31-35", "секунд": _median_time(queue)},
                   {"вариант": v, "что": "объяснение первых 640: три главных признака", "секунд": _median_time(explain)}]
    timing = pd.DataFrame(timing)
    timing["секунд"] = timing["секунд"].round(3)

    seen = set()
    size_ab = sum(_dist_size(d, seen) for d in ("numpy", "scipy", "scikit-learn", "pandas"))
    size_c = size_ab + _dist_size("torch", seen) + _dist_size("torch_geometric", seen)
    resources = pd.DataFrame([
        {"вариант": "А", "обучаемых параметров": 166, "библиотеки": "numpy, scipy, scikit-learn, pandas",
         "объем библиотек с зависимостями, МБ": round(size_ab)},
        {"вариант": "Б", "обучаемых параметров": 331, "библиотеки": "те же",
         "объем библиотек с зависимостями, МБ": round(size_ab)},
        {"вариант": "В", "обучаемых параметров": g.n_parameters(model_c),
         "библиотеки": "те же, PyTorch, PyTorch Geometric", "объем библиотек с зависимостями, МБ": round(size_c)}])

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    to_csv(timing, results_dir / "timing.csv")
    to_csv(resources, results_dir / "resources.csv")
    h1.write_json({"период": code, "seed": seed, "отпечаток оценок совпал": same,
                   "отпечаток оценок": cached["info"]["отпечаток оценок"],
                   "эпох этапа 1": res["этап 1"]["эпох пройдено"], "лучшая эпоха": res["этап 1"]["лучшая эпоха"],
                   "потоков": torch.get_num_threads(), "процессор": platform.processor() or platform.machine()},
                  results_dir / "repeat_gnn.json")
    return {"совпал": same, "время": timing, "ресурсы": resources}


def main(argv=None):
    ap = argparse.ArgumentParser(description="ЛР 10: сравнение вариантов архитектуры на одном сценарии")
    ap.add_argument("command", choices=("gnn", "run", "repeat"))
    ap.add_argument("--prepared", default=os.environ.get("AML_PREPARED_DIR"), help="папка массивов версии v2")
    ap.add_argument("--data", default=os.environ.get("AML_DATA_DIR"), help="папка исходных CSV, если массивов нет")
    ap.add_argument("--cache", default=None, help="папка кэша оценок В")
    ap.add_argument("--results", default=str(RESULTS), help="куда писать таблицы")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="seeds для команды gnn")
    ap.add_argument("--periods", default=",".join(c for c, _, _ in PERIODS), help="периоды для команды gnn")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.command == "gnn":
        seeds = tuple(int(s) for s in a.seeds.split(","))
        if not set(seeds) <= set(SEEDS):
            raise SystemExit("seeds должны быть из плана: 1-5")
        run_gnn(a.prepared, a.data, seeds, set(a.periods.split(",")), a.cache)
    elif a.command == "run":
        run(a.prepared, a.data, a.cache, a.results)
    else:
        run_repeat(a.prepared, a.data, a.cache, a.results)


if __name__ == "__main__":
    main()
