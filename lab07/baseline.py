"""Baseline проекта AML GNN + XAI (ЛР 7): логистическая регрессия на признаках транзакции, без графа.

Запуск из папки lab07:
    python baseline.py run                        обучение, оценка на валидации, все таблицы в results/
    python baseline.py queue --step 33 --top 10   первые транзакции очереди одного шага валидации

Где лежат данные, задают переменные окружения или ключи --prepared и --data:
    AML_PREPARED_DIR   подготовленные массивы версии v2 из ЛР 6 (папка prepared_v2);
    AML_DATA_DIR       исходные CSV: если массивов нет, версия v2 собирается кодом ЛР 6 (prepare_v2.py).
Оценки по каждой транзакции сохраняются вне репозитория (папка baseline_v1 рядом с данными), потому что
производные данных Elliptic по лицензии не публикуются.

Части модуля: загрузка и сверка данных, представление, модель, очередь, оценка, подборка случаев.
Метки теста заменяются на -1 сразу после загрузки, тестовые транзакции не оцениваются.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
LAB05, LAB06 = HERE.parent / "lab05", HERE.parent / "lab06"
for folder in (HERE, LAB06):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
import metrics_v1 as mt  # noqa: E402
import prepare_v2 as p  # noqa: E402  (код версии данных и правило разметчика из ЛР 6)

VERSION = "baseline_v1"
MANIFEST_V2 = LAB06 / "artifacts" / "prepared_v2_manifest.json"
FEATURE_ROLES = LAB05 / "artifacts" / "feature_roles_v2.json"
PAYSIM_CSV = "PS_20174392719_1491204439457_log.csv"
SPLIT_CODE = {"train": 0, "val": 1, "test": 2, "stress": 3}
RULE_WORKLOAD_LR6 = 388   # столько размеченных транзакций валидации правило ЛР 6 передает на проверку

# Все условия запуска в одном месте: по ним считается хеш настроек
SETTINGS = {
    "версия": VERSION,
    "данные": {"версия": "v2", "манифест": "lab06/artifacts/prepared_v2_manifest.json",
               "список признаков": "lab05/artifacts/feature_roles_v2.json"},
    "модель": {"класс": "sklearn.linear_model.LogisticRegression", "регуляризация": "L2 (по умолчанию)",
               "C": 1.0, "solver": "lbfgs", "tol": 1e-10, "max_iter": 20000, "class_weight": None,
               "fit_intercept": True},
    "elliptic": {"признаки": "165 признаков транзакции, массив X_nn: обрезка по квантилям 0,1% и 99,9% и "
                             "стандартизация по шагам 1-30",
                 "обучение": "шаги 1-30, только транзакции с меткой",
                 "оценка": "шаги 31-35, только транзакции с меткой",
                 "граф": "моделью не используется, только для разбора ошибок и правила ЛР 6"},
    "paysim": {"признаки": "тип операции (5 признаков) и логарифм суммы, обрезанной на 10 млн, стандартизация "
                           "по суткам 1-12",
               "обучение": "сутки 1-12", "оценка": "сутки 13-14"},
    "очередь": "по убыванию оценки; при равных оценках по возрастанию txId (PaySim: номера строки в массивах v2)",
    "k": 100,
    "нагрузка правила ЛР 6": RULE_WORKLOAD_LR6,
    "целевая точность": 0.8,
    "порог": 0.5,
    "бутстреп": {"повторов": 2000, "seed": 7},
    "случаи": {"на клетку": 5, "seed": 7},
    "тест": "не открывается",
}
CELLS = ("TP", "TN", "FP", "FN")
CELL_NAMES = {"TP": "незаконная, оценка не ниже порога", "TN": "законная, оценка ниже порога",
              "FP": "законная, оценка не ниже порога", "FN": "незаконная, оценка ниже порога"}


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def settings_sha256(settings=SETTINGS):
    return sha256_text(json.dumps(settings, ensure_ascii=False, sort_keys=True))


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "система": f"{platform.system()} {platform.release()}", "процессор": platform.machine()}


# ---------------------------------------------------------------- загрузка и сверка данных

def load_manifest(path=MANIFEST_V2):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def array_names(manifest):
    return [(ds, name, meta) for ds in ("elliptic", "paysim") for name, meta in manifest[ds]["массивы"].items()]


def load_prepared(prepared_dir, manifest):
    """Читает массивы v2 из папки; если хоть одного файла нет, возвращает None."""
    paths = {f"{ds}_{name}": Path(prepared_dir) / meta["файл"] for ds, name, meta in array_names(manifest)}
    if not all(path.exists() for path in paths.values()):
        return None
    return {key: np.load(path) for key, path in paths.items()}


def build_from_raw(data_dir, save_to=None):
    """Собирает версию v2 из исходных CSV тем же кодом, что в ЛР 6, и при желании сохраняет массивы."""
    data_dir = Path(data_dir)
    p.check_files(data_dir)                      # остановится, если файлы отличаются от версии v1
    ell = p.prepare_elliptic(data_dir)
    ps = p.prepare_paysim(data_dir / PAYSIM_CSV)
    codes = lambda split: pd.Series(split).map(SPLIT_CODE).to_numpy(np.int8)  # noqa: E731
    arrays = {
        "elliptic_txId": ell["txId"], "elliptic_step": ell["step"], "elliptic_split": codes(ell["split"]),
        "elliptic_y": ell["y"], "elliptic_X_raw": ell["X_raw"], "elliptic_X_nn": ell["X_nn"],
        "elliptic_edge_src": ell["edge_src"], "elliptic_edge_dst": ell["edge_dst"],
        "elliptic_copy_flag": ell["copy_flag"], "elliptic_unstable": ell["unstable"],
        "paysim_X": ps["X"], "paysim_y": ps["y"], "paysim_day": ps["day"], "paysim_split": codes(ps["split"]),
        "paysim_dest_day": ps["dest_day"],
    }
    if save_to is not None:
        Path(save_to).mkdir(parents=True, exist_ok=True)
        for key, arr in arrays.items():
            np.save(Path(save_to) / f"{key}.npy", arr)
    return arrays


def check_arrays(arrays, manifest):
    """Сверяет хеши содержимого с манифестом v2. Целые массивы обязаны совпасть; у дробных на другой версии
    numpy могут отличаться последние знаки, такое расхождение отмечается в таблице, но не останавливает запуск."""
    rows = []
    for ds, name, meta in array_names(manifest):
        arr = arrays[f"{ds}_{name}"]
        same = p.content_sha256(arr) == meta["sha256 содержимого"]
        exact = np.issubdtype(arr.dtype, np.integer) or arr.dtype == bool
        if list(arr.shape) != meta["форма"] or str(arr.dtype) != meta["тип"] or (exact and not same):
            raise ValueError(f"массив {ds}_{name} отличается от версии v2: данные изменились")
        rows.append({"массив": f"{ds}_{name}", "форма": " x ".join(map(str, arr.shape)), "тип": str(arr.dtype),
                     "совпадает с v2": "да" if same else "нет (дробные числа, допустимо)"})
    return pd.DataFrame(rows)


def load_v2(prepared_dir=None, data_dir=None, manifest=None):
    """Возвращает массивы v2 и таблицу сверки. Сначала ищет подготовленные массивы, потом собирает из CSV."""
    manifest = manifest or load_manifest()
    arrays = load_prepared(prepared_dir, manifest) if prepared_dir else None
    source = "подготовленные массивы"
    if arrays is None:
        if not data_dir:
            raise FileNotFoundError("нет массивов v2: задайте AML_PREPARED_DIR (папка prepared_v2) или "
                                    "AML_DATA_DIR (исходные CSV)")
        arrays = build_from_raw(data_dir, save_to=prepared_dir)
        source = "собраны из исходных CSV кодом ЛР 6"
    check = check_arrays(arrays, manifest)
    return hide_test_labels(arrays), check, source


def hide_test_labels(arrays):
    """Метки теста не нужны ни для обучения, ни для оценки baseline: они заменяются на -1 сразу после сверки."""
    arrays = dict(arrays)
    arrays["elliptic_y"] = np.where(arrays["elliptic_split"] == SPLIT_CODE["test"], -1,
                                    arrays["elliptic_y"]).astype(np.int8)
    return arrays


# ---------------------------------------------------------------- представление

def elliptic_features(roles_path=FEATURE_ROLES):
    """Признаки только из списка допустимых (ЛР 5); возвращает имена и номера столбцов в X_nn."""
    with open(roles_path, encoding="utf-8") as fh:
        names = json.load(fh)["elliptic"]["features"]
    p.check_feature_list(names)
    unknown = sorted(set(names) - set(p.ELLIPTIC_FEATURES))
    if unknown:
        raise ValueError("в списке признаков неизвестные поля: " + ", ".join(unknown))
    return names, np.array([p.ELLIPTIC_FEATURES.index(n) for n in names])


def elliptic_masks(arrays):
    split, y = arrays["elliptic_split"], arrays["elliptic_y"]
    return {"train": (split == SPLIT_CODE["train"]) & (y >= 0), "val": (split == SPLIT_CODE["val"]) & (y >= 0),
            "val_all": split == SPLIT_CODE["val"]}


# ---------------------------------------------------------------- модель

def make_model(settings=SETTINGS):
    m = settings["модель"]
    return LogisticRegression(C=m["C"], solver=m["solver"], tol=m["tol"], max_iter=m["max_iter"],
                              class_weight=m["class_weight"], fit_intercept=m["fit_intercept"])


def fit(X, y, settings=SETTINGS):
    """Обучает модель на переданных строках и проверяет, что оптимизатор сошелся."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if not np.isfinite(X).all():
        raise ValueError("в признаках есть NaN или бесконечность")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("в обучение попали транзакции без метки")
    model = make_model(settings).fit(X, y)
    if int(model.n_iter_[0]) >= settings["модель"]["max_iter"]:
        raise RuntimeError("оптимизатор не сошелся: результат зависел бы от числа итераций")
    return model


def score(model, X):
    return model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]


def model_fingerprint(model):
    """Отпечаток модели: коэффициенты, округленные до 6 знаков (последние знаки могут зависеть от машины)."""
    values = np.round(np.r_[model.coef_.ravel(), model.intercept_], 6) + 0.0
    return hashlib.sha256(values.tobytes()).hexdigest()


def contributions(model, X):
    """Вклад каждого признака в логит: коэффициент, умноженный на значение. Для линейной модели это точное объяснение."""
    return np.asarray(X, dtype=np.float64) * model.coef_[0]


# ---------------------------------------------------------------- граф для разбора ошибок и правило ЛР 6

def illicit_groups(y, src, dst):
    """Группы связанных незаконных транзакций: компоненты графа, где оставлены только ребра между двумя
    незаконными (как в ЛР 5). Возвращает номер группы (-1 у остальных) и размер группы."""
    y = np.asarray(y)
    n = len(y)
    ill = y == 1
    keep = ill[src] & ill[dst]
    graph = coo_matrix((np.ones(int(keep.sum())), (src[keep], dst[keep])), shape=(n, n))
    _, comp = connected_components(graph, directed=True, connection="weak")
    comp = np.where(ill, comp, -1)
    size = np.zeros(n, dtype=np.int64)
    size[ill] = np.bincount(comp[ill])[comp[ill]]
    return comp, size


def rule_lr6(y, src, dst):
    """Правило инструкции разметчика из ЛР 6: решение по меткам соседей, метка самой транзакции не используется.
    Возвращает решение «передать на проверку» и числа соседей."""
    counts = p.neighbour_counts(len(y), src, dst, y)
    flag = np.array([p.guideline_decision(a, b)[0] == "1" for a, b in zip(counts["ill"], counts["lic"])])
    return flag, counts


# ---------------------------------------------------------------- оценка

def baseline_metrics(y, s, ids, k, settings=SETTINGS):
    """Все метрики baseline на одной выборке: PR-AUC, ROC-AUC, Precision@100, нагрузка k, Recall при
    Precision от 0,80 и решение при пороге 0,5."""
    top100 = mt.top_k(y, s, ids, settings["k"])
    topk = mt.top_k(y, s, ids, k)
    rp = mt.recall_at_precision(y, s, settings["целевая точность"])
    th = mt.at_threshold(y, s, settings["порог"])
    return {"транзакций": len(y), "незаконных": int(np.sum(y)), "PR-AUC": mt.average_precision(y, s),
            "ROC-AUC": mt.roc_auc(y, s), "Precision@100": top100["precision"], "k": k,
            "найдено в первых k": topk["найдено"], "Precision@k": topk["precision"], "Recall@k": topk["recall"],
            "Recall при Precision ≥ 0,80": rp["recall"], "отмечено при Precision ≥ 0,80": rp["отмечено"],
            "порог при Precision ≥ 0,80": rp["порог"], "порог 0,5: отмечено": th["отмечено"],
            "порог 0,5: Precision": th["precision"], "порог 0,5: Recall": th["recall"], "порог 0,5: F1": th["f1"]}


def random_metrics(y, k):
    """Ожидание для случайной очереди: точность везде равна доле незаконных."""
    n, pos = len(y), int(np.sum(y))
    prev = pos / n
    return {"транзакций": n, "незаконных": pos, "PR-AUC": prev, "ROC-AUC": 0.5, "Precision@100": prev, "k": k,
            "найдено в первых k": k * prev, "Precision@k": prev, "Recall@k": k / n,
            "Recall при Precision ≥ 0,80": 0.0}


def rule_metrics(y, flag):
    """У правила нет шкалы оценки, поэтому есть только одна точка: свои k транзакций."""
    k = int(flag.sum())
    found = int((flag & (np.asarray(y) == 1)).sum())
    return {"транзакций": len(y), "незаконных": int(np.sum(y)), "k": k, "найдено в первых k": found,
            "Precision@k": found / k, "Recall@k": found / int(np.sum(y))}


def evaluate_elliptic(arrays, settings=SETTINGS):
    """Обучает baseline на шагах 1-30 и считает все таблицы по валидации (шаги 31-35)."""
    names, cols = elliptic_features()
    masks = elliptic_masks(arrays)
    y_all = arrays["elliptic_y"].astype(np.int64)
    X = arrays["elliptic_X_nn"][:, cols]
    txid, step = arrays["elliptic_txId"], arrays["elliptic_step"].astype(int)
    src, dst = arrays["elliptic_edge_src"], arrays["elliptic_edge_dst"]

    model = fit(X[masks["train"]], y_all[masks["train"]], settings)
    scored = masks["train"] | masks["val_all"]            # тестовые транзакции не оцениваются
    s_all = np.full(len(y_all), np.nan)
    s_all[scored] = score(model, X[scored])

    val = np.where(masks["val"])[0]
    y, s, ids = y_all[val], s_all[val], txid[val]
    comp, gsize = illicit_groups(y_all, src, dst)
    rule_flag_all, counts = rule_lr6(y_all, src, dst)
    rule = rule_flag_all[val]
    if int(rule.sum()) != settings["нагрузка правила ЛР 6"]:
        raise ValueError("правило ЛР 6 дает другую нагрузку: проверьте данные и prepare_v2.py")

    # Самая большая группа связанных незаконных валидации (в ЛР 5: 100 транзакций шага 32)
    big = val[np.argmax(np.where(y == 1, gsize[val], 0))]
    in_big = comp[val] == comp[big]
    subsets = {"валидация": np.ones(len(val), bool), "без самой большой группы": ~in_big}

    rows, ci = [], None
    for sub_name, keep in subsets.items():
        yk, sk, ik, rk = y[keep], s[keep], ids[keep], rule[keep]
        k = int(rk.sum())
        for method, m in (("случайная очередь (ожидание)", random_metrics(yk, k)),
                          ("правило ЛР 6", rule_metrics(yk, rk)),
                          ("baseline", baseline_metrics(yk, sk, ik, k, settings))):
            rows.append({"выборка": sub_name, "метод": method, **m})
    metrics = pd.DataFrame(rows)
    ci = mt.bootstrap_ci(y, s, ids, k=settings["k"], n_boot=settings["бутстреп"]["повторов"],
                         seed=settings["бутстреп"]["seed"])
    k_rule = int(rule.sum())
    order = mt.queue_order(s, ids)
    rank = np.empty(len(val), dtype=np.int64)
    rank[order] = np.arange(1, len(val) + 1)
    in_topk = rank <= k_rule
    flag = s >= settings["порог"]
    labeled_nb = (counts["ill"][val] + counts["lic"][val]) > 0

    # Очередь той же длины, что у правила: откуда берутся найденные незаконные
    parts = []
    for part, keep in (("есть размеченные соседи", labeled_nb), ("нет размеченных соседей", ~labeled_nb),
                       ("все", np.ones(len(val), bool))):
        pos = (y == 1) & keep
        parts.append({"незаконные валидации": part, "всего": int(pos.sum()),
                      "нашло правило ЛР 6": int((pos & rule).sum()),
                      "нашел baseline в первых k": int((pos & in_topk).sum()),
                      "случайная очередь (ожидание)": float(pos.sum() * k_rule / len(val))})
    workload = pd.DataFrame(parts)
    ill = y == 1
    overlap = pd.DataFrame([{"обе очереди": int((ill & rule & in_topk).sum()),
                             "только baseline": int((ill & ~rule & in_topk).sum()),
                             "только правило": int((ill & rule & ~in_topk).sum()),
                             "ни одна": int((ill & ~rule & ~in_topk).sum())}])

    # Все шаги валидации: аналог таблицы «все запросы validation»
    steps = []
    for st in sorted(np.unique(step[val])):
        m = step[val] == st
        steps.append({"шаг": int(st), "с меткой": int(m.sum()), "незаконных": int(y[m].sum()),
                      "PR-AUC": mt.average_precision(y[m], s[m]),
                      "порог 0,5: найдено": int((m & flag & ill).sum()),
                      "порог 0,5: пропущено": int((m & ~flag & ill).sum()),
                      "порог 0,5: ложных": int((m & flag & ~ill).sum()),
                      "порог 0,5: Recall": float((m & flag & ill).sum() / max(1, (m & ill).sum())),
                      "в первых k: найдено": int((m & in_topk & ill).sum()),
                      "правило ЛР 6: найдено": int((m & rule & ill).sum()),
                      "правило ЛР 6: отмечено": int((m & rule).sum())})
    steps = pd.DataFrame(steps)

    # Разбор ошибок по клеткам матрицы при пороге 0,5 (на всех транзакциях валидации)
    contrib = contributions(model, X[val])
    unstable = arrays["elliptic_unstable"][cols]
    share_unstable = np.abs(contrib[:, unstable]).sum(1) / np.abs(contrib).sum(1)
    deg = counts["indeg"][val] + counts["outdeg"][val]
    cell = np.where(flag, np.where(ill, "TP", "FP"), np.where(ill, "FN", "TN"))
    profile = []
    for c in CELLS:
        m = cell == c
        profile.append({"клетка": c, "что это": CELL_NAMES[c], "транзакций": int(m.sum()),
                        "медиана оценки": float(np.median(s[m])),
                        "есть незаконный сосед": float((counts["ill"][val][m] > 0).mean()),
                        "нет размеченных соседей": float((~labeled_nb[m]).mean()),
                        "медиана числа связей": float(np.median(deg[m])),
                        "из самой большой группы": int(in_big[m].sum()),
                        "копии признаков": int(arrays["elliptic_copy_flag"][val][m].sum()),
                        "правило ЛР 6 отметило": float(rule[m].mean()),
                        "доля вклада неустойчивых признаков": float(share_unstable[m].mean())})
    profile = pd.DataFrame(profile)

    detail = pd.DataFrame({
        "txId": ids, "шаг": step[val], "метка": y, "оценка": s, "место в очереди": rank,
        "в первых 100": rank <= settings["k"], "в первых k": in_topk, "клетка": cell,
        "правило ЛР 6": rule.astype(int), "Н": counts["ill"][val], "З": counts["lic"][val],
        "без метки": counts["unk"][val], "связей": deg, "группа незаконных": np.where(ill, gsize[val], 0),
        "из самой большой группы": in_big, "копия признаков": arrays["elliptic_copy_flag"][val],
        "доля вклада неустойчивых": share_unstable})
    top_contrib = []
    for i in range(len(val)):
        c = contrib[i]
        idx = np.argsort(-c)[:3] if flag[i] else np.argsort(c)[:3]   # что тянуло оценку к решению модели
        top_contrib.append("; ".join(f"{names[j]}{'*' if unstable[j] else ''}:{c[j]:+.1f}" for j in idx))
    detail["главные вклады"] = top_contrib

    cases = select_cases(detail, settings)
    top10 = detail.sort_values("место в очереди").head(10)
    train = masks["train"]
    gap = pd.DataFrame([{"выборка": "обучение (шаги 1-30)", "транзакций": int(train.sum()),
                         "незаконных": int(y_all[train].sum()), "PR-AUC": mt.average_precision(y_all[train], s_all[train])},
                        {"выборка": "валидация (шаги 31-35)", "транзакций": len(val), "незаконных": int(y.sum()),
                         "PR-AUC": mt.average_precision(y, s)}])
    coef = pd.DataFrame({"признак": names + ["свободный член"],
                         "коэффициент": np.r_[model.coef_[0], model.intercept_],
                         "неустойчивый (ЛР 5)": list(unstable) + [False]})
    info = {"самая большая группа": {"транзакций": int(in_big.sum()), "шаг": int(step[big])},
            "групп среди незаконных в первых 100": int(len(np.unique(comp[val][(rank <= settings["k"]) & ill]))),
            "незаконных в первых 100": int(((rank <= settings["k"]) & ill).sum()),
            "итераций оптимизатора": int(model.n_iter_[0]), "отпечаток модели": model_fingerprint(model),
            "доверительный интервал (бутстреп)": ci}
    return {"model": model, "metrics": metrics, "workload": workload, "overlap": overlap, "steps": steps,
            "profile": profile, "detail": detail, "cases": cases, "top10": top10, "gap": gap, "coef": coef,
            "info": info, "scores_val_all": (txid[masks["val_all"]], step[masks["val_all"]],
                                             y_all[masks["val_all"]], s_all[masks["val_all"]])}


def case_comment(r):
    """Короткое пояснение к случаю по фактам из таблицы."""
    parts = []
    if r["клетка"] in ("TP", "FN"):
        if r["Н"] > 0:
            parts.append(f"незаконных соседей {r['Н']}, правило ЛР 6 " + ("отметило" if r["правило ЛР 6"] else "не отметило"))
        elif r["З"] > 0:
            parts.append(f"соседи только законные ({r['З']}), правило ЛР 6 сказало бы «нет»")
        else:
            parts.append("размеченных соседей нет, правило ЛР 6 ее не видит")
        if r["из самой большой группы"]:
            parts.append("из серии шага 32")
    else:
        if r["Н"] > 0:
            parts.append(f"есть незаконный сосед ({r['Н']}), правило ЛР 6 " + ("отметило бы" if r["правило ЛР 6"] else "не отметило бы"))
        elif r["З"] > 0:
            parts.append(f"соседи только законные ({r['З']})")
        else:
            parts.append("размеченных соседей нет")
        if r["копия признаков"]:
            parts.append("точная копия признаков другой транзакции")
    parts.append(f"связей {r['связей']}")
    return "; ".join(parts)


def select_cases(detail, settings=SETTINGS):
    """По 5 случаев из каждой клетки матрицы при пороге 0,5, выбор случайный с фиксированным seed."""
    rng = np.random.default_rng(settings["случаи"]["seed"])
    picked = []
    for c in CELLS:
        pool = detail[detail["клетка"] == c].sort_values("txId")
        take = pool.iloc[np.sort(rng.choice(len(pool), settings["случаи"]["на клетку"], replace=False))]
        take = take.sort_values("оценка", ascending=False).copy()
        take.insert(0, "случай", [f"{c}{i + 1}" for i in range(len(take))])
        picked.append(take)
    cases = pd.concat(picked, ignore_index=True)
    cases.insert(1, "итог", np.where(cases["клетка"].isin(["TP", "TN"]), "удачный", "ошибочный"))
    cases["пояснение"] = [case_comment(r) for _, r in cases.iterrows()]
    return cases


def evaluate_paysim(arrays, settings=SETTINGS):
    """Тот же baseline на PaySim: обучение на сутках 1-12, оценка на сутках 13-14."""
    X, y, split = arrays["paysim_X"], arrays["paysim_y"].astype(np.int64), arrays["paysim_split"]
    train, val = split == SPLIT_CODE["train"], split == SPLIT_CODE["val"]
    model = fit(X[train], y[train], settings)
    rows = np.where(val)[0]
    s, yv = score(model, X[val]), y[val]
    k = settings["k"]
    tie = mt.tie_at_k(s, rows, k)
    border = np.sort(s)[::-1][k - 1]
    rp = mt.recall_at_precision(yv, s, settings["целевая точность"])
    th = mt.at_threshold(yv, s, settings["порог"])
    prev = yv.mean()
    types = np.array(p.PAYSIM_TYPES)[np.asarray(X[val][:, :5]).argmax(1)]
    top = mt.queue_order(s, rows)[:k]
    table = pd.DataFrame([
        {"метод": "случайная очередь (ожидание)", "операций": len(yv), "мошеннических": int(yv.sum()),
         "PR-AUC": prev, "ROC-AUC": 0.5, "Precision@100": prev, "Precision@100 при случайном порядке равных": prev,
         "Recall при Precision ≥ 0,80": 0.0, "порог 0,5: отмечено": np.nan},
        {"метод": "baseline", "операций": len(yv), "мошеннических": int(yv.sum()),
         "PR-AUC": mt.average_precision(yv, s), "ROC-AUC": mt.roc_auc(yv, s),
         "Precision@100": mt.top_k(yv, s, rows, k)["precision"],
         "Precision@100 при случайном порядке равных": mt.expected_precision_at_k(yv, s, k),
         "Recall при Precision ≥ 0,80": rp["recall"], "порог 0,5: отмечено": th["отмечено"]}])
    ties = {"равных оценок на границе первых 100": tie["равных оценок"],
            "мошеннических среди них": int(yv[s == border].sum()),
            "типы операций среди них": {t: int(n) for t, n in zip(*np.unique(types[s == border], return_counts=True))},
            "типы операций в первых 100": {t: int(n) for t, n in zip(*np.unique(types[top], return_counts=True))},
            "максимальная оценка": float(s.max())}
    coef = pd.DataFrame({"признак": list(load_manifest()["paysim"]["признаки"]) + ["свободный член"],
                         "коэффициент": np.r_[model.coef_[0], model.intercept_]})
    by_type = pd.DataFrame([{"тип": t, "операций": int((types == t).sum()), "мошеннических": int(yv[types == t].sum()),
                             "медиана оценки": float(np.median(s[types == t]))} for t in p.PAYSIM_TYPES])
    return {"model": model, "table": table, "ties": ties, "coef": coef, "by_type": by_type,
            "info": {"итераций оптимизатора": int(model.n_iter_[0]), "отпечаток модели": model_fingerprint(model)},
            "scores_val": (rows, yv, s)}



# ---------------------------------------------------------------- запуск

def to_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8", float_format="%.6f", lineterminator="\n")


def run(prepared_dir=None, data_dir=None, results_dir=HERE / "results", local_dir=None, settings=SETTINGS, quiet=False):
    """Полный запуск: сверка данных, обучение на train, оценка на validation, файлы результатов."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    arrays, check, source = load_v2(prepared_dir, data_dir)
    ell = evaluate_elliptic(arrays, settings)
    ps = evaluate_paysim(arrays, settings)

    to_csv(check, results_dir / "data_check.csv")
    to_csv(ell["metrics"], results_dir / "metrics_elliptic_val.csv")
    to_csv(ell["workload"], results_dir / "workload_vs_rule.csv")
    to_csv(ell["overlap"], results_dir / "overlap_with_rule.csv")
    to_csv(ell["steps"], results_dir / "val_steps.csv")
    to_csv(ell["profile"], results_dir / "error_profile.csv")
    to_csv(ell["cases"], results_dir / "cases_val.csv")
    to_csv(ell["top10"], results_dir / "val_top10.csv")
    to_csv(ell["gap"], results_dir / "train_vs_val.csv")
    to_csv(ell["coef"], results_dir / "coefficients_elliptic.csv")
    to_csv(ps["table"], results_dir / "metrics_paysim_val.csv")
    to_csv(ps["coef"], results_dir / "coefficients_paysim.csv")
    to_csv(ps["by_type"], results_dir / "paysim_val_by_type.csv")

    if local_dir is not None:      # оценки по каждой транзакции: вне репозитория
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        tx, st, yy, ss = ell["scores_val_all"]
        rows, yp, sp = ps["scores_val"]
        np.savez_compressed(Path(local_dir) / "baseline_v1_scores.npz", elliptic_txId=tx, elliptic_step=st,
                            elliptic_y=yy, elliptic_score=ss, paysim_row=rows, paysim_y=yp, paysim_score=sp)

    tx, st, yy, ss = ell["scores_val_all"]
    scores_hash = hashlib.sha256(ss.tobytes() + ps["scores_val"][2].tobytes()).hexdigest()
    metrics_hash = sha256_text((results_dir / "metrics_elliptic_val.csv").read_text(encoding="utf-8")
                               + (results_dir / "metrics_paysim_val.csv").read_text(encoding="utf-8"))
    run_info = {
        "версия": VERSION, "данные": source, "sha256 настроек": settings_sha256(settings),
        "sha256 кода": {name: sha256_text((HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n"))
                        for name in ("baseline.py", "metrics_v1.py")},
        "отпечаток модели": {"elliptic": ell["info"]["отпечаток модели"], "paysim": ps["info"]["отпечаток модели"]},
        "sha256 оценок валидации": scores_hash, "sha256 таблиц метрик": metrics_hash,
        "итераций оптимизатора": {"elliptic": ell["info"]["итераций оптимизатора"],
                                  "paysim": ps["info"]["итераций оптимизатора"]},
    }
    summary = {"запуск": run_info, "elliptic": {k: v for k, v in ell["info"].items() if k != "отпечаток модели"},
               "paysim": ps["ties"]}
    with open(results_dir / "settings.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"настройки": settings, "sha256 настроек": settings_sha256(settings)}, fh, ensure_ascii=False, indent=2)
    with open(results_dir / "environment.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(environment(), fh, ensure_ascii=False, indent=2)
    with open(results_dir / "run_summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    if not quiet:
        ru = lambda x, d: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
        b = ell["metrics"].query("выборка == 'валидация' and метод == 'baseline'").iloc[0]
        r = ell["metrics"].query("выборка == 'валидация' and метод == 'правило ЛР 6'").iloc[0]
        print(f"Данные v2: {source}, хеши сверены ({(check['совпадает с v2'] == 'да').sum()} из {len(check)} совпали)")
        print(f"Elliptic, валидация: {b['транзакций']} транзакций с меткой, {b['незаконных']} незаконных")
        print(f"  PR-AUC {ru(b['PR-AUC'], 4)}, ROC-AUC {ru(b['ROC-AUC'], 4)}, Precision@100 {ru(b['Precision@100'], 2)}")
        print(f"  нагрузка {int(b['k'])}: baseline нашел {int(b['найдено в первых k'])}, правило ЛР 6 нашло {int(r['найдено в первых k'])}")
        print(f"  Recall при Precision от 0,80: {ru(b['Recall при Precision ≥ 0,80'], 3)}")
        pb = ps["table"].iloc[1]
        print(f"PaySim, валидация: PR-AUC {ru(pb['PR-AUC'], 5)}, ROC-AUC {ru(pb['ROC-AUC'], 4)}")
        print(f"sha256 оценок: {scores_hash[:16]}, sha256 таблиц метрик: {metrics_hash[:16]}")
    return {"elliptic": ell, "paysim": ps, "check": check, "run": run_info}


def queue_table(local_dir, step, top=10):
    """Первые транзакции очереди одного шага валидации, включая транзакции без метки (как их увидит специалист)."""
    data = np.load(Path(local_dir) / "baseline_v1_scores.npz")
    m = data["elliptic_step"] == step
    if not m.any():
        raise ValueError(f"шага {step} нет в валидации (шаги 31-35)")
    tx, y, s = data["elliptic_txId"][m], data["elliptic_y"][m], data["elliptic_score"][m]
    order = mt.queue_order(s, tx)[:top]
    label = {1: "незаконная", 0: "законная", -1: "нет метки"}
    logit = np.log(s[order]) - np.log1p(-s[order])
    return pd.DataFrame({"место": np.arange(1, len(order) + 1), "txId": tx[order],
                         "оценка": [f"{v:.6f}".replace(".", ",") for v in s[order]],
                         "логит": [f"{v:+.1f}".replace(".", ",") for v in logit],
                         "метка (для разбора)": [label[int(v)] for v in y[order]]})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Baseline ЛР 7: логистическая регрессия на признаках транзакции")
    parser.add_argument("command", choices=["run", "queue"])
    parser.add_argument("--prepared", default=os.environ.get("AML_PREPARED_DIR"))
    parser.add_argument("--data", default=os.environ.get("AML_DATA_DIR"))
    parser.add_argument("--results", default=str(HERE / "results"))
    parser.add_argument("--local", default=os.environ.get("AML_BASELINE_DIR"))
    parser.add_argument("--step", type=int, default=33)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)
    base = Path(args.prepared or args.data or ".").resolve().parent
    local = Path(args.local) if args.local else base / "baseline_v1"
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "run":
        run(args.prepared, args.data, args.results, local)
    else:
        with pd.option_context("display.width", 120):
            print(queue_table(local, args.step, args.top).to_string(index=False))


if __name__ == "__main__":
    main()
