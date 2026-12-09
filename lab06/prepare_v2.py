"""Подготовка версии данных v2 и функции пилота разметки (ЛР 6, проект AML GNN + XAI).

Порядок подготовки:
1. сверить исходные файлы с версией v1 (размер и SHA-256);
2. исключить недопустимые записи и повторы, записать их в журнал;
3. назначить выборки по группам: Elliptic по шагам, PaySim по суткам;
4. посчитать обучаемые преобразования только по train и применить их ко всем выборкам;
5. сохранить массивы и манифест с хешами содержимого.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "v2"
GUIDELINE_VERSION = "1.1"
ELLIPTIC_SPLITS = (("train", 1, 30), ("val", 31, 35), ("test", 36, 49))
PAYSIM_SPLITS = (("train", 1, 12), ("val", 13, 14), ("test", 15, 17), ("stress", 18, 31))
CLIP_QUANTILES = (0.001, 0.999)
AMOUNT_CAP = 10_000_000.0
PAYSIM_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
ELLIPTIC_FEATURES = tuple(f"feat_{i}" for i in range(1, 166))
UNSTABLE_FEATURES = ("feat_2", "feat_59", "feat_61", "feat_65", "feat_67", "feat_77", "feat_79", "feat_85", "feat_100",
                     "feat_101", "feat_103", "feat_106", "feat_107", "feat_109", "feat_136", "feat_137", "feat_139")
# Поля, которые не могут быть признаками модели (ЛР 4 и ЛР 5)
FORBIDDEN_FIELDS = frozenset({
    "txId", "time_step", "class", "label", "split", "step", "day", "hour", "neighbour_labels",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud", "isFraud",
    "nameOrig", "nameDest", "amount_match",
})
FILES_V1 = {
    "elliptic_txs_features.csv": (689683771, "fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0"),
    "elliptic_txs_classes.csv": (3305144, "93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493"),
    "elliptic_txs_edgelist.csv": (4470584, "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e"),
    "PS_20174392719_1491204439457_log.csv": (493534783, "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"),
}


# ---------------------------------------------------------------- общие функции

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(data_dir):
    """Сверяет исходные файлы с версией v1. Возвращает таблицу и падает, если что-то отличается."""
    rows = []
    for name, (size, sha) in FILES_V1.items():
        path = Path(data_dir) / name
        real = file_sha256(path) if path.exists() else None
        rows.append({"файл": name, "размер": path.stat().st_size if real else None,
                     "совпадает с v1": real == sha and path.stat().st_size == size})
    table = pd.DataFrame(rows)
    if not table["совпадает с v1"].all():
        raise ValueError("Исходные файлы отличаются от версии v1: " + ", ".join(table.loc[~table["совпадает с v1"], "файл"]))
    return table


def content_sha256(array):
    """Хеш содержимого массива: не зависит от времени записи файла, поэтому повторный запуск дает тот же хеш."""
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode() + str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def assign_split(groups, splits):
    """Назначает выборку по номеру группы (шагу или суткам). Группа целиком попадает в одну выборку."""
    groups = np.asarray(groups)
    out = np.full(groups.shape, "", dtype=object)
    for name, lo, hi in splits:
        out[(groups >= lo) & (groups <= hi)] = name
    if (out == "").any():
        raise ValueError("есть группы вне разбиения: " + str(sorted(set(groups[out == ""].tolist()))[:5]))
    return out.astype(str)


def check_feature_list(features):
    bad = sorted(set(features) & FORBIDDEN_FIELDS)
    if bad:
        raise ValueError("в списке признаков запрещенные поля: " + ", ".join(bad))
    return True


# ---------------------------------------------------------------- обучаемые преобразования

def fit_clip_scale(X, is_train, quantiles=CLIP_QUANTILES):
    """Квантили для обрезки и среднее со стандартным отклонением считаются только по строкам train."""
    Xt = np.asarray(X, dtype=np.float64)[np.asarray(is_train, dtype=bool)]
    if len(Xt) == 0:
        raise ValueError("нет строк train")
    lo = np.quantile(Xt, quantiles[0], axis=0)
    hi = np.quantile(Xt, quantiles[1], axis=0)
    clipped = np.clip(Xt, lo, hi)
    mean = clipped.mean(axis=0)
    std = clipped.std(axis=0)
    std[std == 0] = 1.0
    return {"lo": lo, "hi": hi, "mean": mean, "std": std}


def apply_clip_scale(X, params):
    X = np.clip(np.asarray(X, dtype=np.float64), params["lo"], params["hi"])
    return ((X - params["mean"]) / params["std"]).astype(np.float32)


# ---------------------------------------------------------------- Elliptic

def elliptic_label(classes):
    """1 незаконная, 0 законная, -1 нет метки. unknown никогда не превращается в 0."""
    s = pd.Series(classes).astype(str)
    out = s.map({"1": 1, "2": 0, "unknown": -1})
    if out.isna().any():
        raise ValueError("недопустимое значение класса: " + str(s[out.isna()].iloc[0]))
    return out.to_numpy(dtype=np.int8)


def check_edges_within_groups(src, dst, group):
    """Ребро не может соединять разные шаги (или сутки): иначе выборки связаны через граф."""
    cross = int((np.asarray(group)[src] != np.asarray(group)[dst]).sum())
    if cross:
        raise ValueError(f"ребер между разными группами: {cross}")
    return True


def prepare_elliptic(data_dir):
    data_dir = Path(data_dir)
    feat = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)
    feat.columns = ["txId", "time_step", *ELLIPTIC_FEATURES]
    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    log = []
    # 1. недопустимые записи и повторы
    if feat["txId"].duplicated().any():
        raise ValueError("повторы txId в признаках")
    if feat[list(ELLIPTIC_FEATURES)].isna().any().any():
        raise ValueError("пропуски в признаках")
    tx = feat[["txId", "time_step"]].merge(classes, on="txId", how="left", validate="one_to_one")
    y = elliptic_label(tx["class"])
    step = tx["time_step"].to_numpy(dtype=np.int16)
    X = feat[list(ELLIPTIC_FEATURES)].to_numpy(dtype=np.float64)
    row_hash = pd.util.hash_pandas_object(feat[list(ELLIPTIC_FEATURES)], index=False).to_numpy()
    full_dup = pd.Series(row_hash).duplicated(keep=False).to_numpy()
    copy_steps = pd.DataFrame({"h": row_hash[full_dup], "step": step[full_dup]}).groupby("h")["step"].nunique()
    if (copy_steps > 1).any():
        raise ValueError("копии признаков в разных шагах: возможна утечка между выборками")
    log.append({"набор": "elliptic", "правило": "полные копии 165 признаков у разных txId", "записей": int(full_dup.sum()),
                "решение": f"оставить с пометкой copy_flag: {len(copy_steps)} групп, каждая внутри одного шага"})
    pos = pd.Series(np.arange(len(tx)), index=tx["txId"])
    src = pos.loc[edges["txId1"]].to_numpy(dtype=np.int32)
    dst = pos.loc[edges["txId2"]].to_numpy(dtype=np.int32)
    # 2. выборки по шагам; ребра не пересекают шаги, значит и выборки
    split = assign_split(step, ELLIPTIC_SPLITS)
    check_edges_within_groups(src, dst, step)
    # 3. признаки: только из явного списка, обучаемые преобразования по train
    check_feature_list(ELLIPTIC_FEATURES)
    params = fit_clip_scale(X, split == "train")
    X_nn = apply_clip_scale(X, params)
    clipped = {name: float(np.mean((X[split == name] < params["lo"]) | (X[split == name] > params["hi"])))
               for name, _, _ in ELLIPTIC_SPLITS}   # доля значений, которые обрезка меняет
    return {
        "txId": tx["txId"].to_numpy(dtype=np.int64), "step": step, "split": split, "y": y,
        "X_raw": X.astype(np.float32), "X_nn": X_nn, "edge_src": src, "edge_dst": dst,
        "copy_flag": full_dup, "unstable": np.isin(np.array(ELLIPTIC_FEATURES), UNSTABLE_FEATURES),
        "params": params, "clipped_share": clipped, "log": log,
    }


# ---------------------------------------------------------------- PaySim

def paysim_day(step):
    return (np.asarray(step) - 1) // 24 + 1


def paysim_rules(df):
    """Правила v2 для одной порции строк PaySim: какие строки исключить и почему."""
    reasons = pd.Series("", index=df.index, dtype=object)
    reasons[df["amount"] == 0] = "amount == 0 после заблокированного перевода"
    return reasons


def dest_day_groups(dest_hash, day):
    """Номер группы «получатель в эти сутки». Связи между операциями строятся только внутри суток."""
    key = pd.DataFrame({"dest": np.asarray(dest_hash, dtype=np.uint64), "day": np.asarray(day)})
    return key.groupby(["dest", "day"], sort=True).ngroup().to_numpy(dtype=np.int64)


def prepare_paysim(csv_path, chunksize=1_000_000):
    parts = {k: [] for k in ["step", "type", "amount", "fraud", "dest", "row_hash"]}
    excluded = []
    offset = 0
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        reasons = paysim_rules(chunk)
        bad = reasons != ""
        if bad.any():
            ex = chunk.loc[bad, ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]].copy()
            ex.insert(0, "строка", ex.index.to_numpy() + 2)   # номер строки CSV, заголовок первая строка
            ex["причина"] = reasons[bad].to_numpy()
            excluded.append(ex)
        keep = chunk.loc[~bad]
        parts["row_hash"].append(pd.util.hash_pandas_object(keep, index=False).to_numpy())
        parts["step"].append(keep["step"].to_numpy(dtype=np.int16))
        parts["type"].append(keep["type"].map({t: i for i, t in enumerate(PAYSIM_TYPES)}).to_numpy(dtype=np.int8))
        parts["amount"].append(keep["amount"].to_numpy(dtype=np.float64))
        parts["fraud"].append(keep["isFraud"].to_numpy(dtype=np.int8))
        parts["dest"].append(pd.util.hash_pandas_object(keep["nameDest"], index=False).to_numpy())
        offset += len(chunk)
    d = {k: np.concatenate(v) for k, v in parts.items()}
    # повторы строк: оставить первую, остальные в журнал (в v1 повторов не было)
    _, first = np.unique(d["row_hash"], return_index=True)
    dup = np.ones(len(d["row_hash"]), dtype=bool)
    dup[first] = False
    if dup.any():
        for k in d:
            d[k] = d[k][~dup]
    day = paysim_day(d["step"]).astype(np.int16)
    split = assign_split(day, PAYSIM_SPLITS)
    capped = np.minimum(d["amount"], AMOUNT_CAP)
    log_amount = np.log1p(capped)
    is_train = split == "train"
    mu, sd = log_amount[is_train].mean(), log_amount[is_train].std()
    onehot = np.eye(len(PAYSIM_TYPES), dtype=np.float32)[d["type"]]
    X = np.column_stack([onehot, ((log_amount - mu) / sd).astype(np.float32)])
    features = [f"type_{t}" for t in PAYSIM_TYPES] + ["log_amount_capped"]
    check_feature_list(features)
    excluded = pd.concat(excluded, ignore_index=True) if excluded else pd.DataFrame()
    return {
        "X": X, "features": features, "y": d["fraud"], "day": day, "split": split,
        "dest_day": dest_day_groups(d["dest"], day), "excluded": excluded,
        "duplicates_removed": int(dup.sum()), "capped": int((d["amount"] > AMOUNT_CAP).sum()),
        "amount_scale": (float(mu), float(sd)),
        "rows_total": int(offset),
    }


# ---------------------------------------------------------------- пилот разметки

def neighbour_counts(n, src, dst, y):
    """Для каждой транзакции: подтвержденные соседи по меткам и число входящих и исходящих связей."""
    src, dst, y = np.asarray(src), np.asarray(dst), np.asarray(y)
    out = {"indeg": np.bincount(dst, minlength=n), "outdeg": np.bincount(src, minlength=n)}
    for name, lab in [("ill", 1), ("lic", 0), ("unk", -1)]:
        out[name] = np.bincount(src[y[dst] == lab], minlength=n) + np.bincount(dst[y[src] == lab], minlength=n)
    return out


def guideline_decision(ill, lic):
    """Решение и уверенность по инструкции 1.0 (раздел 3). Метка самой транзакции не используется."""
    if ill >= 1 and ill >= lic:
        return "1", ("высокая" if ill >= 2 and lic == 0 else "низкая")
    if ill >= 1:
        return "0", "высокая"           # законных связей больше, чем незаконных
    if lic >= 1:
        return "0", "высокая"           # есть только законные связи
    return "0", "низкая"                # размеченных связей нет


def guideline_comment(ill, lic, structure):
    """Образец комментария по инструкции 1.1 (раздел 5). Пустая строка: уверенность высокая, комментарий не обязателен."""
    if ill == 1 and lic == 0:
        return "одна незаконная связь"
    if lic >= 1 and ill > lic:
        return "незаконных больше, но есть законные"
    if ill >= 1 and ill == lic:
        return "незаконных и законных поровну"
    if ill == 0 and lic == 0:
        return f"нет размеченных соседей, {structure}"
    return ""


def comment_follows_template(comment, template):
    """Комментарий совпадает с образцом; после точки с запятой разрешена добавка о скрытых связях."""
    comment = str(comment).strip()
    if template == "":
        return True
    return comment == template or comment.startswith(template + ";")


def structure_type(indeg, outdeg):
    """Тип окружения по инструкции 1.0 (раздел 4)."""
    if indeg + outdeg == 1:
        return "одиночная"
    if indeg == 1 and outdeg == 1:
        return "цепочка"
    if indeg >= 2 and outdeg <= 1:
        return "сбор"
    if indeg <= 1 and outdeg >= 2:
        return "раздача"
    return "узел"


def cohen_kappa(a, b):
    """Наблюдаемое согласие, ожидаемое случайное согласие и каппа Коэна для двух разметчиков."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("нужны две непустые разметки одинаковой длины")
    cats = sorted(set(a) | set(b), key=str)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    kappa = 1.0 if pe == 1 else (po - pe) / (1 - pe)
    return {"n": int(len(a)), "po": po, "pe": pe, "kappa": float(kappa)}


def select_pilot(y, split, counts, seed=6, sizes=None):
    """Отбор карточек пилота только из валидации. Возвращает таблицу: позиция транзакции и подвыборка."""
    sizes = sizes or {"поток": 10, "кандидаты": 10, "контроль незаконные": 5, "контроль законные": 5,
                      "граница: поровну": 2, "граница: законных больше": 2, "граница: 1 вход и 2 выхода": 2,
                      "граница: цепочка без меток": 2}
    rng = np.random.default_rng(seed)
    y, split = np.asarray(y), np.asarray(split)
    ill, lic, ind, outd = counts["ill"], counts["lic"], counts["indeg"], counts["outdeg"]
    val = split == "val"
    unk = val & (y == -1)
    no_lab = (ill == 0) & (lic == 0)
    pools = {
        "граница: поровну": unk & (ill >= 1) & (ill == lic),
        "граница: законных больше": unk & (ill >= 1) & (lic > ill),
        "граница: 1 вход и 2 выхода": unk & no_lab & (ind == 1) & (outd == 2),
        "граница: цепочка без меток": unk & no_lab & (ind == 1) & (outd == 1),
        "кандидаты": unk & (ill >= 1),
        "контроль незаконные": val & (y == 1),
        "контроль законные": val & (y == 0),
        "поток": unk,
    }
    taken = np.zeros(len(y), dtype=bool)
    rows = []
    for name in pools:                       # сначала редкие пограничные группы, потом общие
        cand = np.where(pools[name] & ~taken)[0]
        pick = np.sort(rng.choice(cand, size=sizes[name], replace=False))
        taken[pick] = True
        rows += [{"pos": int(i), "подвыборка": name} for i in pick]
    table = pd.DataFrame(rows)
    order = rng.permutation(len(table))      # карточки перемешаны, номер не выдает подвыборку
    table = table.iloc[order].reset_index(drop=True)
    table.insert(0, "card", [f"K{i + 1:02d}" for i in range(len(table))])
    if not (split[table["pos"]] == "val").all():
        raise ValueError("в пилот попала транзакция не из валидации")
    return table
