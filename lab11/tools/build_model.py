"""Сборка файла модели для модуля ЛР 11 из данных v2 (нужны исходные CSV Elliptic, numpy, pandas, scikit-learn).

Модель та же, что в ЛР 7 (вариант А из ЛР 10): логистическая регрессия на 165 признаках транзакции, обученная
на размеченных транзакциях шагов 1-30. Скрипт проверяет, что признаки совпали с версией v2 по sha256 содержимого,
а коэффициенты с ЛР 7 по отпечатку, и записывает model/model_v1.json: коэффициенты, свободный член и параметры
обрезки и масштаба. Данных отдельных транзакций в файле нет.

Запуск из папки lab11:  python tools/build_model.py
Переменная AML_DATA_DIR: папка с elliptic_txs_features.csv, elliptic_txs_classes.csv, elliptic_txs_edgelist.csv.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
for _lab in ("lab06", "lab07"):
    sys.path.insert(0, str(LAB.parent / _lab))
import baseline as b  # noqa: E402
import prepare_v2 as p  # noqa: E402

OUT = LAB / "model" / "model_v1.json"
LR7_FINGERPRINT = "7eebcedd498ba3fd801790b19be1dc4e98cf6fc0ca499bb2cdd72eb1aa557a41"
OUT_OF_RANGE_SHARE = 0.01        # порог флага: не больше 1% транзакций обучения получают пометку


def floats(a):
    return [float(v) for v in np.asarray(a, dtype=np.float64)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data_dir = os.environ.get("AML_DATA_DIR")
    if not data_dir:
        raise SystemExit("задайте AML_DATA_DIR: папка с исходными CSV Elliptic")
    p.check_files(Path(data_dir))                       # те же файлы, что в версии v1
    ell = p.prepare_elliptic(Path(data_dir))           # тот же код, что собрал версию v2 в ЛР 6
    manifest = b.load_manifest()
    for name, arr in (("X_nn", ell["X_nn"]), ("X_raw", ell["X_raw"])):
        meta = manifest["elliptic"]["массивы"][name]
        if p.content_sha256(arr) != meta["sha256 содержимого"]:
            raise SystemExit(f"{name} не совпал с версией v2: параметры масштаба были бы другими")
    names, cols = b.elliptic_features()
    if list(cols) != list(range(165)) or list(names) != list(p.ELLIPTIC_FEATURES):
        raise SystemExit("порядок признаков отличается от столбцов CSV: модуль ждет признаки в порядке файла")

    split, y = np.asarray(ell["split"]), np.asarray(ell["y"]).astype(np.int64)
    y = np.where(split == "test", -1, y)                # метки теста не нужны и сразу скрываются
    train = (split == "train") & (y >= 0)
    model = b.fit(ell["X_nn"][train], y[train])
    fingerprint = b.model_fingerprint(model)
    if fingerprint != LR7_FINGERPRINT:
        raise SystemExit("модель не совпала с ЛР 7: проверьте версии библиотек")

    params = ell["params"]
    raw = ell["X_raw"].astype(np.float64)
    out = ((raw < params["lo"]) | (raw > params["hi"])).sum(axis=1)   # сколько признаков обрезка меняет
    tr_rows, va_rows = split == "train", split == "val"
    threshold = next(t for t in range(1, 166) if (out[tr_rows] >= t).mean() <= OUT_OF_RANGE_SHARE)

    doc = {
        "name": "А: логистическая регрессия на 165 признаках транзакции (baseline ЛР 7)",
        "model_version": "1.0",
        "data_version": "v2",
        "trained_on": f"шаги 1-30 Elliptic, {int(train.sum())} транзакций с меткой",
        "features": list(names),
        "feature_types": ["локальный" if i < 93 else "агрегат по соседям" for i in range(165)],
        "clip_lo": floats(params["lo"]), "clip_hi": floats(params["hi"]),
        "mean": floats(params["mean"]), "std": floats(params["std"]),
        "coef": floats(model.coef_[0]), "intercept": float(model.intercept_[0]),
        "scaled_dtype": "float32",
        "out_of_range": {"threshold_features": int(threshold),
                         "share_train": round(float((out[tr_rows] >= threshold).mean()), 6),
                         "share_validation": round(float((out[va_rows] >= threshold).mean()), 6),
                         "rule": "пометка, если обрезка меняет не меньше threshold_features признаков транзакции; "
                                 "порог выбран так, чтобы помечалось не больше 1% транзакций шагов 1-30"},
        "quality": {"period": "шаги 31-35, транзакции с меткой", "k": 640, "found": 512, "illicit": 690,
                    "recall_at_640": 0.742, "precision_at_640": 0.8, "precision_at_100": 0.84, "source": "ЛР 8-10"},
        "lr7": {"fingerprint": fingerprint, "settings_sha256": b.settings_sha256()},
        "note": "коэффициенты и параметры масштаба это сводные числа по шагам 1-30; данных отдельных транзакций "
                "в файле нет (лицензия Elliptic CC BY-NC-ND 4.0)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("model:", OUT.name, "| sha256:", hashlib.sha256(text.encode("utf-8")).hexdigest())
    print("ЛР 7 отпечаток совпал:", fingerprint[:16], "| порог вне диапазона:", threshold,
          "| доля на обучении:", doc["out_of_range"]["share_train"], "| на валидации:",
          doc["out_of_range"]["share_validation"])


if __name__ == "__main__":
    main()
