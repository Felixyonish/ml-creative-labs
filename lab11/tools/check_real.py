"""Проверка модуля на настоящем периоде Elliptic (шаги 31-35, валидация ЛР 8-10). Нужны исходные CSV, numpy, pandas.

Скрипт собирает запрос из исходного файла признаков (165 чисел каждой транзакции и связи внутри шагов 31-35,
без меток и номера шага), отправляет его модулю напрямую и по HTTP в отдельном процессе и сверяет результат с ЛР 7:
оценки транзакций с меткой, их отпечаток (как в ЛР 9) и Recall@640. Метки читаются только для сверки, модулю
они не передаются. В results/real_check.json пишутся только сводные числа: оценки отдельных транзакций Elliptic
не публикуются (R4), поэтому полный ответ пишется вне папки репозитория: в AML_LR11_OUTPUT или, если она не задана,
в папку lr11_output рядом с массивами v2. Папку lab11 загружают на GitHub перетаскиванием, а при этом .gitignore
не действует, так что внутри lab11 такой файл оказаться не должен.

Запуск из папки lab11:  python tools/check_real.py [--out файл]   (по умолчанию results/real_check.json)
Переменные: AML_DATA_DIR (исходные CSV), AML_PREPARED_DIR (массивы v2 для сверки с ЛР 7), AML_LR11_OUTPUT (куда
положить полный ответ, по желанию).
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB))
for _lab in ("lab06", "lab07", "lab08", "lab09"):
    sys.path.insert(0, str(LAB.parent / _lab))
import baseline as b  # noqa: E402
import eval_v1 as ev  # noqa: E402
import experiment_h1 as h1  # noqa: E402
from aml_queue.cases import Server, make_configs  # noqa: E402
from aml_queue.core import QueueModule, load_config  # noqa: E402

STEPS = (31, 35)
K = 640
OUT = LAB / "results" / "real_check.json"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out_file = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else OUT
    data_dir = Path(os.environ["AML_DATA_DIR"])
    t0 = time.perf_counter()
    feat = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    period = feat[(feat[1] >= STEPS[0]) & (feat[1] <= STEPS[1])]
    ids = period[0].astype(np.int64).tolist()
    raw = period.iloc[:, 2:].to_numpy(dtype=np.float64)          # 165 признаков, без txId и номера шага
    idset = set(ids)
    e = edges[edges["txId1"].isin(idset) & edges["txId2"].isin(idset)]
    request = {"period": "Elliptic, шаги 31-35", "transactions": [{"txId": t, "features": row.tolist()}
                                                                   for t, row in zip(ids, raw)],
               "edges": e[["txId1", "txId2"]].astype(np.int64).values.tolist(), "k": K}
    labels = dict(zip(classes["txId"], classes["class"].astype(str)))
    y_all = np.array([1 if labels[t] == "1" else 0 if labels[t] == "2" else -1 for t in ids])
    read_s = time.perf_counter() - t0

    module = QueueModule(load_config())
    t0 = time.perf_counter()
    code, direct = module.queue(request)
    direct_s = time.perf_counter() - t0
    assert code == 200 and direct["status"] == "ok", (code, direct.get("error"))

    body = json.dumps(request, ensure_ascii=False).encode("utf-8")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        srv = Server(make_configs(tmp)["основная"][0])
        try:
            t0 = time.perf_counter()
            http_code, via_http = srv.call("POST", "/queue", raw=body)
            http_s = time.perf_counter() - t0
        finally:
            srv.stop()
    same_http = http_code == 200 and json.dumps(via_http, sort_keys=True) == json.dumps(direct, sort_keys=True)

    # сверка с ЛР 7: оценки транзакций с меткой в порядке строк, как в ЛР 9
    scored = {t: risk for t, risk, _, _ in module.score_all(ids, raw.tolist())}
    lab = y_all >= 0
    risk_lab = np.array([scored[t] for t, ok in zip(ids, lab) if ok])
    ids_lab, y_lab = np.array(ids)[lab], y_all[lab]
    arrays, _, _ = b.load_v2(os.environ["AML_PREPARED_DIR"])
    names, cols = b.elliptic_features()
    masks = b.elliptic_masks(arrays)
    lr7 = b.fit(arrays["elliptic_X_nn"][:, cols][masks["train"]], arrays["elliptic_y"][masks["train"]])
    order = {t: i for i, t in enumerate(arrays["elliptic_txId"])}
    lr7_risk = b.score(lr7, arrays["elliptic_X_nn"][:, cols][[order[t] for t in ids_lab]])
    lr9 = json.loads((LAB.parent / "lab09" / "results" / "summary.json").read_text(encoding="utf-8"))
    fp_module = h1.array_fingerprint(risk_lab)
    main_metrics = ev.period_metrics(y_lab, risk_lab, ids_lab, K)

    queue_ids = [c["txId"] for c in direct["queue"]]
    lab_of = dict(zip(ids, y_all))
    comp = {"без метки": int(sum(lab_of[t] == -1 for t in queue_ids)), "незаконных": int(sum(lab_of[t] == 1 for t in queue_ids)),
            "законных": int(sum(lab_of[t] == 0 for t in queue_ids))}
    out_dir = Path(os.environ.get("AML_LR11_OUTPUT") or Path(os.environ["AML_PREPARED_DIR"]).resolve().parent / "lr11_output")
    if LAB.resolve() in [out_dir.resolve(), *out_dir.resolve().parents]:
        raise SystemExit("полный ответ нельзя класть внутрь папки lab11: в нем оценки транзакций Elliptic (R4)")
    FULL = out_dir / "real_period_31_35.json"
    FULL.parent.mkdir(parents=True, exist_ok=True)
    full_text = json.dumps(direct, ensure_ascii=False, indent=1) + "\n"
    FULL.write_text(full_text, encoding="utf-8", newline="\n")

    out = {
        "период": "Elliptic, шаги 31-35 (валидация ЛР 8-10)", "транзакций": len(ids), "связей": direct["counts"]["edges"],
        "транзакций с меткой": int(lab.sum()), "незаконных": int((y_all == 1).sum()), "k": K,
        "модуль": {"status": direct["status"], "модель": direct["model"]["name"], "sha256 модели": direct["model"]["sha256"],
                   "конфигурация": direct["config_version"], "предупреждения": [w["code"] for w in direct["warnings"]]},
        "сверка с ЛР 7": {
            "наибольшее расхождение оценки с ЛР 7": float(np.abs(risk_lab - lr7_risk).max()),
            "отпечаток оценок с меткой": fp_module,
            "отпечаток в ЛР 9 (baseline)": lr9["модели"]["baseline"]["отпечаток оценок валидации"],
            "отпечатки совпали": fp_module == lr9["модели"]["baseline"]["отпечаток оценок валидации"],
            "найдено в первых 640 среди транзакций с меткой": main_metrics["найдено"],
            "Recall@640": round(main_metrics["Recall@k"], 6), "в ЛР 7-10": "512 из 690, Recall@640 0,742"},
        "первые 640 полной очереди": {**comp, "в ЛР 9 у baseline": {"без метки": 558, "незаконных": 67, "законных": 15}},
        "пометка вне диапазона обучения": {"карточек из 640": sum("out_of_range" in c["flags"] for c in direct["queue"])},
        "HTTP": {"код": http_code, "ответ совпал с прямым вызовом": same_http, "размер тела, МБ": round(len(body) / 2 ** 20, 1)},
        "время, с": {"чтение CSV и сборка запроса": round(read_s, 1), "модуль напрямую": round(direct_s, 2),
                     "модуль по HTTP": round(http_s, 2)},
        "полный ответ": {"файл": "real_period_31_35.json вне папки репозитория (оценки отдельных транзакций, R4)",
                         "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()},
        "окружение": {"python": platform.python_version(), "система": f"{platform.system()} {platform.release()}"},
    }
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
