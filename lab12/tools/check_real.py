"""Проверка модуля 1.1 на настоящем периоде Elliptic (шаги 31-35, валидация ЛР 8-11). Нужны исходные CSV, numpy, pandas.

Часть 1. Слой знаний не меняет оценки и порядок очереди: оценки транзакций с меткой сверяются с ЛР 7, их отпечаток
с ЛР 9, состав первых 640 с ЛР 9-11. В реестре 1.0 только синтетические записи, поэтому у настоящих карточек
проверенных сведений о соседях нет, и это должно быть видно в карточке, а не скрыто.

Часть 2. Сводная симуляция обратной связи. Специалист разбирает первые 640 карточек; для транзакций с меткой его
решение совпадает с меткой (допущение «специалист не ошибается»), для транзакций без метки решения нет. Эксперт
принимает решения, собирается версия 1.1 реестра, очередь строится заново. Считается, как проверенные решения
меняют сигнал окружения K3 у следующих карточек и у остальных транзакций периода. Метки читаются только для
симуляции и сверки, на вход модели они не попадают.

В results/real_check.json пишутся только сводные числа (R4). Журнал симуляции, реестр 1.1 и полный ответ с txId
Elliptic пишутся вне папки репозитория: в AML_LR12_OUTPUT или в папку lr12_output рядом с массивами v2. Папку lab12
загружают на GitHub перетаскиванием, а при этом .gitignore не действует.

Запуск из папки lab12:  python tools/check_real.py [--out файл]   (по умолчанию results/real_check.json)
Переменные: AML_DATA_DIR (исходные CSV), AML_PREPARED_DIR (массивы v2 для сверки с ЛР 7), AML_LR12_OUTPUT (по желанию).
"""
import hashlib
import json
import os
import platform
import sys
import tempfile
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
from aml_queue import core  # noqa: E402
from aml_queue.cases import Server, write_config  # noqa: E402

STEPS = (31, 35)
K = 640
OUT = LAB / "results" / "real_check.json"
FIXED_TIME = "2026-12-17T12:00:00Z"


def composition(txs, lab_of):
    return {"незаконных": int(sum(lab_of[t] == 1 for t in txs)), "законных": int(sum(lab_of[t] == 0 for t in txs)),
            "без метки": int(sum(lab_of[t] == -1 for t in txs))}


def precision(comp):
    n = comp["незаконных"] + comp["законных"]
    return round(comp["незаконных"] / n, 3) if n else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ["AML_QUEUE_FIXED_TIME"] = FIXED_TIME          # время записей журнала симуляции: файлы повторяются
    out_file = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else OUT
    out_dir = Path(os.environ.get("AML_LR12_OUTPUT") or Path(os.environ["AML_PREPARED_DIR"]).resolve().parent / "lr12_output")
    if LAB.resolve() in [out_dir.resolve(), *out_dir.resolve().parents]:
        raise SystemExit("журнал и ответы с txId Elliptic нельзя класть внутрь папки lab12 (R4)")
    out_dir.mkdir(parents=True, exist_ok=True)
    journal, v11 = out_dir / "feedback_real_sim.jsonl", out_dir / "knowledge_v1.1_real_sim.json"
    for own in (journal, v11):                  # файлы прошлого запуска этого же скрипта
        own.unlink(missing_ok=True)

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
    lab_of = {t: int(y) for t, y in zip(ids, y_all)}
    read_s = time.perf_counter() - t0

    cfg = dict(core.load_config(), feedback_file=str(journal))
    module = core.QueueModule(cfg)
    t0 = time.perf_counter()
    code, direct = module.queue(request)
    direct_s = time.perf_counter() - t0
    assert code == 200 and direct["status"] == "ok", (code, direct.get("error"))

    body = json.dumps(request, ensure_ascii=False).encode("utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        srv = Server(write_config(tmp, "real", "journal.jsonl", demo=False))   # та же версия, что у прямого вызова
        try:
            t0 = time.perf_counter()
            http_code, via_http = srv.call("POST", "/queue", raw=body)
            http_s = time.perf_counter() - t0
        finally:
            srv.stop()
    same_http = http_code == 200 and json.dumps(via_http, sort_keys=True) == json.dumps(direct, sort_keys=True)

    # часть 1: сверка с ЛР 7 и ЛР 9, оценки транзакций с меткой в порядке строк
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
    fp_lr9 = lr9["модели"]["baseline"]["отпечаток оценок валидации"]
    main_metrics = ev.period_metrics(y_lab, risk_lab, ids_lab, K)
    queue_ids = [c["txId"] for c in direct["queue"]]
    cards = direct["queue"]
    rules = {}
    for c in cards:
        key = f"{c['knowledge']['rule_K3']['decision']}, уверенность {c['knowledge']['rule_K3']['confidence']}"
        rules[key] = rules.get(key, 0) + 1

    # часть 2: симуляция решений специалиста по первым 640 и проверки экспертом
    decided = []
    for c in cards:
        y = lab_of[c["txId"]]
        if y == -1:
            continue
        action, reason = ("confirm", "pattern") if y == 1 else ("reject", "explained")
        code, res = module.feedback({"period": request["period"], "txId": c["txId"], "action": action, "actor": "U01",
                                     "reason_code": reason})
        assert code == 200, res
        code, res = module.review({"event_id": res["event"]["event_id"], "verdict": "accept", "actor": "EXP01",
                                   "reason": "симуляция: решение совпадает с меткой Elliptic"})
        assert code == 200, res
        decided.append(c["txId"])
    build = core.build_knowledge(module, v11)
    module11 = core.QueueModule(dict(cfg, knowledge_file=str(v11), knowledge_sha256=build["sha256"]))
    t0 = time.perf_counter()
    code, after = module11.queue(request)
    after_s = time.perf_counter() - t0
    assert code == 200 and after["status"] == "ok", (code, after.get("error"))
    new_ids = [c["txId"] for c in after["queue"]]
    risk_after = {c["txId"]: c["risk"] for c in after["queue"]}
    risk_before = {c["txId"]: c["risk"] for c in cards}
    common = set(risk_after) & set(risk_before)
    yes_cards = [c["txId"] for c in after["queue"] if c["knowledge"]["rule_K3"]["decision"] == core.RULE_YES]
    conflict_cards = [c["txId"] for c in after["queue"] if "model_rule_conflict" in c["flags"]]
    with_verified = [c["txId"] for c in after["queue"] if c["knowledge"]["unverified"] < c["knowledge"]["neighbours"]]

    # сигнал K3 у всех транзакций периода, кроме решенных: правило по реестру 1.1
    _, _, _, pairs, _, _ = core.validate_request(request, cfg, 165)
    adj = core.neighbours_of(pairs)
    rank_after = {t: i for i, (t, _, _, _) in enumerate(
        sorted(module11.score_all(ids, raw.tolist()), key=lambda s: (-s[1], s[0])))}
    decided_set = set(decided)
    rest = [t for t in ids if t not in decided_set]
    rank_rest = {t: i for i, t in enumerate(sorted(rest, key=lambda t: rank_after[t]))}
    yes_all = [t for t in rest
               if core.knowledge_block(t, adj, module11.knowledge, {}, None)["rule_K3"]["decision"] == core.RULE_YES]
    yes_out = [t for t in yes_all if rank_rest[t] >= K]
    base_comp = composition(rest, lab_of)
    # для сравнения: то же правило по полным меткам соседей (метки есть только у части, это оценка, а не вход модуля)
    full_rule = {"правило «1», незаконных": 0, "правило «1», законных": 0, "правило «0», законных": 0,
                 "правило «0», незаконных": 0}
    for t in yes_all:
        if lab_of[t] < 0:
            continue
        ill = sum(1 for v in adj.get(t, []) if lab_of[v] == 1)
        lic = sum(1 for v in adj.get(t, []) if lab_of[v] == 0)
        rule = "1" if ill >= 1 and ill >= lic else "0"
        full_rule[f"правило «{rule}», {'незаконных' if lab_of[t] == 1 else 'законных'}"] += 1
    confirmed = [t for t in decided if lab_of[t] == 1]
    nb_conf = composition([v for t in confirmed for v in adj.get(t, [])], lab_of)

    out = {
        "период": "Elliptic, шаги 31-35 (валидация ЛР 8-11)", "транзакций": len(ids), "связей": direct["counts"]["edges"],
        "транзакций с меткой": int(lab.sum()), "незаконных": int((y_all == 1).sum()), "k": K,
        "модуль": {"версия": "1.1", "status": direct["status"], "модель": direct["model"]["name"],
                   "sha256 модели": direct["model"]["sha256"], "слой знаний": direct["knowledge"]["version"],
                   "sha256 слоя знаний": direct["knowledge"]["sha256"], "конфигурация": direct["config_version"],
                   "предупреждения": [w["code"] for w in direct["warnings"]]},
        "часть 1, сверка с ЛР 7 и ЛР 9": {
            "наибольшее расхождение оценки с ЛР 7": float(np.abs(risk_lab - lr7_risk).max()),
            "отпечаток оценок с меткой": fp_module, "отпечаток в ЛР 9 (baseline)": fp_lr9,
            "отпечатки совпали": fp_module == fp_lr9,
            "найдено в первых 640 среди транзакций с меткой": main_metrics["найдено"],
            "Recall@640": round(main_metrics["Recall@k"], 6), "в ЛР 7-11": "512 из 690, Recall@640 0,742",
            "первые 640": composition(queue_ids, lab_of),
            "в ЛР 9-11": {"незаконных": 67, "законных": 15, "без метки": 558}},
        "часть 1, слой знаний в карточках": {
            "решено по реестру 1.0": direct["counts"]["already_decided"],
            "карточек с проверенными соседями": sum(c["knowledge"]["unverified"] < c["knowledge"]["neighbours"]
                                                    for c in cards),
            "карточек без соседей": sum(c["knowledge"]["neighbours"] == 0 for c in cards),
            "карточек с источником «нет знания»": sum(any(s["kind"] == "нет знания" for s in c["sources"]) for c in cards),
            "правило K3 в карточках": rules,
            "пометка model_rule_conflict": sum("model_rule_conflict" in c["flags"] for c in cards),
            "пометка out_of_range": sum("out_of_range" in c["flags"] for c in cards)},
        "часть 2, симуляция обратной связи": {
            "допущение": "для транзакций с меткой среди первых 640 решение специалиста совпадает с меткой Elliptic, "
                         "для транзакций без метки решения нет; эксперт принимает все решения",
            "решений специалиста": len(decided), "из них confirm": int(sum(lab_of[t] == 1 for t in decided)),
            "из них reject": int(sum(lab_of[t] == 0 for t in decided)),
            "соседи подтвержденных незаконных, с повторами": nb_conf,
            "версия реестра": build["version"], "записей в реестре 1.1": build["records"],
            "оценки модели после сборки": {
                "общих карточек в двух очередях": len(common),
                "наибольшее расхождение оценки": float(max(abs(risk_after[t] - risk_before[t]) for t in common)),
                "sha256 модели совпал": after["model"]["sha256"] == direct["model"]["sha256"]},
            "новые первые 640": {
                "решено, вне очереди": after["counts"]["already_decided"],
                "пришли с мест 641 и дальше": len(set(new_ids) - set(queue_ids)),
                "состав": composition(new_ids, lab_of),
                "карточек с проверенными соседями": len(with_verified),
                "правило K3 «1, передать на проверку»": len(yes_cards),
                "состав карточек с правилом «1»": composition(yes_cards, lab_of),
                "пометка model_rule_conflict": len(conflict_cards),
                "состав карточек с пометкой": composition(conflict_cards, lab_of)},
            "весь период, кроме решенных": {
                "транзакций": len(rest), "состав периода": base_comp,
                "доля незаконных среди размеченных": precision(base_comp),
                "правило K3 «1» по реестру 1.1": len(yes_all), "состав с правилом «1»": composition(yes_all, lab_of),
                "доля незаконных среди размеченных с правилом «1»": precision(composition(yes_all, lab_of)),
                "те же размеченные по полным меткам соседей": full_rule,
                "из них за первыми 640 новой очереди": len(yes_out),
                "состав за первыми 640": composition(yes_out, lab_of)}},
        "HTTP": {"код": http_code, "ответ совпал с прямым вызовом": same_http,
                 "размер тела, МБ": round(len(body) / 2 ** 20, 1)},
        "время, с": {"чтение CSV и сборка запроса": round(read_s, 1), "модуль напрямую": round(direct_s, 2),
                     "модуль по HTTP": round(http_s, 2), "очередь с реестром 1.1": round(after_s, 2)},
        "файлы вне репозитория": {
            "real_period_31_35.json": hashlib.sha256((json.dumps(direct, ensure_ascii=False, indent=1) + "\n")
                                                     .encode("utf-8")).hexdigest(),
            "feedback_real_sim.jsonl": hashlib.sha256(journal.read_bytes()).hexdigest(),
            "knowledge_v1.1_real_sim.json": build["sha256"]},
        "окружение": {"python": platform.python_version(), "система": f"{platform.system()} {platform.release()}"},
    }
    (out_dir / "real_period_31_35.json").write_text(json.dumps(direct, ensure_ascii=False, indent=1) + "\n",
                                                    encoding="utf-8", newline="\n")
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
