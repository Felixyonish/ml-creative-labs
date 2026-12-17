"""Сложные случаи и примеры запуска: python -m aml_queue run (из папки lab11).

Модуль поднимается отдельным процессом (python -m aml_queue.server) на свободном порту, и каждый случай
отправляется по HTTP, как его отправлял бы интерфейс. Для каждого случая записываются вход, ожидаемое
и фактическое поведение. Журнал решений на время прогона свой, во временной папке, поэтому рабочий
runtime/decisions.jsonl не меняется. Второй процесс запускается с конфигурацией, где sha256 модели неверный:
так проверяется резервный путь.

Пишет: examples/*.json (запросы для ручного запуска), results/api_examples.json (запросы и полные ответы),
results/cases_results.json и results/cases_results.md (ожидаемое и фактическое поведение).
"""
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from .core import ROOT, QueueModule, load_config
from .synth import out_of_range_period, synthetic_period

FIXED_TIME = "2026-12-16T10:00:00Z"        # время записей журнала в примерах, чтобы файлы повторялись


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """Модуль в отдельном процессе с указанной конфигурацией."""

    def __init__(self, config_path):
        self.port = free_port()
        env = dict(os.environ, AML_QUEUE_FIXED_TIME=FIXED_TIME, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        # -S: без site-packages, так проверяется, что модулю сторонние библиотеки не нужны
        self.proc = subprocess.Popen([sys.executable, "-S", "-m", "aml_queue.server", "--config", str(config_path),
                                      "--port", str(self.port)], cwd=str(ROOT), env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                self.call("GET", "/health")
                return
            except OSError:
                time.sleep(0.2)
        self.stop()
        raise RuntimeError("модуль не запустился за 30 секунд")

    def call(self, method, path, body=None, raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8"))
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def raw_headers_only(self, path, content_length):
        """Запрос с заголовком Content-Length, но без тела: сервер должен отказать, не читая тело."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
            s.sendall((f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                       f"Content-Length: {content_length}\r\n\r\n").encode("ascii"))
            chunks = []
            while True:
                part = s.recv(65536)
                if not part:
                    break
                chunks.append(part)
        head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(body.decode("utf-8"))

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def make_configs(tmp):
    """Две конфигурации на время прогона: основная (как config.json, журнал во временной папке)
    и с неверным sha256 модели (резервный путь). Пределы и модель те же, что в config.json."""
    with open(ROOT / "config.json", encoding="utf-8") as fh:
        base = json.load(fh)
    out = {}
    for name, change in (("основная", {}), ("неверный sha256 модели", {"model_sha256": "0" * 64})):
        cfg = dict(base, **change)
        cfg["model_file"] = str((ROOT / base["model_file"]).resolve())
        cfg["journal_file"] = str(Path(tmp) / f"journal_{len(out)}.jsonl")
        path = Path(tmp) / f"config_{len(out)}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        out[name] = (path, cfg)
    return out


def summarize(code, body):
    """Короткое фактическое поведение: код, статус или ошибка, порядок очереди, предупреждения."""
    out = {"http": code, "status": body.get("status"), "error": body.get("error")}
    if "queue" in body:
        out["queue"] = [c["txId"] for c in body["queue"]]
        out["warnings"] = [w["code"] for w in body.get("warnings", [])]
    if "where" in body:
        out["where"] = body["where"]
    return out


def case_list(model):
    """Входы сложных случаев: обычный период, период с выбросом, пустой период и неверные запросы."""
    normal = synthetic_period(model)
    oor, odd_id = out_of_range_period(model)
    empty = {"period": "demo-empty", "transactions": [], "edges": []}
    tx0 = normal["transactions"][0]

    def with_tx(change, extra=None):
        req = json.loads(json.dumps({"period": "demo-bad", "transactions": [dict(tx0)], "edges": []}))
        change(req["transactions"][0])
        req.update(extra or {})
        return req

    paysim = with_tx(lambda t: t.update(features=[1.0, 0.0, 0.0, 0.0, 0.0, 12.3]))
    with_step = with_tx(lambda t: t.update(features=[32.0] + t["features"]))
    label = with_tx(lambda t: t.update({"class": "1"}))
    as_text = with_tx(lambda t: t["features"].__setitem__(4, "0.5"))
    nan_text = json.dumps(with_tx(lambda t: t["features"].__setitem__(7, float("nan"))), ensure_ascii=False)
    bad_id = with_tx(lambda t: t.update(txId="abc"))
    dup = {"period": "demo-bad", "transactions": [tx0, dict(tx0)], "edges": []}
    edge_out = {"period": "demo-bad", "transactions": [tx0], "edges": [[tx0["txId"], 1]]}
    k_zero = dict(normal, k=0)
    k_text = dict(normal, k="5")
    big = {"period": "demo-big", "transactions": [{"txId": 9_100_000_000 + i, "features": tx0["features"]}
                                                  for i in range(25_001)]}
    return normal, oor, odd_id, empty, {
        "paysim": paysim, "with_step": with_step, "label": label, "as_text": as_text, "nan_text": nan_text,
        "bad_id": bad_id, "dup": dup, "edge_out": edge_out, "k_zero": k_zero, "k_text": k_text, "big": big}


def body_record(body=None, raw=None, note=None, files=None):
    """Запрос в файле примеров целиком. Если тело совпадает с файлом из examples, записывается ссылка на файл;
    очень большой запрос заменяется описанием, размером и sha256."""
    for name, req in (files or {}).items():
        if body is not None and body == req:
            return {"body_same_as": f"examples/{name}.json"}
    if note is not None:
        data = raw if raw is not None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        return {"body_omitted": note, "body_bytes": len(data), "body_sha256": hashlib.sha256(data).hexdigest()}
    if raw is not None:
        return {"body_raw": raw.decode("utf-8")}
    return {"body": body}


def run_cases(out_dir=ROOT / "results", examples_dir=ROOT / "examples", quiet=False):
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    model = QueueModule(load_config()).model
    if model is None:
        raise SystemExit("модель не загрузилась: проверьте model/model_v1.json и model_sha256 в config.json")
    normal, oor, odd_id, empty, x = case_list(model)
    examples_dir.mkdir(parents=True, exist_ok=True)
    files = {"normal": normal, "out_of_range": oor, "empty": empty}
    for name, req in files.items():
        (examples_dir / f"{name}.json").write_text(json.dumps(req, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8", newline="\n")
    results, examples = [], []
    with tempfile.TemporaryDirectory() as tmp:
        configs = make_configs(tmp)
        main = Server(configs["основная"][0])
        try:
            def step(case, title, basis, method, path, expected, check, body=None, raw=None, note=None,
                     headers_only=None, config="основная", server=None):
                srv = server or main
                if headers_only is not None:
                    code, resp = srv.raw_headers_only(path, headers_only)
                    req_rec = {"body_omitted": f"тело не отправлялось, только заголовок Content-Length: {headers_only}"}
                else:
                    code, resp = srv.call(method, path, body=body, raw=raw)
                    req_rec = body_record(body, raw, note, files)
                actual = summarize(code, resp)
                ok = bool(check(code, resp))
                results.append({"case": case, "input": title, "basis": basis, "config": config,
                                "expected": expected, "actual": actual, "passed": ok})
                examples.append({"case": case, "config": config, "request": {"method": method, "path": path,
                                                                             **req_rec},
                                 "response": {"http_status": code, "body": resp}})
                say(f"{'да ' if ok else 'НЕТ'} {case}: {code} {actual.get('status') or ''} {actual.get('error') or ''}")
                return code, resp

            q = lambda r: [c["txId"] for c in r.get("queue", [])]  # noqa: E731
            code, first = step("normal", "синтетический закрытый период: 40 транзакций, 50 связей, k = 5",
                               "обычный сценарий", "POST", "/queue",
                               {"http": 200, "status": "ok", "queue": "5 карточек по убыванию risk"},
                               lambda c, r: c == 200 and r["status"] == "ok" and len(r["queue"]) == 5
                               and all(a["risk"] >= b["risk"] for a, b in zip(r["queue"], r["queue"][1:]))
                               and all(len(card["top_features"]) == 3 and card["explanation"] for card in r["queue"])
                               and r["human_decision_required"] is True, body=normal)
            top = first["queue"][0]
            adj = {}
            for a, c in normal["edges"]:
                adj.setdefault(a, []).append(c)
                adj.setdefault(c, []).append(a)
            neighbour = sorted(adj[top["txId"]])[0]
            step("knowledge_decision", f"решение «подозрительная» о транзакции {neighbour}, соседе первого места",
                 "журнал решений (слой знаний ЛР 10)", "POST", "/decision", {"http": 200, "status": "recorded"},
                 lambda c, r: c == 200 and r["status"] == "recorded",
                 body={"period": "demo-1", "txId": neighbour, "decision": "подозрительная", "actor": "analyst01"})
            step("knowledge", "тот же период после решения о соседе", "журнал попадает в карточку",
                 "POST", "/queue", {"http": 200, "status": "ok",
                                    "queue": "тот же порядок; в карточке первого места решение о соседе"},
                 lambda c, r: c == 200 and q(r) == q(first)
                 and r["queue"][0]["neighbours"]["decisions"]["подозрительная"] == 1
                 and "«подозрительная» 1" in r["queue"][0]["explanation"], body=normal)
            step("out_of_range", "период из 6 транзакций, у одной признаки в 1000 раз больше обычных",
                 "незнакомый вход: значения вне диапазона обучения", "POST", "/queue",
                 {"http": 200, "status": "ok", "queue": "карточка с пометкой out_of_range"},
                 lambda c, r: c == 200 and any(card["txId"] == odd_id and "out_of_range" in card["flags"]
                                               for card in r["queue"]), body=oor)
            step("empty", "пустой список транзакций", "корректный запрос без транзакций: не ошибка",
                 "POST", "/queue", {"http": 200, "status": "no_transactions", "queue": "пустая"},
                 lambda c, r: c == 200 and r["status"] == "no_transactions" and r["queue"] == [], body=empty)
            errors = [
                ("other_source", "6 чисел перевода PaySim вместо 165 признаков Elliptic", "другой источник данных",
                 "wrong_feature_count", dict(body=x["paysim"])),
                ("with_time_step", "166 чисел: номер шага вместе с признаками", "R3: номер шага не вход модели",
                 "wrong_feature_count", dict(body=x["with_step"])),
                ("label_field", "у транзакции поле class с меткой", "R3: метки не вход модели", "forbidden_field",
                 dict(body=x["label"])),
                ("not_number", "признак строкой \"0.5\"", "контракт: только числа", "feature_must_be_number",
                 dict(body=x["as_text"])),
                ("not_finite", "признак NaN", "контракт: только конечные числа", "feature_not_finite",
                 dict(raw=x["nan_text"].encode("utf-8"))),
                ("bad_txid", "txId строкой", "контракт: txId целое", "txid_must_be_integer", dict(body=x["bad_id"])),
                ("duplicate_txid", "одна транзакция дважды", "контракт: txId без повторов", "duplicate_txid",
                 dict(body=x["dup"])),
                ("edge_outside", "связь с транзакцией не из периода", "связи только внутри периода",
                 "edge_outside_period", dict(body=x["edge_out"])),
                ("k_zero", "k = 0", "контракт: k от 1 до 5000", "k_out_of_range", dict(body=x["k_zero"])),
                ("k_text", "k строкой \"5\"", "контракт: k целое", "k_must_be_integer", dict(body=x["k_text"])),
                ("not_object", "массив [1, 2] вместо объекта", "контракт: JSON-объект", "object_required",
                 dict(raw=b"[1, 2]")),
                ("invalid_json", "обрезанный JSON", "контракт: корректный JSON", "invalid_json",
                 dict(raw='{"period": "demo-1", "transactions": ['.encode("utf-8"))),
                ("too_many", "25 001 транзакция", "предел max_transactions = 25 000", "too_many_transactions",
                 dict(body=x["big"], note="25 001 копия первой транзакции normal с txId от 9 100 000 000")),
                ("decision_invalid", "решение «мошенник»", "решение только из трех вариантов", "decision_invalid",
                 dict(body={"period": "demo-1", "txId": neighbour, "decision": "мошенник", "actor": "analyst01"},
                      path="/decision")),
            ]
            for case, title, basis, err, kw in errors:
                path = kw.pop("path", "/queue")
                step(case, title, basis, "POST", path, {"http": 400, "error": err},
                     lambda c, r, err=err: c == 400 and r.get("error") == err, **kw)
            step("body_too_large", "заголовок Content-Length: 200 000 000 байт", "предел max_body_bytes = 128 МБ",
                 "POST", "/queue", {"http": 413, "error": "body_too_large"},
                 lambda c, r: c == 413 and r.get("error") == "body_too_large", headers_only=200_000_000)
            step("unknown_path", "POST /search", "неизвестный путь", "POST", "/search",
                 {"http": 404, "error": "not_found"}, lambda c, r: c == 404 and r.get("error") == "not_found",
                 body={"query": "x"})
            step("health", "GET /health", "состояние модуля", "GET", "/health", {"http": 200, "status": "ok"},
                 lambda c, r: c == 200 and r["status"] == "ok" and r["journal"]["records"] == 1)
        finally:
            main.stop()

        broken = Server(configs["неверный sha256 модели"][0])
        try:
            cfg_name = "неверный sha256 модели"
            step("fallback_no_journal", "обычный период, модель недоступна, журнал пуст",
                 "резервный путь без решений о соседях", "POST", "/queue",
                 {"http": 200, "status": "fallback", "queue": "пустая, предупреждение no_journal_decisions"},
                 lambda c, r: c == 200 and r["status"] == "fallback" and r["queue"] == []
                 and {"model_unavailable", "no_journal_decisions"} <= {w["code"] for w in r["warnings"]},
                 body=normal, config=cfg_name, server=broken)
            step("fallback_decision", f"решение «подозрительная» о транзакции {neighbour}",
                 "журнал работает и без модели", "POST", "/decision", {"http": 200, "status": "recorded"},
                 lambda c, r: c == 200 and r["record"]["mode"] == "fallback",
                 body={"period": "demo-1", "txId": neighbour, "decision": "подозрительная", "actor": "analyst01"},
                 config=cfg_name, server=broken)
            step("fallback", "тот же период после решения", "резервный путь: правило ЛР 6 по решениям о соседях",
                 "POST", "/queue", {"http": 200, "status": "fallback",
                                    "queue": "соседи транзакции с решением, risk = null"},
                 lambda c, r: c == 200 and r["status"] == "fallback" and len(r["queue"]) >= 1
                 and all(card["risk"] is None and neighbour in [n["txId"] for n in card["neighbours"]["with_decisions"]]
                         for card in r["queue"]), body=normal, config=cfg_name, server=broken)
        finally:
            broken.stop()

    module = QueueModule(load_config())
    env = {"python": platform.python_version(), "система": f"{platform.system()} {platform.release()}",
           "модуль": __version__, "конфигурация": module.cfg["config_version"],
           "модель": module.model_info()["name"], "sha256 модели": module.model["sha256"],
           "версия данных модели": module.model["data_version"], "шаблон объяснения": module.cfg["explanation_template"],
           "сторонние библиотеки": "не используются", "время записей журнала в примерах": FIXED_TIME}
    out_dir.mkdir(parents=True, exist_ok=True)
    write(out_dir / "api_examples.json", {"environment": env, "examples": examples})
    write(out_dir / "cases_results.json", {"environment": env, "passed": sum(r["passed"] for r in results),
                                           "total": len(results), "cases": results})
    lines = ["# Сложные случаи: ожидаемое и фактическое поведение", "",
             "Файл собирает `python -m aml_queue run`, полные запросы и ответы в api_examples.json.", "",
             "| Случай | Что подается | Ожидается | Фактически | Совпало |", "|---|---|---|---|---|"]
    for r in results:
        exp, act = r["expected"], r["actual"]
        e = f"{exp['http']}, " + (exp.get("status") or exp.get("error") or "") + \
            (f"; {exp['queue']}" if exp.get("queue") else "")
        a = f"{act['http']}, " + (act.get("status") if act.get("status") != "error" else act.get("error"))
        if act.get("queue") is not None and act["queue"]:
            a += ", очередь " + " ".join(str(t)[-4:] for t in act["queue"])
        lines.append(f"| {r['case']} | {r['input']} | {e} | {a} | {'да' if r['passed'] else 'нет'} |")
    lines += ["", f"Совпало {sum(r['passed'] for r in results)} из {len(results)}. В столбце «Фактически» у очереди "
                  "показаны последние 4 цифры txId."]
    (out_dir / "cases_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    say(f"Совпало {sum(r['passed'] for r in results)} из {len(results)}")
    return results


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
