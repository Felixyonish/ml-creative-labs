"""Сценарий ЛР 12 и сложные случаи: python -m aml_queue run (из папки lab12).

Модуль поднимается отдельным процессом (python -m aml_queue.server) на свободном порту, и каждый шаг отправляется
по HTTP, как его отправлял бы интерфейс. Сценарий: очередь синтетического периода, отказы с объяснением,
предложение исправления записи реестра (correct), эскалация сомнительной карточки (escalate), решения confirm
и reject, рассмотрение экспертом, сборка версии 1.1 слоя знаний и очередь с ней. Еще два процесса проверяют,
что модуль не прячет отсутствие знаний: с неверным sha256 слоя знаний и с неверным sha256 модели. Журнал и новая
версия слоя знаний на время прогона лежат во временной папке, рабочие runtime/feedback.jsonl и config.json
не меняются.

Пишет: examples/*.json (запросы для ручного запуска), results/api_examples.json (запросы и полные ответы),
results/cases_results.json и .md (ожидаемое и фактическое поведение), results/scenario_state.json (очередь,
решенные транзакции и журнал после каждого запроса очереди), results/feedback_journal_demo.jsonl (журнал после
сценария), results/knowledge_v1.1_demo.json (версия, собранная из принятых событий).
"""
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from .core import ROOT, QueueModule, event_status, load_config, read_feedback
from .synth import FIRST_ID, synthetic_period

FIXED_TIME = "2026-12-17T10:00:00Z"        # время записей журнала в примерах, чтобы файлы повторялись
# Сценарий и тесты идут на учебной версии слоя знаний 1.0, а не на рабочей из config.json: рабочую версию
# переключает ответственный (review_policy.md), а ожидаемые ответы сценария от этого меняться не должны
DEMO_KNOWLEDGE = {"knowledge_file": "knowledge/knowledge_v1.0.json",
                  "knowledge_sha256": "3c417e0571a67cc9358b49bc379b7ddf9b4ef5a8dc9b52a62737d6320cc45ba1"}


def T(n):
    """txId синтетической транзакции по номеру: T(8) = 9 000 000 008."""
    return FIRST_ID - 1 + n


def N(tx):
    return tx - FIRST_ID + 1


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def child_env():
    return dict(os.environ, AML_QUEUE_FIXED_TIME=FIXED_TIME, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")


class Server:
    """Модуль в отдельном процессе с указанной конфигурацией."""

    def __init__(self, config_path):
        self.port = free_port()
        # -S: без site-packages, так проверяется, что модулю сторонние библиотеки не нужны
        self.proc = subprocess.Popen([sys.executable, "-S", "-m", "aml_queue.server", "--config", str(config_path),
                                      "--port", str(self.port)], cwd=str(ROOT), env=child_env(),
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

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def run_cli(args, config_path):
    """Команда python -m aml_queue в отдельном процессе без site-packages: (код возврата, ответ JSON)."""
    proc = subprocess.run([sys.executable, "-S", "-m", "aml_queue", *args, "--config", str(config_path)],
                          cwd=str(ROOT), env=child_env(), capture_output=True)
    return proc.returncode, json.loads(proc.stdout.decode("utf-8"))


def demo_config():
    """Рабочая конфигурация с учебной версией знаний 1.0, пути абсолютные."""
    cfg = load_config()
    cfg["knowledge_file"] = str((ROOT / DEMO_KNOWLEDGE["knowledge_file"]).resolve())
    cfg["knowledge_sha256"] = DEMO_KNOWLEDGE["knowledge_sha256"]
    return cfg


def write_config(tmp, name, journal, demo=True, **change):
    """Конфигурация на время прогона: как config.json, но со слоем знаний 1.0 (demo=True), пути абсолютные,
    журнал во временной папке."""
    with open(ROOT / "config.json", encoding="utf-8") as fh:
        base = json.load(fh)
    cfg = dict(base, **(DEMO_KNOWLEDGE if demo else {}))
    for key in ("model_file", "knowledge_file"):
        cfg[key] = str((ROOT / cfg[key]).resolve())
    cfg["feedback_file"] = str(Path(tmp) / journal)
    cfg.update(change)
    path = Path(tmp) / f"config_{name}.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def summarize(code, body):
    """Короткое фактическое поведение: код, статус или ошибка, очередь и решенные, событие."""
    out = {"http": code, "status": body.get("status"), "error": body.get("error")}
    if "queue" in body:
        out["queue"] = [N(c["txId"]) for c in body["queue"]]
        out["already_decided"] = [N(d["txId"]) for d in body["already_decided"]]
        out["warnings"] = [w["code"] for w in body["warnings"]]
    if isinstance(body.get("event"), dict) and "event_id" in body["event"]:
        out["event_id"] = body["event"]["event_id"]
    if "events" in body and isinstance(body["events"], list):
        out["events"] = {e["event_id"]: e["current"] for e in body["events"]}
    return out


def snapshot(case, body, journal):
    """Состояние после запроса очереди: карточки, решенные транзакции с источником статуса и журнал."""
    events, _ = read_feedback(journal)
    return {"case": case, "status": body["status"], "knowledge_version": body["knowledge"].get("version"),
            "model_sha256": (body["model"]["sha256"] or "-")[:12],
            "queue": [{"n": N(c["txId"]), "risk": c["risk"], "rule_K3": c["knowledge"].get("rule_K3"),
                       "verified": [c["knowledge"].get("verified_illicit"), c["knowledge"].get("verified_licit"),
                                    c["knowledge"].get("unverified")],
                       "flags": c["flags"], "recommended_action": c["recommended_action"]} for c in body["queue"]],
            "already_decided": [{"n": N(d["txId"]), "status": d["status"], "source": d["source"],
                                 "on_review": [r["event_id"] for r in d["review"]]} for d in body["already_decided"]],
            "journal": [{"event_id": e["event_id"], "n": N(e["txId"]), "action": e["action"], "actor": e["actor"],
                         "status": event_status(e)} for e in events.values()]}


def requests_for(model):
    """Запросы сценария. Номера транзакций проверяются первым шагом: генератор синтетики детерминирован."""
    p = "demo-1"
    fb = lambda **kw: dict({"period": p}, **kw)  # noqa: E731
    return {
        "normal": synthetic_period(model),
        "correct": fb(txId=T(8), action="correct", actor="U01", reason_code="new_evidence", proposed_status="незаконная",
                      comment="по сведениям специалиста 8 входит в ту же цепочку переводов, что 1-7; запись 1.0 устарела"),
        "escalate": fb(txId=T(7), action="escalate", actor="U02", reason_code="conflict", explanation_usefulness=1,
                       comment="оценка модели высокая, единственный проверенный сосед 8 законный, по карточке решить нельзя"),
        "confirm": fb(txId=T(2), action="confirm", actor="U01", reason_code="E1", explanation_usefulness=2,
                      comment="часть цепочки 1-8, у соседа 3 проверенный статус «незаконная»"),
        "reject": fb(txId=T(5), action="reject", actor="U02", reason_code="explained",
                     comment="операция объяснима по сведениям специалиста"),
        "review_correct": {"event_id": "ev-000001", "verdict": "accept", "actor": "EXP01",
                           "reason": "сведения специалиста подтверждены, учебная запись 1.0 неверна"},
        "review_escalate": {"event_id": "ev-000002", "verdict": "accept", "actor": "EXP01", "status": "незаконная",
                            "reason": "после правки записи 8 законных проверенных соседей у 7 нет, цепочка 1-8 одна схема"},
        "review_confirm": {"event_id": "ev-000003", "verdict": "accept", "actor": "EXP01",
                           "reason": "подтверждаю, цепочка 1-8"},
        "review_reject": {"event_id": "ev-000004", "verdict": "reject", "actor": "EXP01",
                          "reason": "5 связана с 4 и 6 из той же цепочки, а у карточки пометка K6: без проверки "
                                    "отклонять нельзя"},
    }


def body_record(body, files):
    """Тело запроса для файла примеров: ссылка на файл из examples, если тело совпадает, иначе само тело."""
    for name, req in files.items():
        if body is not None and body == req:
            return {"body_same_as": f"examples/{name}.json"}
    return {} if body is None else {"body": body}


def run_cases(out_dir=ROOT / "results", examples_dir=ROOT / "examples", quiet=False):
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    model = QueueModule(load_config()).model
    if model is None:
        raise SystemExit("модель не загрузилась: проверьте model/model_v1.json и model_sha256 в config.json")
    r = requests_for(model)
    files = {k: r[k] for k in ("normal", "correct", "escalate", "review_correct", "review_escalate")}
    examples_dir.mkdir(parents=True, exist_ok=True)
    for name, req in files.items():
        (examples_dir / f"{name}.json").write_text(json.dumps(req, ensure_ascii=False, indent=1) + "\n",
                                                   encoding="utf-8", newline="\n")
    results, examples, states = [], [], []
    q = lambda b: [N(c["txId"]) for c in b.get("queue", [])]  # noqa: E731
    decided = lambda b: [N(d["txId"]) for d in b.get("already_decided", [])]  # noqa: E731
    card = lambda b, n: next(c for c in b["queue"] if N(c["txId"]) == n)  # noqa: E731
    flagged = lambda b, f: [N(c["txId"]) for c in b["queue"] if f in c["flags"]]  # noqa: E731
    risks = lambda b: {N(c["txId"]): c["risk"] for c in b["queue"]}  # noqa: E731

    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp) / "journal_main.jsonl"
        cfg_main = write_config(tmp, "main", journal.name)
        servers = {}

        def step(case, title, basis, method, path, expected, check, body=None, server="основная"):
            srv = servers[server]
            code, resp = srv.call(method, path, body=body)
            actual = summarize(code, resp)
            ok = bool(check(code, resp))
            results.append({"case": case, "input": title, "basis": basis, "config": server, "expected": expected,
                            "actual": actual, "passed": ok})
            examples.append({"case": case, "config": server, "request": {"method": method, "path": path,
                                                                         **body_record(body, files)},
                             "response": {"http_status": code, "body": resp}})
            if "queue" in resp:
                states.append(snapshot(case, resp, srv.journal))
            say(f"{'да ' if ok else 'НЕТ'} {case}: {code} {actual.get('status') or ''} {actual.get('error') or ''}")
            return resp

        servers["основная"] = Server(cfg_main)
        servers["основная"].journal = journal
        try:
            step("health_start", "GET /health до сценария", "состояние модуля и версии", "GET", "/health",
                 {"http": 200, "status": "ok", "what": "модель и слой знаний 1.0 загружены, журнал пуст"},
                 lambda c, b: c == 200 and b["status"] == "ok" and b["knowledge"]["version"] == "1.0"
                 and b["feedback"]["events"] == 0)
            step("knowledge", "GET /knowledge", "правила прослеживаются до источника", "GET", "/knowledge",
                 {"http": 200, "status": "ok", "what": "7 правил K1-K7, у каждого источник и место в коде"},
                 lambda c, b: c == 200 and [x["id"] for x in b["rules"]] == [f"K{i}" for i in range(1, 8)]
                 and all(x["source"] and x["where"] for x in b["rules"]))
            start = step("queue_start", "синтетический период demo-1: 40 транзакций, 50 связей, k = 5",
                         "очередь с источниками и статусами", "POST", "/queue",
                         {"http": 200, "status": "ok", "what": "очередь 2 4 5 1 7; решены 3 8 36 по реестру; "
                                                              "у 5 и 7 пометка model_rule_conflict"},
                         lambda c, b: c == 200 and q(b) == [2, 4, 5, 1, 7] and decided(b) == [3, 8, 36]
                         and flagged(b, "model_rule_conflict") == [5, 7] and b["human_decision_required"] is True
                         and all(x["sources"][0]["kind"] == "предположение модели" for x in b["queue"]),
                         body=r["normal"])
            step("refuse_correct_unverified", "correct для транзакции 7, у которой нет записи в реестре",
                 "править можно только проверенную запись", "POST", "/feedback",
                 {"http": 400, "error": "not_in_registry", "what": "отказ с подсказкой: confirm, reject или escalate"},
                 lambda c, b: c == 400 and b["error"] == "not_in_registry" and "escalate" in b["message"],
                 body=dict(r["correct"], txId=T(7)))
            step("refuse_actor_name", "actor «Иванов И.И.» вместо кода участника",
                 "в журнал пишется только код участника (ЛР 2)", "POST", "/feedback",
                 {"http": 400, "error": "actor_must_be_code"},
                 lambda c, b: c == 400 and b["error"] == "actor_must_be_code", body=dict(r["correct"], actor="Иванов И.И."))
            step("refuse_personal_comment", "в комментарии номер телефона",
                 "в журнале нет лишних персональных данных", "POST", "/feedback",
                 {"http": 400, "error": "personal_data_in_comment"},
                 lambda c, b: c == 400 and b["error"] == "personal_data_in_comment",
                 body=dict(r["correct"], comment="уточнил у клиента по телефону +7 900 000-00-00"))
            step("correct", "U01 предлагает исправить запись 8: «законная» на «незаконная»",
                 "случай 1: предложение исправления", "POST", "/feedback",
                 {"http": 200, "status": "pending_review", "what": "ev-000001; реестр и модель не меняются"},
                 lambda c, b: c == 200 and b["status"] == "pending_review" and b["event"]["event_id"] == "ev-000001"
                 and b["event"]["current_status"] == "законная" and b["knowledge_updated"] is False
                 and b["model_updated"] is False, body=r["correct"])
            step("queue_after_correct", "тот же период после правки", "правка ждет эксперта", "POST", "/queue",
                 {"http": 200, "status": "ok", "what": "очередь и оценки те же; у 8 в списке проверенных ссылка "
                                                       "на ev-000001, статус 8 в реестре прежний"},
                 lambda c, b: c == 200 and q(b) == q(start) and risks(b) == risks(start)
                 and b["already_decided"][1]["review"] == [{"event_id": "ev-000001", "action": "correct"}]
                 and b["already_decided"][1]["status"] == "законная" and card(b, 7)["knowledge"]["verified_licit"] == 1,
                 body=r["normal"])
            step("escalate", "U02 передает эксперту карточку 7: модель высоко, проверенный сосед законный",
                 "случай 2: эскалация сомнительной карточки", "POST", "/feedback",
                 {"http": 200, "status": "pending_review", "what": "ev-000002; карточка остается в очереди"},
                 lambda c, b: c == 200 and b["status"] == "pending_review" and b["event"]["event_id"] == "ev-000002"
                 and b["event"]["proposed_status"] is None, body=r["escalate"])
            step("queue_after_escalate", "тот же период после эскалации", "статус видно в карточке", "POST", "/queue",
                 {"http": 200, "status": "ok", "what": "7 на месте 5 с пометкой on_review, рекомендация "
                                                       "дождаться эксперта"},
                 lambda c, b: c == 200 and q(b) == q(start) and "on_review" in card(b, 7)["flags"]
                 and card(b, 7)["recommended_action"] == "дождаться решения эксперта"
                 and "на проверке у эксперта" in card(b, 7)["explanation"], body=r["normal"])
            step("refuse_second_event", "U01 подтверждает 7, пока эскалация не рассмотрена",
                 "одно открытое событие на транзакцию", "POST", "/feedback",
                 {"http": 409, "error": "open_event_exists", "what": "отказ со ссылкой на ev-000002"},
                 lambda c, b: c == 409 and b["error"] == "open_event_exists" and b["where"]["event_id"] == "ev-000002",
                 body=dict(r["confirm"], txId=T(7)))
            step("refuse_already_verified", "U02 подтверждает 3, у которой статус уже в реестре",
                 "проверенный статус меняется только правкой", "POST", "/feedback",
                 {"http": 409, "error": "already_verified"},
                 lambda c, b: c == 409 and b["error"] == "already_verified", body=dict(r["confirm"], txId=T(3), actor="U02"))
            step("confirm", "U01 подтверждает 2", "решение специалиста", "POST", "/feedback",
                 {"http": 200, "status": "recorded", "what": "ev-000003"},
                 lambda c, b: c == 200 and b["status"] == "recorded" and b["event"]["event_id"] == "ev-000003",
                 body=r["confirm"])
            step("reject", "U02 отклоняет 5 с причиной explained", "решение специалиста", "POST", "/feedback",
                 {"http": 200, "status": "recorded", "what": "ev-000004"},
                 lambda c, b: c == 200 and b["status"] == "recorded" and b["event"]["event_id"] == "ev-000004",
                 body=r["reject"])
            step("queue_after_decisions", "тот же период после решений по 2 и 5", "допуск K4: решенные вне очереди",
                 "POST", "/queue", {"http": 200, "status": "ok", "what": "очередь 4 1 7 6 28; решены 2 3 5 8 36"},
                 lambda c, b: c == 200 and q(b) == [4, 1, 7, 6, 28] and decided(b) == [2, 3, 5, 8, 36],
                 body=r["normal"])
            step("pending_list", "GET /feedback?status=pending_review", "что ждет эксперта", "GET",
                 "/feedback?status=pending_review", {"http": 200, "status": "ok", "what": "ev-000001 и ev-000002"},
                 lambda c, b: c == 200 and [e["event_id"] for e in b["events"]] == ["ev-000001", "ev-000002"])
            step("refuse_review_by_specialist", "U01 пытается принять свою правку ev-000001",
                 "принимает только эксперт", "POST", "/review", {"http": 403, "error": "role_not_allowed"},
                 lambda c, b: c == 403 and b["error"] == "role_not_allowed", body=dict(r["review_correct"], actor="U01"))
            step("review_correct", "EXP01 принимает правку ev-000001", "проверка ответственным", "POST", "/review",
                 {"http": 200, "status": "accepted", "what": "войдет в следующую версию реестра, сейчас реестр прежний"},
                 lambda c, b: c == 200 and b["status"] == "accepted" and b["knowledge_updated"] is False
                 and b["model_updated"] is False, body=r["review_correct"])
            step("refuse_escalate_without_status", "EXP01 принимает эскалацию ev-000002 без статуса",
                 "по эскалации эксперт решает статус сам", "POST", "/review", {"http": 400, "error": "status_required"},
                 lambda c, b: c == 400 and b["error"] == "status_required",
                 body={k: v for k, v in r["review_escalate"].items() if k != "status"})
            step("review_escalate", "EXP01 принимает эскалацию ev-000002 со статусом «незаконная»",
                 "проверка ответственным", "POST", "/review", {"http": 200, "status": "accepted"},
                 lambda c, b: c == 200 and b["status"] == "accepted" and b["review"]["status"] == "незаконная",
                 body=r["review_escalate"])
            step("review_confirm", "EXP01 принимает решение ev-000003", "проверка ответственным", "POST", "/review",
                 {"http": 200, "status": "accepted"}, lambda c, b: c == 200 and b["status"] == "accepted",
                 body=r["review_confirm"])
            step("review_reject", "EXP01 отклоняет решение ev-000004 с причиной", "отказ с объяснением",
                 "POST", "/review", {"http": 200, "status": "rejected", "what": "карточка 5 вернется в очередь"},
                 lambda c, b: c == 200 and b["status"] == "rejected" and "вернется" in b["next"],
                 body=r["review_reject"])
            step("refuse_review_again", "EXP01 повторно рассматривает ev-000004", "решение эксперта не переписывается",
                 "POST", "/review", {"http": 409, "error": "already_reviewed"},
                 lambda c, b: c == 409 and b["error"] == "already_reviewed", body=r["review_confirm"] | {
                     "event_id": "ev-000004"})
            step("queue_after_review", "тот же период после решений эксперта, реестр еще 1.0",
                 "принятое не попадает в знания сразу", "POST", "/queue",
                 {"http": 200, "status": "ok", "what": "очередь 4 5 1 6 28; решены 2 3 7 8 36; у 1 по правилу K3 "
                                                       "еще «0, оснований нет», оценки те же"},
                 lambda c, b: c == 200 and q(b) == [4, 5, 1, 6, 28] and decided(b) == [2, 3, 7, 8, 36]
                 and b["knowledge"]["version"] == "1.0" and card(b, 1)["knowledge"]["unverified"] == 2
                 and all(risks(start)[n] == v for n, v in risks(b).items() if n in risks(start)), body=r["normal"])
            step("journal_end", "GET /feedback", "журнал после сценария", "GET", "/feedback",
                 {"http": 200, "status": "ok", "what": "4 события: 3 приняты, 1 отклонено"},
                 lambda c, b: c == 200 and [e["current"] for e in b["events"]] == ["accepted"] * 3 + ["rejected"])
        finally:
            servers["основная"].stop()

        # новая версия слоя знаний собирается отдельной командой из принятых событий
        v11 = Path(tmp) / "knowledge_v1.1.json"
        rc, build = run_cli(["knowledge-build", "--out", str(v11)], cfg_main)
        exp_changes = [[8, "законная", "незаконная"], [7, None, "незаконная"], [2, None, "незаконная"]]
        ok = (rc == 0 and build["version"] == "1.1" and build["records"] == 5 and build["config_switched"] is False
              and [[N(x["txId"]), x["before"], x["after"]] for x in build["changes"]] == exp_changes
              and build["not_included"]["rejected"] == 1)
        results.append({"case": "knowledge_build", "input": "python -m aml_queue knowledge-build --out "
                                                            "knowledge_v1.1.json",
                        "basis": "новая версия знаний только из принятых событий", "config": "основная",
                        "expected": {"http": None, "status": "built", "what": "версия 1.1: 8 «законная» на «незаконная», "
                                                                              "7 и 2 «незаконная»; отклоненное ev-000004 "
                                                                              "не вошло"},
                        "actual": {"http": None, "status": build.get("status"), "error": None,
                                   "changes": [[N(x["txId"]), x["before"], x["after"]] for x in build["changes"]]},
                        "passed": ok})
        examples.append({"case": "knowledge_build", "config": "основная",
                         "request": {"command": "python -m aml_queue knowledge-build --config <конфигурация прогона> "
                                                "--out knowledge_v1.1.json"},
                         "response": {"exit_code": rc, "body": build}})
        say(f"{'да ' if ok else 'НЕТ'} knowledge_build: {build.get('status')} {build.get('version')}")

        extra = (("версия 1.1", journal.name, {"knowledge_file": str(v11), "knowledge_sha256": build["sha256"]}),
                 ("слой знаний недоступен", "journal_nok.jsonl", {"knowledge_sha256": "0" * 64}),
                 ("модель недоступна", "journal_nom.jsonl", {"model_sha256": "0" * 64}))
        try:
            for name, journal_name, change in extra:
                servers[name] = Server(write_config(tmp, f"cfg{len(servers)}", journal_name, **change))
                servers[name].journal = Path(tmp) / journal_name
            step("queue_v11", "тот же период с версией 1.1 и тем же журналом", "знания после проверки меняют "
                 "следующие решения", "POST", "/queue",
                 {"http": 200, "status": "ok", "what": "очередь 4 5 1 6 28; у 1 правило K3 «1» с высокой "
                                                       "уверенностью, у 6 «1» с низкой; модель и оценки те же"},
                 lambda c, b: c == 200 and q(b) == [4, 5, 1, 6, 28] and b["knowledge"]["version"] == "1.1"
                 and card(b, 1)["knowledge"]["rule_K3"] == {"decision": "1, передать на проверку", "confidence": "высокая"}
                 and card(b, 6)["knowledge"]["rule_K3"]["decision"] == "1, передать на проверку"
                 and b["model"]["sha256"] == start["model"]["sha256"]
                 and all(risks(start)[n] == v for n, v in risks(b).items() if n in risks(start)),
                 body=r["normal"], server="версия 1.1")
            step("queue_no_knowledge", "тот же период, sha256 слоя знаний неверный", "отсутствие знания не "
                 "прячется", "POST", "/queue",
                 {"http": 200, "status": "ok", "what": "очередь по модели 2 8 4 5 1, предупреждение "
                                                       "knowledge_unavailable, у карточек пометка no_knowledge"},
                 lambda c, b: c == 200 and q(b) == [2, 8, 4, 5, 1]
                 and "knowledge_unavailable" in [w["code"] for w in b["warnings"]]
                 and all("no_knowledge" in x["flags"] and "недоступны" in x["explanation"] for x in b["queue"]),
                 body=r["normal"], server="слой знаний недоступен")
            step("feedback_no_knowledge", "правка при недоступном слое знаний", "действие не записывается молча",
                 "POST", "/feedback", {"http": 503, "error": "knowledge_unavailable"},
                 lambda c, b: c == 503 and b["error"] == "knowledge_unavailable", body=r["correct"],
                 server="слой знаний недоступен")
            step("queue_fallback", "тот же период, sha256 модели неверный", "резерв: правило K3 по реестру",
                 "POST", "/queue", {"http": 200, "status": "fallback", "what": "очередь 2 34 4 без оценок риска"},
                 lambda c, b: c == 200 and b["status"] == "fallback" and q(b) == [2, 34, 4]
                 and all(x["risk"] is None for x in b["queue"])
                 and "model_unavailable" in [w["code"] for w in b["warnings"]],
                 body=r["normal"], server="модель недоступна")
        finally:
            for name, _, _ in extra:
                if name in servers:
                    servers[name].stop()

        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(journal, out_dir / "feedback_journal_demo.jsonl")
        shutil.copyfile(v11, out_dir / "knowledge_v1.1_demo.json")

    module = QueueModule(demo_config())
    env = {"python": platform.python_version(), "система": f"{platform.system()} {platform.release()}",
           "модуль": __version__, "конфигурация": module.cfg["config_version"],
           "модель": module.model_info()["name"], "sha256 модели": module.model["sha256"],
           "слой знаний": module.knowledge_info().get("version"), "sha256 слоя знаний": module.knowledge["sha256"],
           "роли": module.cfg["roles"], "шаблон объяснения": module.cfg["explanation_template"],
           "сторонние библиотеки": "не используются", "время записей журнала в примерах": FIXED_TIME,
           "номер транзакции n": "txId = 9 000 000 000 + n, синтетические транзакции, не Elliptic"}
    write(out_dir / "api_examples.json", {"environment": env, "examples": examples})
    write(out_dir / "cases_results.json", {"environment": env, "passed": sum(x["passed"] for x in results),
                                           "total": len(results), "cases": results})
    write(out_dir / "scenario_state.json", {"environment": env, "states": states})
    lines = ["# Сценарий и сложные случаи: ожидаемое и фактическое поведение", "",
             "Файл собирает `python -m aml_queue run`. Полные запросы и ответы в api_examples.json, состояние очереди "
             "и журнала после каждого запроса очереди в scenario_state.json. Номер транзакции n означает "
             "txId = 9 000 000 000 + n: это синтетические транзакции, не Elliptic.", "",
             "| Шаг | Случай | Что подается | Основание | Ожидается | Фактически | Совпало |",
             "|---|---|---|---|---|---|---|"]
    for i, x in enumerate(results, start=1):
        exp, act = x["expected"], x["actual"]
        e = ", ".join(str(v) for v in (exp.get("http"), exp.get("status") or exp.get("error")) if v is not None)
        if exp.get("what"):
            e += f"; {exp['what']}"
        a = ", ".join(str(v) for v in (act.get("http"), act.get("error") or act.get("status")) if v is not None)
        if act.get("event_id"):
            a += f", {act['event_id']}"
        if act.get("queue") is not None:
            a += "; очередь " + (" ".join(map(str, act["queue"])) or "пустая")
            if act["already_decided"]:
                a += "; решены " + " ".join(map(str, act["already_decided"]))
        if act.get("changes"):
            a += "; " + ", ".join(f"{n}: {b or 'нет'} на {c}" for n, b, c in act["changes"])
        lines.append(f"| {i} | {x['case']} | {x['input']} | {x['basis']} | {e} | {a} | "
                     f"{'да' if x['passed'] else 'нет'} |")
    lines += ["", f"Совпало {sum(x['passed'] for x in results)} из {len(results)}."]
    (out_dir / "cases_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    say(f"Совпало {sum(x['passed'] for x in results)} из {len(results)}")
    return results


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
