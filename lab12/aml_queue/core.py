"""Ядро модуля 1.1: модель, слой знаний, очередь, обратная связь специалиста и проверка экспертом.

Путь запроса тот же, что в ЛР 11 (проверка ввода, обрезка и масштаб, логистическая регрессия ЛР 7, очередь,
объяснение), плюс слой знаний из ЛР 12: реестр проверенных статусов с версией и источником каждой записи и правила
K1-K7 (knowledge/knowledge_v1.0.json). Слой знаний не меняет оценку модели и порядок очереди. Он решает, какие
транзакции уже проверены (допуск K4), показывает в карточке проверенное окружение по правилу инструкции 1.1 (K3)
и помечает карточки, где оценке модели нельзя доверять (K5, K6).

Обратная связь: специалист подтверждает, отклоняет, предлагает правку записи реестра или передает карточку эксперту
(POST /feedback); эксперт принимает или отклоняет событие с причиной (POST /review). Принятые события попадают
в реестр только при сборке новой версии (build_knowledge), а в модель не попадают никогда.
Только стандартная библиотека Python 3.10+.
"""
import copy
import hashlib
import json
import math
import os
import re
import struct
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.json"
CONFIG_KEYS = ("config_version", "model_file", "model_sha256", "knowledge_file", "knowledge_sha256", "feedback_file",
               "roles", "k_default", "k_max", "max_transactions", "max_body_bytes", "max_period_chars",
               "max_comment_chars", "top_features", "explanation_template", "host", "port")
MODEL_KEYS = ("name", "model_version", "data_version", "features", "feature_types", "clip_lo", "clip_hi", "mean",
              "std", "coef", "intercept", "out_of_range", "quality")
KNOWLEDGE_KEYS = ("name", "version", "rules", "reasons", "usefulness_scale", "verified")
REQUEST_FIELDS = {"period", "transactions", "edges", "k"}
TX_FIELDS = {"txId", "features"}
FEEDBACK_FIELDS = {"period", "txId", "action", "actor", "reason_code", "proposed_status", "explanation_usefulness",
                   "comment"}
REVIEW_FIELDS = {"event_id", "verdict", "actor", "reason", "status"}
# поля с меткой или номером шага: их нельзя передавать модели (R3, ЛР 8)
FORBIDDEN_FIELDS = {"class", "label", "labels", "y", "illicit", "is_illicit", "target", "time_step", "timestep",
                    "step", "split"}
STATUSES = ("незаконная", "законная")
ACTIONS = ("confirm", "reject", "correct", "escalate")
ACTION_STATUS = {"confirm": "recorded", "reject": "recorded", "correct": "pending_review", "escalate": "pending_review"}
IMPLIED_STATUS = {"confirm": "незаконная", "reject": "законная"}
EVENT_STATUSES = ("recorded", "pending_review", "accepted", "rejected")
RULE_YES, RULE_NO = "1, передать на проверку", "0, оснований нет"
RISK_NOTE = ("risk это оценка модели для порядка очереди, то есть предположение по признакам транзакции, а не "
             "вероятность того, что транзакция незаконна, и не основание для блокировки: решение принимает специалист")
CODE_RE = re.compile(r"^[A-Za-z0-9_]{2,32}$")
EVENT_RE = re.compile(r"^ev-(\d{6})$")
# грубая проверка комментариев: почта, телефон с кодом страны, номер карты группами по 4 цифры, 11 и больше цифр
# подряд (телефон, карта, счет). txId Elliptic короче 11 цифр, поэтому номера транзакций в комментарии допустимы
PERSONAL_RE = re.compile(r"[\w.+-]+@[\w-]+\.\w+"
                         r"|\+\d{1,3}[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}"
                         r"|(?<!\d)\d{4}(?:[\s-]\d{4}){3}(?!\d)"
                         r"|(?<!\d)\d{11,}(?!\d)")


class InputError(Exception):
    """Неверный запрос: модуль ничего не меняет и возвращает код ошибки, место и понятное сообщение."""

    def __init__(self, code, message, where=None, http=400):
        super().__init__(message)
        self.code, self.message, self.where, self.http = code, message, where, http

    def body(self):
        out = {"status": "error", "error": self.code, "message": self.message}
        if self.where is not None:
            out["where"] = self.where
        return out


# ---------------------------------------------------------------- файлы

def sha256_text(text):
    """sha256 текста с переводами строк LF: хеш не зависит от того, как git сохранил файл на Windows."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def load_config(path=None):
    path = Path(path or os.environ.get("AML_QUEUE_CONFIG") or DEFAULT_CONFIG).resolve()
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing:
        raise ValueError("в config.json нет полей: " + ", ".join(missing))
    for key in ("k_default", "k_max", "max_transactions", "max_body_bytes", "max_period_chars", "max_comment_chars",
                "top_features", "port"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f"config.json: {key} должно быть целым числом не меньше 1")
    if cfg["k_default"] > cfg["k_max"]:
        raise ValueError("config.json: k_default больше k_max")
    roles = cfg["roles"]
    if not (isinstance(roles, dict) and set(roles) == {"specialist", "expert"}
            and all(isinstance(v, list) and all(isinstance(c, str) and CODE_RE.match(c) for c in v)
                    for v in roles.values())
            and not set(roles["specialist"]) & set(roles["expert"])):
        raise ValueError("config.json: roles должно содержать непересекающиеся списки кодов specialist и expert")
    cfg = dict(cfg)
    base = path.parent
    for key in ("model_file", "knowledge_file", "feedback_file"):
        cfg[key] = str((base / cfg[key]).resolve())
    cfg["_path"] = str(path)
    return cfg


def read_checked(path, expected_sha):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None, None, "файл не найден или не читается"
    sha = sha256_text(text)
    if sha != expected_sha:
        return None, sha, "sha256 файла не совпал с config.json"
    try:
        return json.loads(text), sha, None
    except ValueError:
        return None, sha, "файл не является JSON"


def load_model(path, expected_sha):
    """Файл модели с проверкой sha256. Возвращает (модель, None) или (None, причина отказа)."""
    model, sha, problem = read_checked(path, expected_sha)
    if problem:
        return None, "модель: " + problem
    if not isinstance(model, dict) or any(k not in model for k in MODEL_KEYS):
        return None, "в файле модели нет нужных полей"
    n = len(model["features"])
    if any(len(model[k]) != n for k in ("feature_types", "clip_lo", "clip_hi", "mean", "std", "coef")):
        return None, "длины массивов в файле модели не совпадают"
    model["sha256"] = sha
    return model, None


def load_knowledge(path, expected_sha):
    """Слой знаний с проверкой sha256 и состава. Возвращает (знания, None) или (None, причина отказа)."""
    kn, sha, problem = read_checked(path, expected_sha)
    if problem:
        return None, "слой знаний: " + problem
    if not isinstance(kn, dict) or any(k not in kn for k in KNOWLEDGE_KEYS):
        return None, "в файле знаний нет нужных полей"
    if set(kn["reasons"]) != set(ACTIONS):
        return None, "справочник причин должен быть задан для всех действий"
    registry = {}
    for rec in kn["verified"]:
        if not (isinstance(rec, dict) and is_int(rec.get("txId")) and rec.get("status") in STATUSES
                and isinstance(rec.get("source"), str) and rec["source"]):
            return None, "запись реестра без txId, статуса или источника"
        if rec["txId"] in registry:
            return None, f"txId {rec['txId']} дважды в реестре"
        registry[rec["txId"]] = rec
    kn["sha256"], kn["registry"] = sha, registry
    return kn, None


# ---------------------------------------------------------------- журнал обратной связи

def now_utc():
    """Время записи. AML_QUEUE_FIXED_TIME фиксирует его для воспроизводимых примеров и тестов."""
    fixed = os.environ.get("AML_QUEUE_FIXED_TIME")
    return fixed or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_feedback(path):
    """События обратной связи по порядку записи и проверки эксперта к ним. Журнал только дописывается:
    проверка это отдельная запись со ссылкой на event_id. Нет файла: журнал пуст."""
    events, stats = {}, {"events": 0, "reviews": 0, "bad_lines": 0, "last_seq": 0}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    seq = EVENT_RE.match(rec.get("event_id") or "") if isinstance(rec, dict) else None
                    if seq and rec.get("type") == "feedback":
                        # номер берется и из испорченных строк, чтобы новый event_id не повторил старый
                        stats["last_seq"] = max(stats["last_seq"], int(seq.group(1)))
                    if rec["type"] == "feedback":
                        if not (is_int(rec["txId"]) and rec["action"] in ACTIONS and rec["event_id"] not in events):
                            raise ValueError
                        events[rec["event_id"]] = dict(rec, review=None)
                        stats["events"] += 1
                    elif rec["type"] == "review":
                        ev = events[rec["event_id"]]
                        if ev["review"] is not None or rec["verdict"] not in ("accept", "reject"):
                            raise ValueError
                        ev["review"] = rec
                        stats["reviews"] += 1
                    else:
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    stats["bad_lines"] += 1
    except FileNotFoundError:
        pass
    return events, stats


def event_status(ev):
    if ev["review"] is not None:
        return "accepted" if ev["review"]["verdict"] == "accept" else "rejected"
    return ev["status"]


def append_record(path, rec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- проверка ввода

def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_text(value, field, limit, where=None):
    if not isinstance(value, str):
        raise InputError(f"{field}_must_be_string", f"поле {field} должно быть строкой", where)
    value = value.strip()
    if not value:
        raise InputError(f"empty_{field}", f"поле {field} пустое", where)
    if len(value) > limit:
        raise InputError(f"{field}_too_long", f"поле {field} длиннее {limit} символов", where)
    if any(ch in value for ch in "\r\n\t"):
        raise InputError(f"{field}_bad_chars", f"в поле {field} есть переводы строк или табуляция", where)
    return value


def check_fields(obj, allowed, where=None):
    """Лишние поля запрещены: метки и номер шага отдельно (R3), остальное как неизвестное поле."""
    for key in obj:
        if str(key).lower() in FORBIDDEN_FIELDS:
            raise InputError("forbidden_field", f"поле {key} содержит метку или номер шага: модели и журналу их "
                                                "передавать нельзя (R3)", {**(where or {}), "field": key})
        if key not in allowed:
            raise InputError("unknown_field", f"неизвестное поле {key}", {**(where or {}), "field": key})


def check_personal(text, field):
    if PERSONAL_RE.search(text):
        raise InputError("personal_data_in_comment", f"в поле {field} похоже на почту, телефон или номер счета: "
                                                     "в журнал такие данные не пишутся (ЛР 2, ЛР 12)")


def validate_request(req, cfg, n_features):
    """Проверяет запрос очереди целиком и возвращает (период, транзакции, связи, k, предупреждения).
    Первая найденная ошибка останавливает проверку: частичная очередь не строится."""
    if not isinstance(req, dict):
        raise InputError("object_required", "запрос должен быть JSON-объектом")
    check_fields(req, REQUEST_FIELDS)
    if "period" not in req:
        raise InputError("period_required", "нет поля period")
    period = check_text(req["period"], "period", cfg["max_period_chars"])
    if "transactions" not in req:
        raise InputError("transactions_required", "нет поля transactions")
    txs = req["transactions"]
    if not isinstance(txs, list):
        raise InputError("transactions_must_be_list", "transactions должно быть списком")
    if len(txs) > cfg["max_transactions"]:
        raise InputError("too_many_transactions", f"в периоде больше {cfg['max_transactions']} транзакций",
                         {"transactions": len(txs)})
    k = req.get("k", cfg["k_default"])
    if not is_int(k):
        raise InputError("k_must_be_integer", "k должно быть целым числом")
    if not 1 <= k <= cfg["k_max"]:
        raise InputError("k_out_of_range", f"k должно быть от 1 до {cfg['k_max']}", {"k": k})

    ids, rows, seen = [], [], set()
    for i, tx in enumerate(txs):
        where = {"transaction": i}
        if not isinstance(tx, dict):
            raise InputError("transaction_must_be_object", "транзакция должна быть JSON-объектом", where)
        check_fields(tx, TX_FIELDS, where)
        if "txId" not in tx:
            raise InputError("txid_required", "у транзакции нет txId", where)
        tx_id = tx["txId"]
        if not is_int(tx_id):
            raise InputError("txid_must_be_integer", "txId должно быть целым числом", where)
        if tx_id in seen:
            raise InputError("duplicate_txid", "txId повторяется в периоде", {**where, "txId": tx_id})
        seen.add(tx_id)
        feats = tx.get("features")
        if not isinstance(feats, list):
            raise InputError("features_must_be_list", "features должно быть списком чисел", where)
        if len(feats) != n_features:
            hint = (": похоже, передан номер шага, а его во входах модели быть не должно (R3)"
                    if len(feats) == n_features + 1 else
                    f": модуль принимает только {n_features} признаков транзакции Elliptic")
            raise InputError("wrong_feature_count", f"признаков {len(feats)}, нужно {n_features}" + hint,
                             {**where, "features": len(feats)})
        for j, v in enumerate(feats):
            if not is_number(v):
                raise InputError("feature_must_be_number", "признак должен быть числом", {**where, "feature": j + 1})
            if not math.isfinite(v):
                raise InputError("feature_not_finite", "признак NaN или бесконечность", {**where, "feature": j + 1})
        ids.append(tx_id)
        rows.append([float(v) for v in feats])

    edges, warnings = req.get("edges", []), []
    if not isinstance(edges, list):
        raise InputError("edges_must_be_list", "edges должно быть списком пар txId")
    pairs, loops, repeats = set(), 0, 0
    for e, pair in enumerate(edges):
        if not (isinstance(pair, list) and len(pair) == 2 and all(is_int(v) for v in pair)):
            raise InputError("edge_must_be_pair", "связь должна быть парой целых txId", {"edge": e})
        a, c = pair
        if a not in seen or c not in seen:
            raise InputError("edge_outside_period", "связь ведет к транзакции не из этого периода (K2)", {"edge": e})
        if a == c:
            loops += 1
            continue
        key = (a, c) if a < c else (c, a)
        if key in pairs:
            repeats += 1
        pairs.add(key)
    if loops:
        warnings.append({"code": "edge_self_loops_ignored", "message": f"петель пропущено: {loops}"})
    if repeats:
        warnings.append({"code": "edge_repeats_ignored", "message": f"повторных или встречных связей: {repeats}"})
    return period, ids, rows, sorted(pairs), k, warnings


# ---------------------------------------------------------------- модель

def sigmoid(t):
    if t >= 0:
        return 1.0 / (1.0 + math.exp(-t))
    e = math.exp(t)
    return e / (1.0 + e)


def transform(model, raw):
    """Обрезка по границам обучения и масштаб, как в версии данных v2: результат округляется до float32,
    потому что модель ЛР 7 училась на признаках X_nn в float32. Возвращает признаки и число обрезанных."""
    lo, hi, mean, std = model["clip_lo"], model["clip_hi"], model["mean"], model["std"]
    out, z = 0, []
    for j, x in enumerate(raw):
        if x < lo[j]:
            x, out = lo[j], out + 1
        elif x > hi[j]:
            x, out = hi[j], out + 1
        z.append(min(max((x - mean[j]) / std[j], -3.4e38), 3.4e38))   # предел float32
    n = len(z)
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}f", *z))), out


def score(model, z):
    """Логит и оценка риска логистической регрессии; сумма вкладов считается math.fsum без потери точности."""
    contrib = [c * v for c, v in zip(model["coef"], z)]
    logit = math.fsum(contrib) + model["intercept"]
    return logit, sigmoid(logit), contrib


def r6(x):
    return None if x is None else round(float(x), 6)


def dec(x, digits=3, sign=False):
    return (f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}").replace(".", ",")


def neighbours_of(pairs):
    adj = {}
    for a, c in pairs:
        adj.setdefault(a, []).append(c)
        adj.setdefault(c, []).append(a)
    return adj


# ---------------------------------------------------------------- знания

def guideline_rule(ill, lic):
    """K3: решение и уверенность по таблице 1 инструкции разметчика 1.1 (ЛР 6) по проверенным соседям."""
    if ill >= 2 and lic == 0:
        return RULE_YES, "высокая"
    if ill >= 1 and ill >= lic:
        return RULE_YES, "низкая"
    if ill >= 1 or lic >= 1:
        return RULE_NO, "высокая"
    return RULE_NO, "низкая"


def knowledge_block(tx_id, adj, kn, pending, risk):
    """Проверенное окружение транзакции, правило K3, расхождение с моделью K6 и источники. Только реестр:
    решения из журнала, которые эксперт еще не принял в новую версию реестра, сюда не попадают."""
    nb = sorted(adj.get(tx_id, []))
    review = [{"event_id": e["event_id"], "action": e["action"]} for e in pending.get(tx_id, [])]
    if kn is None:
        return {"status": "unavailable", "neighbours": len(nb), "review": review}
    registry = kn["registry"]
    known = [{"txId": v, "status": registry[v]["status"], "source": registry[v]["source"]} for v in nb if v in registry]
    ill = sum(1 for x in known if x["status"] == "незаконная")
    lic = len(known) - ill
    decision, confidence = guideline_rule(ill, lic)
    # K6: карточка в очереди по оценке модели, а законных проверенных соседей больше, чем незаконных
    conflict = risk is not None and decision == RULE_NO and confidence == "высокая"
    return {"status": "ok", "version": kn["version"], "neighbours": len(nb), "verified_illicit": ill,
            "verified_licit": lic, "unverified": len(nb) - len(known), "verified_examples": known[:3],
            "rule_K3": {"decision": decision, "confidence": confidence},
            "model_rule_conflict": conflict, "review": review}


def sources_list(card, kn, model):
    """Откуда каждое утверждение карточки: модель (предположение), реестр (проверенное знание), правило, статус."""
    out = []
    if card["risk"] is not None:
        out.append({"statement": f"оценка риска {dec(card['risk'])}", "kind": "предположение модели",
                    "source": f"модель {model['model_version']}, sha256 {model['sha256'][:12]}, признаки самой транзакции"})
    k = card["knowledge"]
    if k["status"] != "ok":
        out.append({"statement": "проверенные сведения о соседях недоступны", "kind": "нет знания",
                    "source": "слой знаний не загружен, причина в warnings"})
        return out
    for x in k["verified_examples"]:
        out.append({"statement": f"сосед {x['txId']}: {x['status']}", "kind": "проверенное знание",
                    "source": f"реестр {k['version']}: {x['source']}"})
    if k["unverified"]:
        out.append({"statement": f"соседей без проверенного статуса: {k['unverified']}", "kind": "нет знания",
                    "source": "K1: неизвестная метка не значит законная (ЛР 2)"})
    rule = k["rule_K3"]
    limits = next((r.get("limits") for r in kn["rules"] if r["id"] == "K3"), None)
    out.append({"statement": f"правило: {rule['decision']}, уверенность {rule['confidence']}", "kind": "правило",
                "source": "K3: инструкция разметчика 1.1, раздел 3 (ЛР 6)", **({"limits": limits} if limits else {})})
    if "out_of_range" in card["flags"]:
        out.append({"statement": f"признаков вне диапазона обучения: {card['out_of_range_features']}",
                    "kind": "граница доверия", "source": "K5: правило out_of_range файла модели (ЛР 11)"})
    if k["model_rule_conflict"]:
        out.append({"statement": "оценка модели и проверенное окружение расходятся", "kind": "граница доверия",
                    "source": "K6: таксономия ошибок ЛР 8"})
    for r in k["review"]:
        out.append({"statement": "на проверке у эксперта", "kind": "статус", "source": f"журнал, событие {r['event_id']}"})
    return out


def explanation_text(card, k_eff, period, template):
    """Текст по шаблону 1.1 только из полей карточки: предположение модели отдельно от проверенных сведений."""
    if template != "1.1":
        raise ValueError(f"неизвестная версия шаблона объяснения: {template}")
    k = card["knowledge"]
    text = f"Место {card['rank']} из {k_eff} в очереди периода «{period}». "
    if card["risk"] is None:
        text += "Оценки модели нет (резервный режим), транзакция в очереди по правилу K3. "
    else:
        feats = "; ".join(f"{f['feature']}, {f['type']}, вклад {dec(f['contribution'], 2, True)}"
                          for f in card["top_features"])
        text += (f"Предположение модели: оценка риска {dec(card['risk'])} по признакам самой транзакции, сильнее всего "
                 f"повлияли {feats}. ")
    if k["status"] != "ok":
        text += "Проверенные сведения о соседях недоступны: слой знаний не загружен. "
    else:
        rule = k["rule_K3"]
        text += (f"Проверенные сведения (реестр {k['version']}): соседей {k['neighbours']}, из них незаконных "
                 f"{k['verified_illicit']}, законных {k['verified_licit']}, без проверенного статуса {k['unverified']}. "
                 f"Правило инструкции 1.1: {rule['decision']}, уверенность {rule['confidence']}. ")
        if k["model_rule_conflict"]:
            text += "Оценка модели и проверенное окружение расходятся. "
    if "out_of_range" in card["flags"]:
        text += f"Признаков вне диапазона обучения {card['out_of_range_features']}, оценка ненадежна. "
    if k["review"]:
        text += "Карточка на проверке у эксперта. "
    return text + f"Рекомендация: {card['recommended_action']}. Решение принимает специалист."


# ---------------------------------------------------------------- модуль

class QueueModule:
    """Модуль очереди 1.1: queue(), feedback(), review(), feedback_list(), health()."""

    def __init__(self, config=None):
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self.model, self.model_problem = load_model(self.cfg["model_file"], self.cfg["model_sha256"])
        self.knowledge, self.knowledge_problem = load_knowledge(self.cfg["knowledge_file"], self.cfg["knowledge_sha256"])
        self.n_features = len(self.model["features"]) if self.model else 165

    @property
    def mode(self):
        return "ok" if self.model else "fallback"

    def model_info(self):
        if self.model is None:
            return {"name": "резерв: правило K3 по реестру проверенных статусов", "model_version": None,
                    "sha256": None, "data_version": None, "reason": self.model_problem}
        m = self.model
        return {"name": m["name"], "model_version": m["model_version"], "sha256": m["sha256"],
                "data_version": m["data_version"], "features": len(m["features"]), "trained_on": m["trained_on"],
                "quality": m["quality"]}

    def knowledge_info(self):
        if self.knowledge is None:
            return {"status": "unavailable", "reason": self.knowledge_problem}
        kn = self.knowledge
        return {"status": "ok", "name": kn["name"], "version": kn["version"], "sha256": kn["sha256"],
                "verified_records": len(kn["registry"]), "rules": [r["id"] for r in kn["rules"]],
                "applies_to": kn.get("applies_to")}

    def health(self):
        events, stats = read_feedback(self.cfg["feedback_file"])
        by_status = {s: sum(1 for e in events.values() if event_status(e) == s) for s in EVENT_STATUSES}
        return 200, {"status": self.mode, "model": self.model_info(), "knowledge": self.knowledge_info(),
                     "config_version": self.cfg["config_version"], "feedback": {**stats, "by_status": by_status},
                     "limits": {k: self.cfg[k] for k in ("k_default", "k_max", "max_transactions", "max_body_bytes",
                                                          "max_period_chars", "max_comment_chars")}}

    def knowledge_view(self):
        """Правила с источниками, справочник причин, шкала и записи реестра: откуда берется каждое знание."""
        if self.knowledge is None:
            return 200, {"status": "unavailable", "reason": self.knowledge_problem,
                         "message": "слой знаний не загружен: карточки строятся без проверенных сведений"}
        kn = self.knowledge
        return 200, {"status": "ok", **self.knowledge_info(), "rules": kn["rules"], "reasons": kn["reasons"],
                     "usefulness_scale": kn["usefulness_scale"], "verified": kn["verified"],
                     "included_events": kn.get("included_events", []), "previous": kn.get("previous")}

    # -------- допуск и состояние карточек

    def decided_map(self, events):
        """K4: транзакции, которые уже не ставятся в рабочую очередь, и откуда это известно."""
        out, kn = {}, self.knowledge
        if kn is not None:
            for tx, rec in kn["registry"].items():
                out[tx] = {"txId": tx, "status": rec["status"], "source": f"реестр {kn['version']}: {rec['source']}",
                           "event_id": rec.get("event_id")}
        for ev in events.values():
            st, tx = event_status(ev), ev["txId"]
            if tx in out and out[tx]["source"].startswith("реестр"):
                continue                                   # проверенный статус реестра главнее журнала
            if ev["action"] in IMPLIED_STATUS and st in ("recorded", "accepted"):
                note = ("принято экспертом, войдет в следующую версию реестра" if st == "accepted"
                        else "ждет проверки эксперта")
                out[tx] = {"txId": tx, "status": IMPLIED_STATUS[ev["action"]],
                           "source": f"решение специалиста ({note})", "event_id": ev["event_id"]}
            elif ev["action"] == "escalate" and st == "accepted":
                out[tx] = {"txId": tx, "status": ev["review"]["status"],
                           "source": "решение эксперта по эскалации, войдет в следующую версию реестра",
                           "event_id": ev["event_id"]}
        return out

    @staticmethod
    def pending_map(events):
        out = {}
        for ev in events.values():
            if event_status(ev) == "pending_review":
                out.setdefault(ev["txId"], []).append(ev)
        return out

    # -------- очередь

    def queue(self, req):
        """Запрос очереди периода. Возвращает (HTTP-код, ответ)."""
        try:
            period, ids, rows, pairs, k, warnings = validate_request(req, self.cfg, self.n_features)
        except InputError as err:
            return err.http, err.body()
        events, stats = read_feedback(self.cfg["feedback_file"])
        if stats["bad_lines"]:
            warnings.append({"code": "feedback_bad_lines", "message": f"испорченных строк журнала: {stats['bad_lines']}"})
        decided, pending = self.decided_map(events), self.pending_map(events)
        in_period = set(ids)
        already = [dict(decided[t], review=[{"event_id": e["event_id"], "action": e["action"]}
                                            for e in pending.get(t, [])])
                   for t in sorted(in_period & set(decided))]
        work = [(t, r) for t, r in zip(ids, rows) if t not in decided]
        adj = neighbours_of(pairs)
        k_eff = min(k, len(work))
        if self.knowledge is None:
            warnings.append({"code": "knowledge_unavailable",
                             "message": "проверенные сведения недоступны (" + self.knowledge_problem + "): карточки "
                                        "без правила K3, уже проверенные по реестру транзакции могут вернуться в очередь"})
        if not ids:
            status, cards = "no_transactions", []
        elif self.model is None:
            status, cards = "fallback", self._fallback(work, adj, pending, k_eff, period, warnings)
        else:
            status, cards = "ok", self._ranked(work, adj, pending, k_eff, period)
        if self.model is None:
            warnings.insert(0, {"code": "model_unavailable", "message": "оценки модели нет: " + self.model_problem})
        if ids and not work:
            warnings.append({"code": "all_decided", "message": "все транзакции периода уже проверены (K4)"})
        return 200, {"status": status, "period": period, "model": self.model_info(), "knowledge": self.knowledge_info(),
                     "config_version": self.cfg["config_version"],
                     "counts": {"transactions": len(ids), "edges": len(pairs), "already_decided": len(already),
                                "k": len(cards), "k_requested": k},
                     "queue": cards, "already_decided": already, "warnings": warnings,
                     "human_decision_required": True, "risk_note": RISK_NOTE}

    def score_all(self, ids, rows):
        """Оценки всех транзакций без округления: (txId, risk, logit, сколько признаков обрезано)."""
        out = []
        for tx_id, raw in zip(ids, rows):
            z, n_out = transform(self.model, raw)
            logit, risk, _ = score(self.model, z)
            out.append((tx_id, risk, logit, n_out))
        return out

    def _finish(self, card, k_eff, period):
        k = card["knowledge"]
        if k["status"] != "ok":
            card["flags"].append("no_knowledge")
        elif k["model_rule_conflict"]:
            card["flags"].append("model_rule_conflict")
        if k["review"]:
            card["flags"].append("on_review")
        if k["review"]:
            card["recommended_action"] = "дождаться решения эксперта"
        elif k["status"] != "ok":
            card["recommended_action"] = ("проверить по исходным данным; записать действие можно после "
                                          "восстановления слоя знаний")
        elif {"out_of_range", "model_rule_conflict"} & set(card["flags"]):
            card["recommended_action"] = "передать эксперту (escalate)"
        else:
            card["recommended_action"] = "проверить и решить: confirm или reject"
        card["sources"] = sources_list(card, self.knowledge, self.model)
        card["explanation"] = explanation_text(card, k_eff, period, self.cfg["explanation_template"])
        return card

    def _ranked(self, work, adj, pending, k_eff, period):
        m = self.model
        ids, rows = [t for t, _ in work], [r for _, r in work]
        scored = self.score_all(ids, rows)
        # порядок очереди как в спецификации ЛР 8: по убыванию оценки, при равных по возрастанию txId
        scored.sort(key=lambda t: (-t[1], t[0]))
        threshold = m["out_of_range"]["threshold_features"]
        raw_of = dict(work)
        cards = []
        for rank, (tx_id, risk, logit, n_out) in enumerate(scored[:k_eff], start=1):
            z, _ = transform(m, raw_of[tx_id])          # подробности только для первых k мест
            _, _, contrib = score(m, z)
            top = sorted(range(len(contrib)), key=lambda j: (-abs(contrib[j]), j))[:self.cfg["top_features"]]
            card = {"rank": rank, "txId": tx_id, "risk": r6(risk), "logit": r6(logit),
                    "top_features": [{"feature": m["features"][j], "type": m["feature_types"][j],
                                      "value": raw_of[tx_id][j], "scaled": r6(z[j]), "contribution": r6(contrib[j])}
                                     for j in top],
                    "knowledge": knowledge_block(tx_id, adj, self.knowledge, pending, risk),
                    "out_of_range_features": n_out, "n_features": len(z),
                    "flags": ["out_of_range"] if n_out >= threshold else []}
            cards.append(self._finish(card, k_eff, period))
        return cards

    def _fallback(self, work, adj, pending, k_eff, period, warnings):
        """Резерв без модели: правило K3 по реестру. В очередь идут транзакции с решением «1»: выше те,
        у кого больше проверенных незаконных соседей."""
        if self.knowledge is None:
            warnings.append({"code": "no_knowledge_for_fallback",
                             "message": "нет ни модели, ни реестра: очередь не строится, специалист работает "
                                        "с исходными транзакциями периода"})
            return []
        rows = []
        for tx_id, _ in work:
            kb = knowledge_block(tx_id, adj, self.knowledge, pending, None)
            if kb["rule_K3"]["decision"] == RULE_YES:
                rows.append((-kb["verified_illicit"], kb["verified_licit"], tx_id, kb))
        rows.sort(key=lambda t: t[:3])
        if not rows:
            warnings.append({"code": "no_verified_neighbours",
                             "message": "проверенных незаконных соседей нет: по правилу K3 очередь пустая, "
                                        "специалист работает с исходными транзакциями периода"})
        k_rule = min(k_eff, len(rows))
        cards = []
        for rank, (_, _, tx_id, kb) in enumerate(rows[:k_rule], start=1):
            card = {"rank": rank, "txId": tx_id, "risk": None, "logit": None, "top_features": [], "knowledge": kb,
                    "out_of_range_features": None, "n_features": self.n_features, "flags": ["fallback"]}
            cards.append(self._finish(card, k_rule, period))
        return cards

    # -------- обратная связь

    def _role(self, actor):
        roles = self.cfg["roles"]
        return "specialist" if actor in roles["specialist"] else "expert" if actor in roles["expert"] else None

    def _actor(self, value):
        if not isinstance(value, str) or not CODE_RE.match(value):
            raise InputError("actor_must_be_code", "actor это код участника из латинских букв, цифр и _ (2-32 "
                                                    "символа), без фамилии (ЛР 2)")
        role = self._role(value)
        if role is None:
            raise InputError("actor_unknown", "такого кода нет среди ролей config.json; это учебная проверка роли, "
                                              "а не вход по учетной записи")
        return role

    def feedback(self, rec):
        """Действие специалиста по карточке. confirm и reject сразу закрывают карточку в рабочей очереди (K4),
        correct и escalate ждут эксперта. Реестр и модель не меняются."""
        try:
            if self.knowledge is None:
                raise InputError("knowledge_unavailable", "справочник причин и реестр не загружены: действие не "
                                                          "записано, сообщите ответственному", http=503)
            if not isinstance(rec, dict):
                raise InputError("object_required", "запрос должен быть JSON-объектом")
            check_fields(rec, FEEDBACK_FIELDS)
            for key in ("period", "txId", "action", "actor", "reason_code"):
                if key not in rec:
                    raise InputError(f"{key.lower()}_required", f"нет поля {key}")
            period = check_text(rec["period"], "period", self.cfg["max_period_chars"])
            if not is_int(rec["txId"]):
                raise InputError("txid_must_be_integer", "txId должно быть целым числом")
            action = rec["action"]
            if action not in ACTIONS:
                raise InputError("action_invalid", "action должно быть одним из: " + ", ".join(ACTIONS))
            role = self._actor(rec["actor"])
            if role != "specialist":
                raise InputError("role_not_allowed", "действия по карточке записывает специалист; эксперт "
                                                     "рассматривает их через /review и свои решения не принимает сам",
                                 http=403)
            reasons = self.knowledge["reasons"][action]
            if rec["reason_code"] not in reasons:
                raise InputError("reason_invalid", f"для {action} код причины из справочника K7: " + ", ".join(reasons))
            registry, current, tx = self.knowledge["registry"], None, rec["txId"]
            if action == "correct":
                if "proposed_status" not in rec:
                    raise InputError("proposed_status_required", "для correct нужно поле proposed_status")
                if rec["proposed_status"] not in STATUSES:
                    raise InputError("proposed_status_invalid", "proposed_status: незаконная или законная")
                if tx not in registry:
                    raise InputError("not_in_registry", "править можно только запись реестра; у этой транзакции "
                                                        "проверенного статуса нет, для нее есть confirm, reject "
                                                        "или escalate")
                current = registry[tx]["status"]
                if rec["proposed_status"] == current:
                    raise InputError("nothing_to_change", f"в реестре {self.knowledge['version']} уже статус "
                                                          f"«{current}»")
            else:
                if "proposed_status" in rec:
                    raise InputError("proposed_status_not_allowed", "proposed_status передается только для correct")
                if tx in registry:
                    raise InputError("already_verified", f"у транзакции уже есть проверенный статус "
                                                         f"«{registry[tx]['status']}» в реестре "
                                                         f"{self.knowledge['version']}; изменить его можно только "
                                                         "правкой correct с проверкой эксперта", http=409)
            usefulness = rec.get("explanation_usefulness")
            if usefulness is not None and (not is_int(usefulness) or not 0 <= usefulness <= 2):
                raise InputError("usefulness_invalid", "explanation_usefulness: 0, 1 или 2 по шкале инструкции 1.1, "
                                                       "раздел 10 (ЛР 6)")
            comment = rec.get("comment")
            if comment is not None:
                if not isinstance(comment, str) or len(comment) > self.cfg["max_comment_chars"]:
                    raise InputError("comment_invalid", f"comment это строка до {self.cfg['max_comment_chars']} символов")
                check_personal(comment, "comment")
            events, stats = read_feedback(self.cfg["feedback_file"])
            open_ev = [e["event_id"] for e in events.values() if e["txId"] == tx and e["review"] is None]
            if open_ev:
                raise InputError("open_event_exists", f"по транзакции уже есть событие {open_ev[-1]}, которое ждет "
                                                      "эксперта; новое действие можно записать после его решения",
                                 {"event_id": open_ev[-1]}, http=409)
            included = set(self.knowledge.get("included_events", []))
            accepted = [e["event_id"] for e in events.values()
                        if e["txId"] == tx and event_status(e) == "accepted" and e["event_id"] not in included]
            if accepted:
                raise InputError("accepted_not_in_registry", f"по транзакции есть событие {accepted[-1]}, принятое "
                                                             "экспертом: оно войдет в следующую версию реестра, до "
                                                             "сборки новое действие не записывается",
                                 {"event_id": accepted[-1]}, http=409)
        except InputError as err:
            return err.http, err.body()
        status = ACTION_STATUS[action]
        event = {"type": "feedback", "event_id": f"ev-{stats['last_seq'] + 1:06d}", "time": now_utc(),
                 "period": period, "txId": tx, "action": action, "actor": rec["actor"], "role": role,
                 "reason_code": rec["reason_code"], "proposed_status": rec.get("proposed_status"),
                 "current_status": current, "explanation_usefulness": usefulness, "comment": comment,
                 "status": status, "model_sha256": self.model["sha256"] if self.model else None,
                 "knowledge_version": self.knowledge["version"]}
        append_record(self.cfg["feedback_file"], event)
        effect = {"confirm": "карточка уходит из рабочей очереди (K4) и видна в already_decided; в реестр решение "
                             "попадет, только если эксперт его примет и будет собрана новая версия реестра",
                  "escalate": "карточка остается в очереди на своем месте с пометкой on_review; реестр не меняется",
                  "correct": "запись реестра не меняется до решения эксперта и сборки новой версии; в already_decided "
                             "у транзакции видна ссылка на событие"}
        effect["reject"] = effect["confirm"]
        return 200, {"status": status, "event": event, "queue_effect": effect[action], "knowledge_updated": False,
                     "model_updated": False}

    def review(self, rec):
        """Решение эксперта по событию: accept или reject с причиной. Реестр меняется только при сборке новой
        версии (build_knowledge), модель не меняется никогда."""
        try:
            if not isinstance(rec, dict):
                raise InputError("object_required", "запрос должен быть JSON-объектом")
            check_fields(rec, REVIEW_FIELDS)
            for key in ("event_id", "verdict", "actor", "reason"):
                if key not in rec:
                    raise InputError(f"{key}_required", f"нет поля {key}")
            role = self._actor(rec["actor"])
            if role != "expert":
                raise InputError("role_not_allowed", "принимать и отклонять события может только эксперт ПОД/ФТ; "
                                                     "роль задается строкой, это демонстрация, а не защита полномочий",
                                 http=403)
            events, _ = read_feedback(self.cfg["feedback_file"])
            ev = events.get(rec["event_id"]) if isinstance(rec["event_id"], str) else None
            if ev is None:
                raise InputError("event_not_found", "события с таким event_id нет в журнале", http=404)
            if ev["review"] is not None:
                raise InputError("already_reviewed", f"событие уже рассмотрено: {event_status(ev)}", http=409)
            if rec["verdict"] not in ("accept", "reject"):
                raise InputError("verdict_invalid", "verdict: accept или reject")
            reason = check_text(rec["reason"], "reason", self.cfg["max_comment_chars"])
            check_personal(reason, "reason")
            need_status = rec["verdict"] == "accept" and ev["action"] == "escalate"
            if need_status and rec.get("status") not in STATUSES:
                raise InputError("status_required", "принимая эскалацию, эксперт указывает status: незаконная или "
                                                    "законная")
            if not need_status and "status" in rec:
                raise InputError("status_not_allowed", "status указывается только при принятии эскалации")
        except InputError as err:
            return err.http, err.body()
        review = {"type": "review", "event_id": ev["event_id"], "time": now_utc(), "verdict": rec["verdict"],
                  "actor": rec["actor"], "role": "expert", "reason": reason, "status": rec.get("status")}
        append_record(self.cfg["feedback_file"], review)
        accepted = rec["verdict"] == "accept"
        nxt = ("войдет в следующую версию реестра при сборке (python -m aml_queue knowledge-build), до этого реестр "
               "прежний" if accepted else
               "событие закрыто без изменений реестра" + ("; карточка вернется в рабочую очередь"
                                                         if ev["action"] in IMPLIED_STATUS else ""))
        return 200, {"status": "accepted" if accepted else "rejected", "review": review,
                     "event": {k: ev[k] for k in ("event_id", "txId", "action", "actor", "reason_code",
                                                  "proposed_status", "current_status")},
                     "next": nxt, "knowledge_updated": False, "model_updated": False}

    def feedback_list(self, status=None):
        if status is not None and status not in EVENT_STATUSES:
            err = InputError("status_filter_invalid", "status: " + ", ".join(EVENT_STATUSES))
            return err.http, err.body()
        events, stats = read_feedback(self.cfg["feedback_file"])
        rows = [dict({k: v for k, v in e.items() if k != "review"}, current=event_status(e), review=e["review"])
                for e in events.values() if status is None or event_status(e) == status]
        return 200, {"status": "ok", "filter": status, "events": rows, "journal": stats}


# ---------------------------------------------------------------- новая версия реестра

def next_version(version):
    major, minor = version.split(".")
    return f"{major}.{int(minor) + 1}"


def build_knowledge(module, out_path, date=None):
    """Новая версия слоя знаний: прежний реестр плюс события, которые эксперт принял и которые еще не вошли
    ни в одну версию (список included_events). Сырые события и отклоненные не попадают. Файл версии не
    перезаписывается, config.json не меняется: переключить версию можно только после проверок (review_policy.md)."""
    kn = module.knowledge
    if kn is None:
        raise RuntimeError("слой знаний не загружен: собирать новую версию не из чего")
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"файл {out_path.name} уже есть: версии слоя знаний не перезаписываются")
    events, _ = read_feedback(module.cfg["feedback_file"])
    new = copy.deepcopy({k: v for k, v in kn.items() if k not in ("sha256", "registry")})
    new["version"] = next_version(kn["version"])
    new["date"] = date or now_utc()[:10]
    new["previous"] = {"version": kn["version"], "sha256": kn["sha256"]}
    included = list(kn.get("included_events", []))
    registry = {r["txId"]: dict(r) for r in new["verified"]}
    changes = []
    for ev in events.values():
        if event_status(ev) != "accepted" or ev["event_id"] in included:
            continue
        action, rv = ev["action"], ev["review"]
        status = IMPLIED_STATUS.get(action) or (ev["proposed_status"] if action == "correct" else rv["status"])
        before = registry.get(ev["txId"], {}).get("status")
        source = {"confirm": "решение специалиста confirm, принято экспертом",
                  "reject": "решение специалиста reject, принято экспертом",
                  "correct": "правка специалиста, принята экспертом",
                  "escalate": "эскалация специалиста, статус задал эксперт"}[action]
        registry[ev["txId"]] = {"txId": ev["txId"], "status": status, "source": source, "event_id": ev["event_id"],
                                "reviewed_by": rv["actor"], "date": rv["time"][:10]}
        changes.append({"txId": ev["txId"], "before": before, "after": status, "event_id": ev["event_id"],
                        "action": action, "review_reason": rv["reason"]})
        included.append(ev["event_id"])
    new["verified"] = sorted(registry.values(), key=lambda r: r["txId"])
    new["included_events"] = included
    new["changes_from_previous"] = changes
    text = json.dumps(new, ensure_ascii=False, indent=1) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return {"version": new["version"], "file": out_path.name, "sha256": sha256_text(text),
            "records": len(new["verified"]), "changes": changes,
            "not_included": {s: sum(1 for e in events.values() if event_status(e) == s)
                             for s in ("recorded", "pending_review", "rejected")},
            "config_switched": False, "model_updated": False}
