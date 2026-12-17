"""Ядро модуля: настройки, модель, проверка ввода, оценка, объяснение, очередь, резервный путь и журнал.

Путь запроса совпадает со схемой ЛР 10 (architecture.md): проверка ввода, обрезка и масштаб признаков параметрами
из файла модели, логистическая регрессия, очередь по убыванию оценки, три главных признака с вкладом в логит,
карточка с соседями и решениями о них из журнала. Если файл модели не загрузился или его sha256 не совпал
с config.json, работает резервный путь: правило ЛР 6 по решениям о соседях (status=fallback).
Только стандартная библиотека Python 3.10+.
"""
import hashlib
import json
import math
import os
import struct
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.json"
CONFIG_KEYS = ("config_version", "model_file", "model_sha256", "journal_file", "k_default", "k_max",
               "max_transactions", "max_body_bytes", "max_period_chars", "max_actor_chars", "max_comment_chars",
               "top_features", "explanation_template", "host", "port")
MODEL_KEYS = ("name", "model_version", "data_version", "features", "feature_types", "clip_lo", "clip_hi", "mean",
              "std", "coef", "intercept", "out_of_range", "quality")
REQUEST_FIELDS = {"period", "transactions", "edges", "k"}
TX_FIELDS = {"txId", "features"}
DECISION_FIELDS = {"period", "txId", "decision", "actor", "comment"}
# поля с меткой или номером шага: их нельзя передавать модели (R3, ЛР 8)
FORBIDDEN_FIELDS = {"class", "label", "labels", "y", "illicit", "is_illicit", "target", "time_step", "timestep",
                    "step", "split"}
DECISIONS = ("подозрительная", "законная", "нужна проверка")
RISK_NOTE = ("risk это оценка модели для порядка очереди, а не вероятность того, что транзакция незаконна, "
             "и не основание для блокировки: решение принимает специалист")


class InputError(Exception):
    """Неверный ввод: модуль ничего не считает и возвращает код ошибки с местом, где она найдена."""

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
    for key in ("k_default", "k_max", "max_transactions", "max_body_bytes", "max_period_chars", "max_actor_chars",
                "max_comment_chars", "top_features", "port"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f"config.json: {key} должно быть целым числом не меньше 1")
    if cfg["k_default"] > cfg["k_max"]:
        raise ValueError("config.json: k_default больше k_max")
    cfg = dict(cfg)
    base = path.parent
    for key in ("model_file", "journal_file"):
        cfg[key] = str((base / cfg[key]).resolve())
    cfg["_path"] = str(path)
    return cfg


def load_model(path, expected_sha):
    """Файл модели с проверкой sha256. Возвращает (модель, None) или (None, причина отказа)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None, "файл модели не найден или не читается"
    sha = sha256_text(text)
    if sha != expected_sha:
        return None, "sha256 файла модели не совпал с config.json"
    try:
        model = json.loads(text)
    except ValueError:
        return None, "файл модели не является JSON"
    if not isinstance(model, dict) or any(k not in model for k in MODEL_KEYS):
        return None, "в файле модели нет нужных полей"
    n = len(model["features"])
    if any(len(model[k]) != n for k in ("feature_types", "clip_lo", "clip_hi", "mean", "std", "coef")):
        return None, "длины массивов в файле модели не совпадают"
    model["sha256"] = sha
    return model, None


# ---------------------------------------------------------------- журнал решений

def now_utc():
    """Время записи в журнал. AML_QUEUE_FIXED_TIME фиксирует его для воспроизводимых примеров и тестов."""
    fixed = os.environ.get("AML_QUEUE_FIXED_TIME")
    return fixed or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_journal(path):
    """Последнее решение по каждой транзакции и число испорченных строк. Нет файла: журнал пуст."""
    decisions, bad, records = {}, 0, 0
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    tx, dec = rec["txId"], rec["decision"]
                    if not is_int(tx) or dec not in DECISIONS:
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    bad += 1
                    continue
                decisions[tx] = dec
                records += 1
    except FileNotFoundError:
        pass
    return decisions, {"records": records, "bad_lines": bad}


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
            raise InputError("forbidden_field", f"поле {key} содержит метку или номер шага: модели их передавать "
                                                "нельзя (R3)", {**(where or {}), "field": key})
        if key not in allowed:
            raise InputError("unknown_field", f"неизвестное поле {key}", {**(where or {}), "field": key})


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
            raise InputError("edge_outside_period", "связь ведет к транзакции не из этого периода", {"edge": e})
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


def validate_decision(rec, cfg):
    if not isinstance(rec, dict):
        raise InputError("object_required", "запись решения должна быть JSON-объектом")
    check_fields(rec, DECISION_FIELDS)
    for key in ("period", "txId", "decision", "actor"):
        if key not in rec:
            raise InputError(f"{key.lower()}_required", f"нет поля {key}")
    period = check_text(rec["period"], "period", cfg["max_period_chars"])
    if not is_int(rec["txId"]):
        raise InputError("txid_must_be_integer", "txId должно быть целым числом")
    if rec["decision"] not in DECISIONS:
        raise InputError("decision_invalid", "decision должно быть одним из: " + ", ".join(DECISIONS))
    actor = check_text(rec["actor"], "actor", cfg["max_actor_chars"])
    out = {"period": period, "txId": rec["txId"], "decision": rec["decision"], "actor": actor}
    if "comment" in rec:
        if not isinstance(rec["comment"], str) or len(rec["comment"]) > cfg["max_comment_chars"]:
            raise InputError("comment_invalid", f"comment должно быть строкой не длиннее {cfg['max_comment_chars']}")
        out["comment"] = rec["comment"]
    return out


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


def neighbour_info(tx_id, adj, journal):
    nb = sorted(adj.get(tx_id, []))
    counts = {d: 0 for d in DECISIONS}
    known = []
    for v in nb:
        if v in journal:
            counts[journal[v]] += 1
            known.append({"txId": v, "decision": journal[v]})
    return {"count": len(nb), "decisions": counts, "with_decisions": known[:3]}


def neighbours_text(info):
    if not info["count"]:
        return "Связей с другими транзакциями периода нет."
    parts = [f"«{d}» {n}" for d, n in info["decisions"].items() if n]
    if not parts:
        return f"Соседей в периоде: {info['count']}; решений о них в журнале нет."
    return f"Соседей в периоде: {info['count']}; решения о них в журнале: " + ", ".join(parts) + "."


def explanation_text(card, k_eff, period, template):
    """Текст объяснения собирается по шаблону только из полей карточки: генеративная модель не используется,
    поэтому в тексте не может появиться факт, которого нет в карточке."""
    if template != "1.0":
        raise ValueError(f"неизвестная версия шаблона объяснения: {template}")
    head = f"Место {card['rank']} из {k_eff} в очереди периода «{period}». "
    if card["risk"] is None:
        nd = card["neighbours"]["decisions"]
        return (head + "Оценки модели нет (резервный режим): транзакция в очереди по правилу ЛР 6, "
                f"соседей с решением «подозрительная» {nd['подозрительная']}, «законная» {nd['законная']}. "
                "Решение принимает специалист.")
    feats = "; ".join(f"{f['feature']}, {f['type']}, вклад {dec(f['contribution'], 2, True)}"
                      for f in card["top_features"])
    text = (head + f"Оценка риска {dec(card['risk'])} (порядок очереди, а не вероятность). "
            f"Сильнее всего на оценку повлияли: {feats}. " + neighbours_text(card["neighbours"]))
    if "out_of_range" in card["flags"]:
        text += (f" Признаков вне диапазона обучения: {card['out_of_range_features']} из "
                 f"{card['n_features']}, оценка менее надежна.")
    return text + " Решение принимает специалист."


# ---------------------------------------------------------------- модуль

class QueueModule:
    """Модуль очереди: queue() для периода, decide() для решения специалиста, health() для состояния."""

    def __init__(self, config=None):
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self.model, self.model_problem = load_model(self.cfg["model_file"], self.cfg["model_sha256"])
        self.n_features = len(self.model["features"]) if self.model else 165

    @property
    def mode(self):
        return "ok" if self.model else "fallback"

    def model_info(self):
        if self.model is None:
            return {"name": "резерв: правило ЛР 6 по решениям о соседях из журнала", "model_version": None,
                    "sha256": None, "data_version": None, "reason": self.model_problem}
        m = self.model
        return {"name": m["name"], "model_version": m["model_version"], "sha256": m["sha256"],
                "data_version": m["data_version"], "features": len(m["features"]), "trained_on": m["trained_on"],
                "quality": m["quality"]}

    def health(self):
        _, stats = read_journal(self.cfg["journal_file"])
        return 200, {"status": self.mode, "model": self.model_info(), "config_version": self.cfg["config_version"],
                     "journal": stats, "limits": {k: self.cfg[k] for k in ("k_default", "k_max", "max_transactions",
                                                                            "max_body_bytes", "max_period_chars")}}

    def queue(self, req):
        """Запрос очереди периода. Возвращает (HTTP-код, ответ)."""
        try:
            period, ids, rows, pairs, k, warnings = validate_request(req, self.cfg, self.n_features)
        except InputError as err:
            return err.http, err.body()
        journal, stats = read_journal(self.cfg["journal_file"])
        if stats["bad_lines"]:
            warnings.append({"code": "journal_bad_lines", "message": f"испорченных строк журнала: {stats['bad_lines']}"})
        adj = neighbours_of(pairs)
        k_eff = min(k, len(ids))
        if not ids:
            status, cards = "no_transactions", []
        elif self.model is None:
            status, cards = "fallback", self._fallback(ids, adj, journal, k_eff, period, warnings)
        else:
            status, cards = "ok", self._ranked(ids, rows, adj, journal, k_eff, period)
        if self.model is None:
            warnings.insert(0, {"code": "model_unavailable", "message": "оценки модели нет: " + self.model_problem})
        return 200, {"status": status, "period": period, "model": self.model_info(),
                     "config_version": self.cfg["config_version"],
                     "counts": {"transactions": len(ids), "edges": len(pairs), "k": len(cards), "k_requested": k},
                     "queue": cards, "warnings": warnings, "human_decision_required": True, "risk_note": RISK_NOTE}

    def score_all(self, ids, rows):
        """Оценки всех транзакций без округления: (txId, risk, logit, сколько признаков обрезано)."""
        out = []
        for tx_id, raw in zip(ids, rows):
            z, n_out = transform(self.model, raw)
            logit, risk, _ = score(self.model, z)
            out.append((tx_id, risk, logit, n_out))
        return out

    def _ranked(self, ids, rows, adj, journal, k_eff, period):
        m = self.model
        scored = self.score_all(ids, rows)
        # порядок очереди как в спецификации ЛР 8: по убыванию оценки, при равных по возрастанию txId
        scored.sort(key=lambda t: (-t[1], t[0]))
        threshold = m["out_of_range"]["threshold_features"]
        raw_of = dict(zip(ids, rows))
        cards = []
        for rank, (tx_id, risk, logit, n_out) in enumerate(scored[:k_eff], start=1):
            z, _ = transform(m, raw_of[tx_id])          # подробности только для первых k мест
            _, _, contrib = score(m, z)
            top = sorted(range(len(contrib)), key=lambda j: (-abs(contrib[j]), j))[:self.cfg["top_features"]]
            card = {"rank": rank, "txId": tx_id, "risk": r6(risk), "logit": r6(logit),
                    "top_features": [{"feature": m["features"][j], "type": m["feature_types"][j],
                                      "value": raw_of[tx_id][j], "scaled": r6(z[j]), "contribution": r6(contrib[j])}
                                     for j in top],
                    "neighbours": neighbour_info(tx_id, adj, journal),
                    "out_of_range_features": n_out, "n_features": len(z),
                    "flags": ["out_of_range"] if n_out >= threshold else []}
            card["explanation"] = explanation_text(card, k_eff, period, self.cfg["explanation_template"])
            cards.append(card)
        return cards

    def _fallback(self, ids, adj, journal, k_eff, period, warnings):
        """Правило ЛР 6: в очередь идут транзакции, у которых есть сосед с решением «подозрительная» и таких
        соседей не меньше, чем с решением «законная»; выше те, у кого подозрительных соседей больше."""
        rows = []
        for tx_id in ids:
            info = neighbour_info(tx_id, adj, journal)
            s, l_ = info["decisions"]["подозрительная"], info["decisions"]["законная"]
            if s >= 1 and s >= l_:
                rows.append((-s, l_, tx_id, info))
        rows.sort(key=lambda t: t[:3])
        if not rows:
            warnings.append({"code": "no_journal_decisions",
                             "message": "решений о соседях нет: очередь не строится, специалист работает "
                                        "с исходными транзакциями периода"})
        k_rule = min(k_eff, len(rows))
        cards = []
        for rank, (_, _, tx_id, info) in enumerate(rows[:k_rule], start=1):
            card = {"rank": rank, "txId": tx_id, "risk": None, "logit": None, "top_features": [],
                    "neighbours": info, "out_of_range_features": None, "n_features": self.n_features,
                    "flags": ["fallback"]}
            card["explanation"] = explanation_text(card, k_rule, period, self.cfg["explanation_template"])
            cards.append(card)
        return cards

    def decide(self, rec):
        """Записывает решение специалиста в журнал (JSON Lines). Модель от этого не меняется."""
        try:
            out = validate_decision(rec, self.cfg)
        except InputError as err:
            return err.http, err.body()
        out.update({"time": now_utc(), "model_sha256": self.model["sha256"] if self.model else None,
                    "mode": self.mode})
        path = Path(self.cfg["journal_file"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
        return 200, {"status": "recorded", "record": out}
