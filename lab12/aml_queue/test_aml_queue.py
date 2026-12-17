"""Тесты модуля очереди 1.1 (только стандартная библиотека). Запуск из папки lab12:

    python -m unittest aml_queue.test_aml_queue -v
"""
import json
import math
import re
import socket
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from . import core
from .core import (RULE_NO, RULE_YES, QueueModule, build_knowledge, guideline_rule, load_config, load_knowledge,
                   read_feedback, sha256_text, transform)
from .cases import demo_config
from .server import make_server
from .synth import FIRST_ID, out_of_range_period, synthetic_period


def T(n):
    return FIRST_ID - 1 + n


def module_in(tmp, **changes):
    # тесты идут на учебной версии знаний 1.0 (DEMO_KNOWLEDGE в cases.py), рабочая версия может быть другой
    cfg = dict(demo_config(), feedback_file=str(Path(tmp) / "feedback.jsonl"))
    cfg.update(changes)
    return QueueModule(cfg)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.m = module_in(self.tmp)
        # свои номера транзакций: в реестре 1.0 есть синтетические 3, 8 и 36, а в этом периоде их нет
        self.req = synthetic_period(self.m.model, n=6, n_risky=2, n_edges=6, k=6, seed=3, first_id=FIRST_ID + 500)
        self.demo = synthetic_period(self.m.model)          # период сценария: 40 транзакций, k = 5

    def tearDown(self):
        self._tmp.cleanup()

    def error_of(self, req, module=None):
        code, out = (module or self.m).queue(req)
        self.assertEqual(code, 400, out)
        return out["error"]

    def changed(self, fn):
        req = json.loads(json.dumps(self.req))
        fn(req)
        return req

    def queue(self, module=None):
        code, out = (module or self.m).queue(self.demo)
        self.assertEqual(code, 200, out)
        return out

    @staticmethod
    def order(out):
        return [c["txId"] - FIRST_ID + 1 for c in out["queue"]]

    @staticmethod
    def card(out, n):
        return next(c for c in out["queue"] if c["txId"] == T(n))

    def fb(self, module=None, **kw):
        return (module or self.m).feedback(dict({"period": "demo-1"}, **kw))

    def rv(self, event_id, verdict="accept", actor="EXP01", reason="проверено", **kw):
        return self.m.review(dict({"event_id": event_id, "verdict": verdict, "actor": actor, "reason": reason}, **kw))


class ConfigModelTest(Base):
    def test_config_model_and_knowledge_load(self):
        self.assertEqual(self.m.mode, "ok")
        self.assertEqual(len(self.m.model["features"]), 165)
        self.assertEqual((self.m.knowledge["version"], len(self.m.knowledge["registry"])), ("1.0", 3))
        for key in ("model_file", "knowledge_file", "feedback_file"):
            self.assertTrue(Path(self.m.cfg[key]).is_absolute())
        working = QueueModule(dict(load_config(), feedback_file=str(Path(self.tmp) / "working.jsonl")))
        self.assertEqual(working.mode, "ok")                       # рабочая конфигурация тоже загружается
        self.assertIsNotNone(working.knowledge, working.knowledge_problem)

    def test_config_without_field_or_with_overlapping_roles_is_rejected(self):
        bad = Path(self.tmp) / "config.json"
        bad.write_text(json.dumps({"config_version": "1.1"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(bad)
        base = json.loads(Path(core.DEFAULT_CONFIG).read_text(encoding="utf-8"))
        bad.write_text(json.dumps(dict(base, roles={"specialist": ["U01"], "expert": ["U01"]})), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(bad)

    def test_wrong_sha_or_missing_file(self):
        self.assertEqual(module_in(self.tmp, model_sha256="0" * 64).mode, "fallback")
        self.assertEqual(module_in(self.tmp, model_file=str(Path(self.tmp) / "none.json")).mode, "fallback")
        broken = module_in(self.tmp, knowledge_sha256="0" * 64)
        self.assertIsNone(broken.knowledge)
        self.assertIn("sha256", broken.knowledge_problem)
        self.assertEqual(broken.mode, "ok")                    # модель работает и без слоя знаний

    def test_knowledge_file_problems(self):
        good = json.loads(Path(self.m.cfg["knowledge_file"]).read_text(encoding="utf-8"))
        path = Path(self.tmp) / "kn.json"
        for change in (lambda k: k["verified"].append(dict(k["verified"][0])),          # txId дважды
                       lambda k: k["verified"][0].pop("source"),                        # запись без источника
                       lambda k: k["verified"][0].update(status="подозрительная"),      # статус не из списка
                       lambda k: k["reasons"].pop("escalate")):                         # нет причин для действия
            kn = json.loads(json.dumps(good))
            change(kn)
            text = json.dumps(kn, ensure_ascii=False)
            path.write_text(text, encoding="utf-8")
            loaded, problem = load_knowledge(path, sha256_text(text))
            self.assertIsNone(loaded)
            self.assertTrue(problem)

    def test_sha_does_not_depend_on_line_endings(self):
        self.assertEqual(sha256_text("a\r\nb\r\n"), sha256_text("a\nb\n"))


class ValidationTest(Base):
    def test_valid_request(self):
        code, out = self.m.queue(self.req)
        self.assertEqual((code, out["status"], len(out["queue"])), (200, "ok", 6))
        self.assertIs(out["human_decision_required"], True)

    def test_top_level_errors(self):
        self.assertEqual(self.error_of([1, 2]), "object_required")
        self.assertEqual(self.error_of(self.changed(lambda r: r.pop("period"))), "period_required")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(period="  "))), "empty_period")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(period=7))), "period_must_be_string")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(period="x" * 65))), "period_too_long")
        self.assertEqual(self.error_of(self.changed(lambda r: r.pop("transactions"))), "transactions_required")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(transactions={}))),
                         "transactions_must_be_list")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(extra=1))), "unknown_field")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(labels=[1]))), "forbidden_field")

    def test_limits(self):
        small = module_in(self.tmp, max_transactions=3)
        self.assertEqual(self.error_of(self.req, small), "too_many_transactions")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(k=0))), "k_out_of_range")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(k=5001))), "k_out_of_range")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(k="5"))), "k_must_be_integer")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(k=True))), "k_must_be_integer")

    def test_transaction_errors(self):
        tx = lambda fn: self.changed(lambda r: fn(r["transactions"][0]))  # noqa: E731
        self.assertEqual(self.error_of(self.changed(lambda r: r["transactions"].append(5))),
                         "transaction_must_be_object")
        self.assertEqual(self.error_of(tx(lambda t: t.pop("txId"))), "txid_required")
        for bad in ("7", True, 7.0):
            self.assertEqual(self.error_of(tx(lambda t, b=bad: t.update(txId=b))), "txid_must_be_integer")
        self.assertEqual(self.error_of(self.changed(lambda r: r["transactions"].append(dict(r["transactions"][0])))),
                         "duplicate_txid")
        self.assertEqual(self.error_of(tx(lambda t: t.update({"class": "1"}))), "forbidden_field")
        self.assertEqual(self.error_of(tx(lambda t: t.update(time_step=3))), "forbidden_field")
        self.assertEqual(self.error_of(tx(lambda t: t.update(note="x"))), "unknown_field")
        self.assertEqual(self.error_of(tx(lambda t: t.update(features="1,2"))), "features_must_be_list")

    def test_feature_errors_and_hint(self):
        tx = lambda fn: self.changed(lambda r: fn(r["transactions"][0]))  # noqa: E731
        code, out = self.m.queue(tx(lambda t: t.update(features=[1.0] + t["features"])))
        self.assertEqual(out["error"], "wrong_feature_count")
        self.assertIn("номер шага", out["message"])
        self.assertEqual(self.error_of(tx(lambda t: t.update(features=t["features"][:-1]))), "wrong_feature_count")
        for bad in ("0.5", True, None):
            self.assertEqual(self.error_of(tx(lambda t, b=bad: t["features"].__setitem__(3, b))),
                             "feature_must_be_number")
        for bad in (float("nan"), float("inf"), -float("inf")):
            code, out = self.m.queue(tx(lambda t, b=bad: t["features"].__setitem__(3, b)))
            self.assertEqual((out["error"], out["where"]), ("feature_not_finite", {"transaction": 0, "feature": 4}))

    def test_edge_errors_and_warnings(self):
        a, c = self.req["transactions"][0]["txId"], self.req["transactions"][1]["txId"]
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(edges={}))), "edges_must_be_list")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(edges=[[a]]))), "edge_must_be_pair")
        self.assertEqual(self.error_of(self.changed(lambda r: r.update(edges=[[a, 1]]))), "edge_outside_period")
        code, out = self.m.queue(self.changed(lambda r: r.update(edges=[[a, a], [a, c], [c, a]])))
        self.assertEqual(code, 200)
        self.assertEqual({w["code"] for w in out["warnings"]}, {"edge_self_loops_ignored", "edge_repeats_ignored"})
        self.assertEqual(out["counts"]["edges"], 1)


class ScoringTest(Base):
    def test_transform_clips_and_rounds_to_float32(self):
        m = self.m.model
        raw = [lo - 1.0 for lo in m["clip_lo"]]
        z, n_out = transform(m, raw)
        self.assertEqual(n_out, 165 - sum(lo == float("-inf") for lo in m["clip_lo"]))
        expected = [(lo - mu) / s for lo, mu, s in zip(m["clip_lo"], m["mean"], m["std"])]
        self.assertEqual(z, list(struct.unpack("<165f", struct.pack("<165f", *expected))))

    def test_contributions_sum_to_logit(self):
        m = self.m.model
        z, _ = transform(m, self.req["transactions"][0]["features"])
        logit, risk, contrib = core.score(m, z)
        self.assertAlmostEqual(math.fsum(contrib) + m["intercept"], logit, places=12)
        self.assertAlmostEqual(risk, 1 / (1 + math.exp(-logit)), places=12)

    def test_order_by_risk_then_txid(self):
        twin = self.req["transactions"][0]["txId"]
        req = self.changed(lambda r: r["transactions"].append(dict(r["transactions"][0], txId=1)))
        code, out = self.m.queue(dict(req, k=7))
        order = [c["txId"] for c in out["queue"]]
        ids = [t["txId"] for t in req["transactions"]]
        rows = [t["features"] for t in req["transactions"]]
        expected = [t for t, _, _, _ in sorted(self.m.score_all(ids, rows), key=lambda s: (-s[1], s[0]))]
        self.assertEqual(order, expected)
        self.assertEqual(order.index(1) + 1, order.index(twin))      # равные оценки: меньший txId выше

    def test_k_and_determinism(self):
        code, out = self.m.queue(dict(self.req, k=2))
        self.assertEqual(len(out["queue"]), 2)
        code, big = self.m.queue(dict(self.req, k=50))
        self.assertEqual(len(big["queue"]), 6)
        self.assertEqual(json.dumps(self.m.queue(self.demo)), json.dumps(self.m.queue(self.demo)))

    def test_explanation_uses_only_card_facts(self):
        out = self.queue()
        for card in out["queue"]:
            text, k = card["explanation"], card["knowledge"]
            allowed = {str(card["rank"]), str(len(out["queue"])), core.dec(card["risk"]),
                       str(card["out_of_range_features"]), str(k["neighbours"]), str(k["verified_illicit"]),
                       str(k["verified_licit"]), str(k["unverified"]), "1", "0"}
            allowed |= {core.dec(f["contribution"], 2, True) for f in card["top_features"]}
            plain = re.sub(r"feat_\d+", "", text.replace(out["period"], ""))
            self.assertTrue(set(re.findall(r"[+-]?\d+(?:,\d+)?", plain)) <= allowed, (text, allowed))
            for f in re.findall(r"feat_\d+", text):
                self.assertIn(f, [x["feature"] for x in card["top_features"]])
            self.assertIn("Предположение модели", text)
            self.assertIn("Проверенные сведения (реестр 1.0)", text)

    def test_out_of_range_flag(self):
        req, odd = out_of_range_period(self.m.model)
        code, out = self.m.queue(req)
        flagged = [c["txId"] for c in out["queue"] if "out_of_range" in c["flags"]]
        self.assertEqual(flagged, [odd])
        card = next(c for c in out["queue"] if c["txId"] == odd)
        self.assertEqual(card["recommended_action"], "передать эксперту (escalate)")
        self.assertIn("граница доверия", [s["kind"] for s in card["sources"]])

    def test_empty_period(self):
        code, out = self.m.queue({"period": "p", "transactions": []})
        self.assertEqual((code, out["status"], out["queue"]), (200, "no_transactions", []))


class KnowledgeTest(Base):
    def test_guideline_rule_table(self):
        """Таблица 1 инструкции разметчика 1.1 (ЛР 6): (Н, З) -> решение и уверенность."""
        table = {(2, 0): (RULE_YES, "высокая"), (3, 0): (RULE_YES, "высокая"), (1, 0): (RULE_YES, "низкая"),
                 (2, 1): (RULE_YES, "низкая"), (1, 1): (RULE_YES, "низкая"), (1, 2): (RULE_NO, "высокая"),
                 (0, 1): (RULE_NO, "высокая"), (0, 0): (RULE_NO, "низкая")}
        for (ill, lic), expected in table.items():
            self.assertEqual(guideline_rule(ill, lic), expected, (ill, lic))

    def test_registry_admission_and_rule_in_card(self):
        out = self.queue()
        self.assertEqual(self.order(out), [2, 4, 5, 1, 7])
        self.assertEqual([d["txId"] for d in out["already_decided"]], [T(3), T(8), T(36)])
        self.assertTrue(all(d["source"].startswith("реестр 1.0") for d in out["already_decided"]))
        k2 = self.card(out, 2)["knowledge"]
        self.assertEqual((k2["verified_illicit"], k2["rule_K3"]["decision"]), (1, RULE_YES))
        c7 = self.card(out, 7)
        self.assertEqual(c7["knowledge"]["rule_K3"], {"decision": RULE_NO, "confidence": "высокая"})
        self.assertIn("model_rule_conflict", c7["flags"])
        self.assertEqual(c7["recommended_action"], "передать эксперту (escalate)")

    def test_unknown_neighbours_are_not_licit(self):
        """K1: у карточки 1 оба соседа без проверенного статуса, это «нет знания», а не законность."""
        c1 = self.card(self.queue(), 1)
        k = c1["knowledge"]
        self.assertEqual((k["verified_illicit"], k["verified_licit"], k["unverified"]), (0, 0, 2))
        self.assertEqual(k["rule_K3"], {"decision": RULE_NO, "confidence": "низкая"})
        self.assertNotIn("model_rule_conflict", c1["flags"])
        self.assertIn("нет знания", [s["kind"] for s in c1["sources"]])
        self.assertIn("без проверенного статуса 2", c1["explanation"])

    def test_sources_separate_model_from_knowledge(self):
        c7 = self.card(self.queue(), 7)
        kinds = [s["kind"] for s in c7["sources"]]
        self.assertEqual(kinds[0], "предположение модели")
        self.assertIn("проверенное знание", kinds)
        known = next(s for s in c7["sources"] if s["kind"] == "проверенное знание")
        self.assertTrue(known["source"].startswith("реестр 1.0: учебный пример"))
        self.assertIn("K6", next(s for s in c7["sources"] if s["kind"] == "граница доверия")["source"])

    def test_knowledge_unavailable_is_visible(self):
        broken = module_in(self.tmp, knowledge_sha256="0" * 64)
        out = self.queue(broken)
        self.assertEqual(out["status"], "ok")
        self.assertIn("knowledge_unavailable", [w["code"] for w in out["warnings"]])
        self.assertEqual(self.order(out), [2, 8, 4, 5, 1])          # 8 из реестра вернулась в очередь
        for card in out["queue"]:
            self.assertIn("no_knowledge", card["flags"])
            self.assertIn("недоступны", card["explanation"])
            self.assertNotIn("confirm", card["recommended_action"])
        code, res = self.fb(broken, txId=T(8), action="correct", actor="U01", reason_code="error",
                            proposed_status="незаконная")
        self.assertEqual((code, res["error"]), (503, "knowledge_unavailable"))

    def test_knowledge_view_traces_rules(self):
        code, out = self.m.knowledge_view()
        self.assertEqual([r["id"] for r in out["rules"]], [f"K{i}" for i in range(1, 8)])
        self.assertTrue(all(r["source"] and r["where"] and r["text"] for r in out["rules"]))
        self.assertEqual(set(out["reasons"]), set(core.ACTIONS))
        self.assertEqual(len(out["verified"]), 3)


class FeedbackTest(Base):
    def test_correct_waits_for_expert_and_changes_nothing(self):
        before = self.queue()
        code, res = self.fb(txId=T(8), action="correct", actor="U01", reason_code="new_evidence",
                            proposed_status="незаконная")
        self.assertEqual((code, res["status"], res["event"]["current_status"]), (200, "pending_review", "законная"))
        self.assertIs(res["model_updated"], False)
        self.assertIs(res["knowledge_updated"], False)
        after = self.queue()
        self.assertEqual(json.dumps(after["queue"]), json.dumps(before["queue"]))
        self.assertEqual(after["already_decided"][1]["review"], [{"event_id": "ev-000001", "action": "correct"}])
        self.assertEqual(self.m.knowledge["registry"][T(8)]["status"], "законная")
        text = Path(self.m.cfg["knowledge_file"]).read_text(encoding="utf-8")
        self.assertEqual(sha256_text(text), self.m.cfg["knowledge_sha256"])

    def test_escalate_keeps_card_and_marks_it(self):
        code, res = self.fb(txId=T(7), action="escalate", actor="U02", reason_code="conflict",
                            explanation_usefulness=1)
        self.assertEqual((code, res["status"], res["event"]["proposed_status"]), (200, "pending_review", None))
        out = self.queue()
        c7 = self.card(out, 7)
        self.assertEqual((c7["rank"], c7["recommended_action"]), (5, "дождаться решения эксперта"))
        self.assertIn("on_review", c7["flags"])
        self.assertIn("на проверке у эксперта", c7["explanation"])

    def test_confirm_removes_card_and_expert_reject_returns_it(self):
        self.assertEqual(self.fb(txId=T(2), action="confirm", actor="U01", reason_code="E1")[1]["status"], "recorded")
        out = self.queue()
        self.assertNotIn(2, self.order(out))
        mark = next(d for d in out["already_decided"] if d["txId"] == T(2))
        self.assertEqual((mark["status"], mark["source"]), ("незаконная", "решение специалиста (ждет проверки эксперта)"))
        code, res = self.rv("ev-000001", verdict="reject", reason="без проверки цепочки решение преждевременно")
        self.assertEqual((code, res["status"]), (200, "rejected"))
        self.assertEqual(self.order(self.queue())[0], 2)

    def test_feedback_refusals_are_explained_and_not_written(self):
        base = {"txId": T(8), "action": "correct", "actor": "U01", "reason_code": "error",
                "proposed_status": "незаконная"}
        cases = [
            (dict(base, txId=T(7)), 400, "not_in_registry"),
            (dict(base, proposed_status="законная"), 400, "nothing_to_change"),
            ({k: v for k, v in base.items() if k != "proposed_status"}, 400, "proposed_status_required"),
            (dict(base, proposed_status="мошенник"), 400, "proposed_status_invalid"),
            (dict(base, action="confirm", txId=T(2), reason_code="E1"), 400, "proposed_status_not_allowed"),
            ({"txId": T(3), "action": "confirm", "actor": "U01", "reason_code": "E1"}, 409, "already_verified"),
            ({"txId": T(2), "action": "confirm", "actor": "U01", "reason_code": "conflict"}, 400, "reason_invalid"),
            (dict(base, action="delete"), 400, "action_invalid"),
            (dict(base, actor="Иванов"), 400, "actor_must_be_code"),
            (dict(base, actor="U99"), 400, "actor_unknown"),
            (dict(base, actor="EXP01"), 403, "role_not_allowed"),
            (dict(base, explanation_usefulness=3), 400, "usefulness_invalid"),
            (dict(base, explanation_usefulness=True), 400, "usefulness_invalid"),
            (dict(base, comment="x" * 501), 400, "comment_invalid"),
            (dict(base, comment=5), 400, "comment_invalid"),
            (dict(base, label=1), 400, "forbidden_field"),
            (dict(base, note="x"), 400, "unknown_field"),
            (dict(base, txId="8"), 400, "txid_must_be_integer"),
            ({k: v for k, v in base.items() if k != "reason_code"}, 400, "reason_code_required"),
        ]
        for comment in ("почта ivanov.i@mail.ru", "телефон +7 (900) 000-00-00", "карта 1234 5678 9012 3456",
                        "счет 40817810000000000001"):
            cases.append((dict(base, comment=comment), 400, "personal_data_in_comment"))
        for rec, code_expected, error in cases:
            code, res = self.fb(**rec)
            self.assertEqual((code, res.get("error")), (code_expected, error), rec)
            self.assertTrue(res["message"])
        self.assertEqual(read_feedback(self.m.cfg["feedback_file"])[1]["events"], 0)
        self.assertEqual(self.m.feedback([1])[1]["error"], "object_required")

    def test_txids_in_comment_are_allowed(self):
        code, res = self.fb(txId=T(8), action="correct", actor="U01", reason_code="error", proposed_status="незаконная",
                            comment="связана с 9000000007 и 355110144 в одной цепочке")
        self.assertEqual(code, 200, res)

    def test_one_open_event_per_transaction(self):
        self.fb(txId=T(7), action="escalate", actor="U02", reason_code="conflict")
        code, res = self.fb(txId=T(7), action="confirm", actor="U01", reason_code="E1")
        self.assertEqual((code, res["error"], res["where"]), (409, "open_event_exists", {"event_id": "ev-000001"}))
        self.rv("ev-000001", status="незаконная")
        # эскалация принята, но версия реестра еще не собрана: решение эксперта не перебивается новым действием
        code, res = self.fb(txId=T(7), action="reject", actor="U01", reason_code="explained")
        self.assertEqual((code, res["error"]), (409, "accepted_not_in_registry"))

    def test_review_rules(self):
        self.fb(txId=T(7), action="escalate", actor="U02", reason_code="conflict")
        self.fb(txId=T(8), action="correct", actor="U01", reason_code="error", proposed_status="незаконная")
        self.assertEqual(self.rv("ev-000001", actor="U01")[0], 403)
        self.assertEqual(self.rv("ev-000099")[1]["error"], "event_not_found")
        self.assertEqual(self.rv("ev-000001", verdict="maybe")[1]["error"], "verdict_invalid")
        self.assertEqual(self.rv("ev-000001", reason=" ")[1]["error"], "empty_reason")
        self.assertEqual(self.rv("ev-000001", reason="см. a@b.ru")[1]["error"], "personal_data_in_comment")
        self.assertEqual(self.rv("ev-000001")[1]["error"], "status_required")
        self.assertEqual(self.rv("ev-000002", status="законная")[1]["error"], "status_not_allowed")
        self.assertEqual(self.rv("ev-000001", status="незаконная")[0], 200)
        self.assertEqual(self.rv("ev-000001", status="незаконная")[0], 409)
        events, stats = read_feedback(self.m.cfg["feedback_file"])
        self.assertEqual((stats["events"], stats["reviews"]), (2, 1))        # отказы ничего не дописали
        lines = Path(self.m.cfg["feedback_file"]).read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x)["type"] for x in lines], ["feedback", "feedback", "review"])

    def test_event_ids_survive_bad_lines(self):
        bad = {"type": "feedback", "event_id": "ev-000005", "txId": T(9), "action": "delete"}
        Path(self.m.cfg["feedback_file"]).write_text("не json\n" + json.dumps(bad) + "\n", encoding="utf-8")
        code, res = self.fb(txId=T(8), action="correct", actor="U01", reason_code="error", proposed_status="незаконная")
        self.assertEqual(res["event"]["event_id"], "ev-000006")
        self.assertEqual(self.m.health()[1]["feedback"]["bad_lines"], 2)
        self.assertIn("feedback_bad_lines", [w["code"] for w in self.queue()["warnings"]])


class BuildTest(Base):
    def scenario(self):
        self.fb(txId=T(8), action="correct", actor="U01", reason_code="new_evidence", proposed_status="незаконная")
        self.fb(txId=T(7), action="escalate", actor="U02", reason_code="conflict")
        self.fb(txId=T(2), action="confirm", actor="U01", reason_code="E1")
        self.fb(txId=T(5), action="reject", actor="U02", reason_code="explained")
        self.fb(txId=T(1), action="escalate", actor="U02", reason_code="no_knowledge")
        self.rv("ev-000001")
        self.rv("ev-000002", status="незаконная")
        self.rv("ev-000003")
        self.rv("ev-000004", verdict="reject", reason="5 из той же цепочки, нужна проверка")
        return build_knowledge(self.m, Path(self.tmp) / "knowledge_v1.1.json", date="2026-12-17")

    def test_build_takes_only_accepted_events(self):
        out = self.scenario()
        self.assertEqual((out["version"], out["records"]), ("1.1", 5))
        self.assertEqual([(c["txId"], c["before"], c["after"]) for c in out["changes"]],
                         [(T(8), "законная", "незаконная"), (T(7), None, "незаконная"), (T(2), None, "незаконная")])
        self.assertEqual(out["not_included"], {"recorded": 0, "pending_review": 1, "rejected": 1})
        self.assertIs(out["config_switched"], False)
        text = (Path(self.tmp) / "knowledge_v1.1.json").read_text(encoding="utf-8")
        self.assertEqual(sha256_text(text), out["sha256"])
        new = json.loads(text)
        self.assertEqual(new["previous"], {"version": "1.0", "sha256": self.m.cfg["knowledge_sha256"]})
        self.assertEqual(new["included_events"], ["ev-000001", "ev-000002", "ev-000003"])
        rec8 = next(r for r in new["verified"] if r["txId"] == T(8))
        self.assertEqual((rec8["status"], rec8["event_id"], rec8["reviewed_by"]), ("незаконная", "ev-000001", "EXP01"))
        old = Path(self.m.cfg["knowledge_file"]).read_text(encoding="utf-8")
        self.assertEqual(sha256_text(old), self.m.cfg["knowledge_sha256"])      # версия 1.0 не тронута

    def test_new_version_changes_next_decisions_not_scores(self):
        before = self.queue()
        out = self.scenario()
        m11 = module_in(self.tmp, knowledge_file=str(Path(self.tmp) / "knowledge_v1.1.json"),
                        knowledge_sha256=out["sha256"])
        after = self.queue(m11)
        self.assertEqual(self.order(after), [4, 5, 1, 6, 28])
        self.assertEqual(self.card(after, 1)["knowledge"]["rule_K3"], {"decision": RULE_YES, "confidence": "высокая"})
        self.assertEqual(self.card(after, 6)["knowledge"]["rule_K3"]["decision"], RULE_YES)
        self.assertEqual(after["model"]["sha256"], before["model"]["sha256"])
        old = {c["txId"]: c["risk"] for c in before["queue"]}
        self.assertTrue(all(old[c["txId"]] == c["risk"] for c in after["queue"] if c["txId"] in old))

    def test_versions_are_not_overwritten_and_events_not_reapplied(self):
        out = self.scenario()
        with self.assertRaises(FileExistsError):
            build_knowledge(self.m, Path(self.tmp) / "knowledge_v1.1.json")
        m11 = module_in(self.tmp, knowledge_file=str(Path(self.tmp) / "knowledge_v1.1.json"),
                        knowledge_sha256=out["sha256"])
        again = build_knowledge(m11, Path(self.tmp) / "knowledge_v1.2.json")
        self.assertEqual((again["version"], again["changes"]), ("1.2", []))


class FallbackTest(Base):
    def test_fallback_rule_over_registry(self):
        broken = module_in(self.tmp, model_sha256="0" * 64)
        out = self.queue(broken)
        self.assertEqual((out["status"], self.order(out)), ("fallback", [2, 34, 4]))
        self.assertTrue(all(c["risk"] is None and c["flags"] == ["fallback"] for c in out["queue"]))
        self.assertEqual(out["warnings"][0]["code"], "model_unavailable")
        self.assertIn("Оценки модели нет", out["queue"][0]["explanation"])

    def test_no_model_and_no_knowledge_gives_no_queue(self):
        broken = module_in(self.tmp, model_sha256="0" * 64, knowledge_sha256="0" * 64)
        out = self.queue(broken)
        self.assertEqual((out["status"], out["queue"]), ("fallback", []))
        self.assertIn("no_knowledge_for_fallback", [w["code"] for w in out["warnings"]])


class ServerTest(Base):
    def setUp(self):
        super().setUp()
        self.httpd = make_server(self.m, "127.0.0.1", 0)
        self.httpd.quiet = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def call(self, method, path, body=None, data=None):
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_paths(self):
        self.assertEqual(self.call("POST", "/queue", self.demo)[1]["status"], "ok")
        code, res = self.call("POST", "/feedback", {"period": "demo-1", "txId": T(8), "action": "correct",
                                                    "actor": "U01", "reason_code": "error",
                                                    "proposed_status": "незаконная"})
        self.assertEqual((code, res["status"]), (200, "pending_review"))
        self.assertEqual(len(self.call("GET", "/feedback?status=pending_review")[1]["events"]), 1)
        self.assertEqual(self.call("GET", "/feedback?status=bad")[1]["error"], "status_filter_invalid")
        code, res = self.call("POST", "/review", {"event_id": "ev-000001", "verdict": "accept", "actor": "EXP01",
                                                  "reason": "проверено"})
        self.assertEqual((code, res["status"]), (200, "accepted"))
        self.assertEqual(self.call("GET", "/feedback?status=pending_review")[1]["events"], [])
        self.assertEqual(self.call("GET", "/knowledge")[1]["version"], "1.0")
        self.assertEqual(self.call("GET", "/health")[1]["feedback"]["by_status"]["accepted"], 1)
        self.assertEqual(self.call("POST", "/queue", data=b"{")[1]["error"], "invalid_json")
        self.assertEqual(self.call("POST", "/feedback", data="\xff".encode("latin-1"))[1]["error"], "invalid_json")
        for method, path, code in (("GET", "/queue", 405), ("GET", "/review", 405), ("POST", "/health", 405),
                                   ("GET", "/search", 404)):
            self.assertEqual(self.call(method, path, data=b"{}" if method == "POST" else None)[0], code)

    def test_body_too_large_is_not_read(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
            s.sendall(b"POST /feedback HTTP/1.1\r\nHost: x\r\nContent-Length: 999999999\r\n\r\n")
            data = b""
            while True:
                part = s.recv(65536)
                if not part:
                    break
                data += part
        self.assertIn(b" 413 ", data.split(b"\r\n")[0] + b" ")
        self.assertIn(b"body_too_large", data)

    def test_only_loopback(self):
        with self.assertRaises(SystemExit):
            make_server(self.m, "0.0.0.0", 0)


class SynthTest(unittest.TestCase):
    def test_synthetic_is_deterministic_and_not_elliptic(self):
        model = QueueModule(load_config()).model
        a, b = synthetic_period(model), synthetic_period(model)
        self.assertEqual(a, b)
        self.assertTrue(all(t["txId"] >= FIRST_ID for t in a["transactions"]))


if __name__ == "__main__":
    unittest.main()
