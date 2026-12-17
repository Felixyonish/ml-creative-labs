"""Тесты модуля очереди (только стандартная библиотека). Запуск из папки lab11:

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
from .core import DECISIONS, QueueModule, load_config, sha256_text, transform
from .server import make_server
from .synth import FIRST_ID, out_of_range_period, synthetic_period


def module_in(tmp, **changes):
    cfg = dict(load_config(), journal_file=str(Path(tmp) / "journal.jsonl"))
    cfg.update(changes)
    return QueueModule(cfg)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.m = module_in(self.tmp)
        self.req = synthetic_period(self.m.model, n=6, n_risky=2, n_edges=6, k=6, seed=3)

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


class ConfigModelTest(Base):
    def test_config_and_model_load(self):
        self.assertEqual(self.m.mode, "ok")
        self.assertEqual(len(self.m.model["features"]), 165)
        self.assertTrue(Path(self.m.cfg["model_file"]).is_absolute())

    def test_config_without_field_is_rejected(self):
        bad = Path(self.tmp) / "config.json"
        bad.write_text(json.dumps({"config_version": "1.0"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(bad)

    def test_wrong_sha_or_missing_file_means_fallback(self):
        self.assertEqual(module_in(self.tmp, model_sha256="0" * 64).mode, "fallback")
        self.assertEqual(module_in(self.tmp, model_file=str(Path(self.tmp) / "none.json")).mode, "fallback")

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
        self.assertEqual(json.dumps(self.m.queue(self.req)), json.dumps(self.m.queue(self.req)))

    def test_explanation_uses_only_card_facts(self):
        code, out = self.m.queue(self.req)
        for card in out["queue"]:
            text = card["explanation"]
            allowed = {str(card["rank"]), str(len(out["queue"])), core.dec(card["risk"]),
                       str(card["neighbours"]["count"]), str(card["out_of_range_features"]), "165", "6"}
            allowed |= {core.dec(f["contribution"], 2, True) for f in card["top_features"]}
            allowed |= {str(n) for n in card["neighbours"]["decisions"].values()}
            plain = re.sub(r"feat_\d+", "", text.replace(out["period"], ""))
            numbers = re.findall(r"[+-]?\d+(?:,\d+)?", plain)
            self.assertTrue(set(numbers) <= allowed | {"1", "0"}, (numbers, allowed))
            for f in re.findall(r"feat_\d+", text):
                self.assertIn(f, [x["feature"] for x in card["top_features"]])

    def test_out_of_range_flag(self):
        req, odd = out_of_range_period(self.m.model)
        code, out = self.m.queue(req)
        flagged = [c["txId"] for c in out["queue"] if "out_of_range" in c["flags"]]
        self.assertEqual(flagged, [odd])

    def test_empty_period(self):
        code, out = self.m.queue({"period": "p", "transactions": []})
        self.assertEqual((code, out["status"], out["queue"]), (200, "no_transactions", []))


class JournalFallbackTest(Base):
    def decide(self, tx_id, decision, module=None):
        return (module or self.m).decide({"period": "p", "txId": tx_id, "decision": decision, "actor": "analyst01"})

    def test_decision_shown_in_card_and_last_wins(self):
        a, c = self.req["edges"][0]
        self.assertEqual(self.decide(c, "законная")[0], 200)
        self.assertEqual(self.decide(c, "подозрительная")[0], 200)
        code, out = self.m.queue(self.req)
        card = next(x for x in out["queue"] if x["txId"] == a)
        self.assertEqual(card["neighbours"]["decisions"]["подозрительная"], 1)
        self.assertEqual(card["neighbours"]["decisions"]["законная"], 0)

    def test_decision_errors(self):
        bad = lambda **kw: self.m.decide(dict({"period": "p", "txId": 1, "decision": DECISIONS[0], "actor": "a"}, **kw))  # noqa: E731
        self.assertEqual(bad(decision="мошенник")[1]["error"], "decision_invalid")
        self.assertEqual(bad(actor="")[1]["error"], "empty_actor")
        self.assertEqual(bad(txId="1")[1]["error"], "txid_must_be_integer")
        self.assertEqual(bad(comment="x" * 501)[1]["error"], "comment_invalid")
        self.assertEqual(bad(label=1)[1]["error"], "forbidden_field")

    def test_bad_journal_lines_are_counted(self):
        Path(self.m.cfg["journal_file"]).write_text("не json\n{}\n", encoding="utf-8")
        code, out = self.m.health()
        self.assertEqual(out["journal"], {"records": 0, "bad_lines": 2})

    def test_fallback_rule_ldr6(self):
        broken = module_in(self.tmp, model_sha256="0" * 64)
        code, out = broken.queue(self.req)
        self.assertEqual((out["status"], out["queue"]), ("fallback", []))
        self.assertIn("no_journal_decisions", [w["code"] for w in out["warnings"]])
        a, c = self.req["edges"][0]
        self.decide(c, "подозрительная", broken)
        code, out = broken.queue(self.req)
        self.assertEqual(out["status"], "fallback")
        self.assertIn(a, [x["txId"] for x in out["queue"]])
        self.assertTrue(all(x["risk"] is None and x["flags"] == ["fallback"] for x in out["queue"]))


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

    def call(self, method, path, data=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_paths(self):
        code, out = self.call("POST", "/queue", json.dumps(self.req).encode("utf-8"))
        self.assertEqual((code, out["status"]), (200, "ok"))
        self.assertEqual(self.call("POST", "/queue", b"{")[1]["error"], "invalid_json")
        self.assertEqual(self.call("POST", "/queue", "\xff".encode("latin-1"))[1]["error"], "invalid_json")
        self.assertEqual(self.call("GET", "/queue")[0], 405)
        self.assertEqual(self.call("GET", "/search")[0], 404)
        self.assertEqual(self.call("GET", "/health")[1]["status"], "ok")

    def test_body_too_large_is_not_read(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as s:
            s.sendall(b"POST /queue HTTP/1.1\r\nHost: x\r\nContent-Length: 999999999\r\n\r\n")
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
