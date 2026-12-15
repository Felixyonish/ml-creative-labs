"""Тесты правил оценки ЛР 8: ручной пример из manual_calculation.md, крайние случаи, интервалы, бутстреп."""
import math
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

import eval_v1 as ev
import metrics_v1 as mt

# Ручной пример: очередь из 10 транзакций, незаконные на местах 1, 3, 4, 6 и 9
Y = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 0])
S = np.round(np.linspace(0.95, 0.05, 10), 2)      # оценки строго убывают, порядок очереди совпадает со списком
IDS = np.arange(101, 111)


class ManualExample(unittest.TestCase):
    def test_first_five(self):
        r = ev.period_metrics(Y, S, IDS, 5)
        self.assertEqual((r["найдено"], r["незаконных"], r["ложных тревог"]), (3, 5, 2))
        self.assertAlmostEqual(r["Recall@k"], 0.6)
        self.assertAlmostEqual(r["Precision@k"], 0.6)

    def test_average_precision_by_hand(self):
        by_hand = (1 / 1 + 2 / 3 + 3 / 4 + 4 / 6 + 5 / 9) / 5
        self.assertAlmostEqual(mt.average_precision(Y, S), by_hand)
        self.assertAlmostEqual(by_hand, 0.727778, places=6)

    def test_recall_at_precision_jumps(self):
        # точность после 1, 3, 4, 6 и 9 мест: 1; 0,667; 0,75; 0,667; 0,556
        self.assertAlmostEqual(mt.recall_at_precision(Y, S, 0.80)["recall"], 0.2)
        self.assertAlmostEqual(mt.recall_at_precision(Y, S, 0.75)["recall"], 0.6)

    def test_ideal_order(self):
        yi = np.sort(Y)[::-1]
        self.assertEqual(mt.average_precision(yi, S), 1.0)
        r = ev.period_metrics(yi, S, IDS, 5)
        self.assertEqual((r["Recall@k"], r["Precision@k"]), (1.0, 1.0))

    def test_ndcg_gain_conventions_coincide_for_binary_labels(self):
        # при метках 0 и 1 усиление 2**rel-1 совпадает с rel, поэтому соглашения не смешиваются
        dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(Y[:5]))
        idcg = sum(1 / math.log2(i + 2) for i in range(5))
        self.assertAlmostEqual(dcg / idcg, 0.654809, places=6)
        self.assertAlmostEqual(ndcg_score([Y], [S], k=5), dcg / idcg)

    def test_threshold_of_fifth(self):
        t = ev.threshold_at_k(S, IDS, 5)
        self.assertAlmostEqual(t, 0.55)
        r = ev.block_at_threshold(Y, S, t)
        self.assertEqual((r["отмечено"], r["найдено"], r["ложных тревог"]), (5, 3, 2))


class EdgeCases(unittest.TestCase):
    def test_empty_queue(self):
        r = ev.period_metrics([], [], [], 5, n_illicit=3)
        self.assertEqual((r["статус"], r["Recall@k"], r["Precision@k"]), ("пустая очередь", 0.0, 0.0))
        with self.assertRaises(ValueError):
            ev.period_metrics([], [], [], 5)

    def test_period_without_illicit(self):
        r = ev.period_metrics([0, 0, 0], [0.3, 0.2, 0.1], [1, 2, 3], 2)
        self.assertEqual((r["статус"], r["Precision@k"], r["ложных тревог"]), ("нет незаконных", 0.0, 2))
        self.assertTrue(math.isnan(r["Recall@k"]))
        empty = ev.period_metrics([], [], [], 2, n_illicit=4)
        found = ev.period_metrics([1, 0], [0.9, 0.1], [1, 2], 1)
        self.assertAlmostEqual(ev.mean_over_periods([r, empty, found]), 0.5)   # (0 + 1) / 2, период без незаконных не входит

    def test_block_rules(self):
        nothing = ev.block_at_threshold([1, 0], [0.4, 0.3], 0.5)
        self.assertEqual((nothing["статус"], nothing["Recall"], nothing["Precision"]), ("ничего не отмечено", 0.0, 0.0))
        clean = ev.block_at_threshold([0, 0], [0.6, 0.3], 0.5)
        self.assertEqual((clean["статус"], clean["ложных тревог"]), ("нет незаконных", 1))
        self.assertTrue(math.isnan(clean["Recall"]))
        empty = ev.block_at_threshold([], [], 0.5, n_illicit=2)
        self.assertEqual((empty["статус"], empty["Recall"], empty["Precision"]), ("пустая очередь", 0.0, 0.0))

    def test_ties_ordered_by_txid(self):
        self.assertEqual(ev.period_metrics([1, 0], [0.5, 0.5], [9, 3], 1)["найдено"], 0)
        self.assertEqual(ev.period_metrics([1, 0], [0.5, 0.5], [3, 9], 1)["найдено"], 1)

    def test_short_queue_and_bad_inputs(self):
        self.assertEqual(ev.period_metrics([1, 0], [0.9, 0.1], [1, 2], 5)["k"], 2)
        with self.assertRaises(ValueError):
            ev.period_metrics([1, -1], [0.9, 0.1], [1, 2], 1)      # транзакция без метки
        with self.assertRaises(ValueError):
            ev.period_metrics([1, 0], [0.9, 0.1], [1, 2], 0)       # нулевая нагрузка
        with self.assertRaises(ValueError):
            ev.block_at_threshold([1, 0], [0.9, float("nan")], 0.5)  # оценка не число

    def test_workload_and_subset(self):
        self.assertEqual((ev.workload(4330), ev.workload(0), ev.workload(1000)), (640, 0, 148))
        y = np.r_[np.ones(10, int), np.zeros(90, int)]
        s = np.linspace(1, 0, 100)
        r = ev.recall_without(y, s, np.arange(100), np.arange(100) < 5)    # без первых пяти незаконных
        self.assertEqual((r["k"], r["найдено"], r["незаконных"]), (14, 5, 5))


class Intervals(unittest.TestCase):
    def test_wilson_known_values(self):
        lo, hi = ev.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        lo, hi = ev.wilson(0, 10)
        self.assertAlmostEqual(lo, 0.0, places=6)
        self.assertAlmostEqual(hi, 0.2775, places=4)

    def test_segments_partition(self):
        rng = np.random.default_rng(3)
        y = (rng.random(300) < 0.2).astype(int)
        q = rng.random(300) < 0.3
        seg = rng.choice(["a", "b", "c"], 300)
        t = ev.segment_table(y, q, seg, order=["a", "b", "c"])
        self.assertEqual(t["незаконных"].sum(), y.sum())
        self.assertEqual(t["найдено"].sum(), (q & (y == 1)).sum())
        self.assertEqual(t["законных в первых k"].sum(), (q & (y == 0)).sum())

    def test_guards(self):
        y = np.r_[np.ones(120, int), np.zeros(380, int)]
        ids = np.arange(500)
        base = np.linspace(1, 0, 500)
        worse = base.copy()
        worse[:10] = 0.0                       # десять незаконных из начала очереди уходят в конец,
        worse[400:410] = 2.0                   # а десять законных встают на первые места
        g = ev.guard_checks(y, ids, base, worse, ids < 60, k=100, k_top=100)
        self.assertEqual(g["новая модель"].round(3).tolist(), [0.9, 0.833])
        self.assertEqual(g["выполнена"].tolist(), [False, False])
        self.assertTrue(ev.guard_checks(y, ids, base, base, ids < 60, k=100)["выполнена"].all())


class Bootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = np.r_[np.ones(60, int), np.zeros(240, int)]
        self.groups = np.r_[np.repeat(np.arange(20), 3), -np.ones(240, int)]
        self.s = self.y * 0.4 + rng.random(300)
        self.ids = np.arange(300)

    def test_units_keep_groups_together(self):
        u = ev.bootstrap_units(self.y, self.groups)
        self.assertEqual(len(np.unique(u[:60])), 20)
        self.assertEqual(len(np.unique(u[60:])), 240)
        with self.assertRaises(ValueError):
            ev.bootstrap_units([1], [-1])

    def test_reproducible_and_paired(self):
        u = ev.bootstrap_units(self.y, self.groups)
        a = ev.paired_bootstrap(self.y, {"A": self.s, "B": self.s}, self.ids, u, n_boot=50, seed=7)
        b = ev.paired_bootstrap(self.y, {"A": self.s, "B": self.s}, self.ids, u, n_boot=50, seed=7)
        self.assertTrue(a.equals(b))
        summary = ev.bootstrap_summary(a, "A", "B")
        self.assertEqual(summary["метрика"].tolist(), list(ev.METRICS))
        self.assertTrue((summary["разность: от"] == 0).all() and (summary["разность: до"] == 0).all())


class Neighbours(unittest.TestCase):
    def test_neighbour_max(self):
        out = ev.neighbour_max(4, np.array([0, 1]), np.array([1, 2]), np.array([0.1, 0.5, 0.9, 0.3]))
        self.assertEqual(list(out[:3]), [0.5, 0.9, 0.5])
        self.assertTrue(np.isnan(out[3]))

    def test_full_queue_and_examples(self):
        t = ev.full_queue_composition(np.array([-1, 1, 0, -1]), np.array([0.9, 0.8, 0.7, 0.1]), np.arange(4), [2, 4])
        self.assertEqual(t.iloc[0].tolist(), [2, 1, 1, 0])
        df = pd.DataFrame({"txId": [5, 3, 9, 1], "v": [1, 1, 0, 1]})
        first = ev.pick_examples(df, df["v"] == 1, 2, seed=7)["txId"].tolist()
        self.assertEqual(first, ev.pick_examples(df, df["v"] == 1, 2, seed=7)["txId"].tolist())
        self.assertTrue(set(first) <= {1, 3, 5})


if __name__ == "__main__":
    unittest.main()
