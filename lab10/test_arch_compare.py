"""Тесты ЛР 10 на игрушечных данных: периоды, условия, правило выбора, неполный граф, объяснения, GraphSAGE.

Запуск: python -m unittest test_arch_compare -v
"""
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

import arch_compare as ac
import experiment_h1 as h1

try:
    import torch  # noqa: F401
    import gnn_sage as g
    HAVE_TORCH = True
except ImportError:          # без PyTorch проверяется все, кроме самой сети
    HAVE_TORCH = False


def numbers(found, total, p100, iso_found, iso_total, steps):
    return {"найдено": found, "незаконных": total, "Precision@100": p100, "без соседей: найдено": iso_found,
            "без соседей: незаконных": iso_total, "по шагам": {str(31 + i): v for i, v in enumerate(steps)}}


BASE = numbers(512, 690, 0.84, 291, 310, [55, 246, 19, 26, 166])


class PeriodsTest(unittest.TestCase):
    def test_periods_follow_plan(self):
        self.assertEqual([c for c, _, _ in ac.PERIODS], ["P1", "P2", "P3", "P4", "P5"])
        for _, t_end, block in ac.PERIODS:
            self.assertEqual(block, (t_end + 1, t_end + 5))     # пять шагов сразу после обучения
        self.assertEqual(ac.PERIODS[-1], ("P5", 30, (31, 35)))

    def test_inner_split_as_prototype(self):
        self.assertEqual([ac.inner_split(t) for t in (10, 15, 20, 25, 30)], [9, 13, 18, 22, 26])
        if HAVE_TORCH:
            self.assertEqual([g.inner_split(t) for t in (10, 15, 20, 25, 30)], [9, 13, 18, 22, 26])

    def test_period_features_use_only_training_steps(self):
        rng = np.random.default_rng(0)
        step = np.repeat(np.arange(1, 13), 50)
        X = rng.normal(size=(len(step), 3)).astype(np.float32)
        sc = {"X_raw": X, "X_nn": X, "step": step}
        a = ac.period_features(sc, 10)
        X2 = X.copy()
        X2[step > 10] *= 1000                      # будущие шаги меняются, признаки обучения не должны
        b = ac.period_features({"X_raw": X2, "X_nn": X2, "step": step}, 10)
        np.testing.assert_array_equal(a[step <= 10], b[step <= 10])
        self.assertIs(ac.period_features(sc, 30), X)  # P5 берет X_nn как есть


class ConditionsTest(unittest.TestCase):
    def test_gain_boundary(self):
        need = 512 + 21                            # 0,03 × 690 = 20,7, вверх 21: как 533 в ЛР 9
        ok = ac.period_conditions(BASE, numbers(need, 690, 0.84, 291, 310, [55, 246, 19, 26, 166]), 0)
        self.assertTrue(ok["1"])
        self.assertEqual(ok["нужно найти"], 533)
        self.assertFalse(ac.period_conditions(BASE, numbers(need - 1, 690, 0.84, 291, 310, [55] * 5), 0)["1"])

    def test_guards_and_steps(self):
        c = ac.period_conditions(BASE, numbers(540, 690, 0.81, 282, 310, [55, 246, 19, 26, 165]), 0)
        self.assertTrue(c["4а"])                   # 0,81 = 0,84 - 0,03: на границе выполнено
        self.assertTrue(c["4б"])                   # 282 / 310 = 0,9097 >= 0,9387 - 0,03
        self.assertTrue(c["5"])                    # хуже только на одном шаге
        self.assertEqual(c["шагов не хуже"], 4)
        c = ac.period_conditions(BASE, numbers(540, 690, 0.80, 281, 310, [55, 246, 19, 25, 165]), 0)
        self.assertFalse(c["4а"])
        self.assertFalse(c["4б"])
        self.assertFalse(c["5"])

    def test_failed_run_meets_nothing(self):
        c = ac.period_conditions(BASE, None, 0)
        self.assertFalse(any(c[k] for k in ac.CONDITIONS))
        c = ac.period_conditions(BASE, BASE, 0, ok=False)
        self.assertFalse(any(c[k] for k in ac.CONDITIONS))

    def test_leaks_fail_condition_4v(self):
        self.assertFalse(ac.period_conditions(BASE, BASE, 1)["4в"])

    def test_seed_majority(self):
        yes = {c: True for c in ac.CONDITIONS}
        no1 = {**yes, "1": False}
        met, counts = ac.aggregate_seeds([yes, yes, yes, yes, no1])
        self.assertTrue(met["1"])
        self.assertEqual(counts["1"], 4)
        met, counts = ac.aggregate_seeds([yes, yes, yes, no1, no1])
        self.assertFalse(met["1"])
        self.assertFalse(ac.period_passed(met))


class DecisionTest(unittest.TestCase):
    def test_table6_for_b(self):
        self.assertEqual(ac.decide("Б", 3, False)[0], "включить в ядро")
        self.assertEqual(ac.decide("Б", 2, False)[0], "не включать")
        self.assertEqual(ac.decide("Б", 5, True)[0], "не включать")          # утечки раньше прироста

    def test_table6_for_v(self):
        self.assertEqual(ac.decide("В", 3, False)[0], "следующий кандидат в ядро")
        self.assertEqual(ac.decide("В", 2, False)[0], "не включать в alpha")
        self.assertEqual(ac.decide("В", 4, True)[0], "не включать")
        with self.assertRaises(ValueError):
            ac.decide("Г", 5, False)

    def test_core(self):
        self.assertEqual(ac.core_choice(ac.decide("Б", 3, False)), "Б")
        self.assertEqual(ac.core_choice(ac.decide("Б", 1, False)), "А")


class GraphTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.step = np.repeat([30, 31, 32], 40)
        n = len(self.step)
        src, dst = [], []
        for t in (30, 31, 32):
            idx = np.flatnonzero(self.step == t)
            for _ in range(80):
                a, c = rng.choice(idx, 2, replace=False)
                src.append(a)
                dst.append(c)
        self.src, self.dst = np.array(src), np.array(dst)
        self.sc = {"adj": h1.adjacency(n, self.src, self.dst), "step": self.step, "n": n}
        self.X = rng.normal(size=(n, 4))

    def test_reduced_graphs_are_nested(self):
        i, j = ac.edge_pairs(self.sc, (31, 32))
        self.assertTrue(np.all(i < j))
        self.assertTrue(np.all(self.step[i] >= 31))
        red = ac.reduced_graphs(self.sc, (31, 32))
        e75 = set(zip(*ac.edge_pairs({**self.sc, "adj": red["75%"]}, (31, 32))))
        e50 = set(zip(*ac.edge_pairs({**self.sc, "adj": red["50%"]}, (31, 32))))
        self.assertTrue(e50 <= e75 <= set(zip(i, j)))
        self.assertEqual(len(e75), len(i) - int(round(0.25 * len(i))))
        self.assertEqual(len(e50), len(i) - int(round(0.5 * len(i))))

    def test_neighbour_block_matches_h1_and_fills_isolated(self):
        fit = self.step == 30
        rows = np.flatnonzero(self.step >= 31)
        rows = rows[np.asarray(self.sc["adj"][rows].sum(axis=1)).ravel() > 0]
        F, extra = h1.build_features("h1", self.X, self.src, self.dst, fit_rows=fit, out_rows=rows)
        Z, degree = ac.neighbour_block(self.sc["adj"], self.X, rows, extra["параметры"])
        np.testing.assert_array_equal(F[:, 4:], Z)
        empty = h1.adjacency(len(self.step), np.array([0]), np.array([1]))
        Z0, d0 = ac.neighbour_block(empty, self.X, rows, extra["параметры"])
        self.assertTrue((d0 == 0).all() and (Z0 == 0).all())


class ExplanationTest(unittest.TestCase):
    def test_contributions_sum_to_logit(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(200, 170))
        y = (X[:, 0] + X[:, 166] > 0).astype(int)
        model = LogisticRegression(max_iter=2000).fit(X, y)
        out = ac.explanation_check(model, X, np.arange(200) < 20)
        self.assertTrue(out["совпадает до 1e-9"])
        self.assertIn("доля блока соседей во вкладе, медиана по первым местам", out)


@unittest.skipUnless(HAVE_TORCH, "нет PyTorch")
class GraphSageTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.step = np.repeat(np.arange(1, 9), 30)
        n = len(self.step)
        src, dst = [], []
        for t in range(1, 9):
            idx = np.flatnonzero(self.step == t)
            for _ in range(60):
                a, c = rng.choice(idx, 2, replace=False)
                src.append(a)
                dst.append(c)
        self.adj = h1.adjacency(n, np.array(src), np.array(dst))
        self.X = rng.normal(size=(n, 6)).astype(np.float32)
        self.y = (self.X[:, 0] + 0.5 * rng.normal(size=n) > 0.8).astype(np.int64)
        self.y[rng.random(n) < 0.3] = -1                 # часть без метки

    def test_subgraph_edges(self):
        nodes = np.flatnonzero(self.step == 2)
        ei = g.subgraph_edges(self.adj, nodes).numpy()
        sub = self.adj[nodes][:, nodes]
        self.assertEqual(ei.shape[1], sub.nnz)
        self.assertTrue((ei < len(nodes)).all())
        with self.assertRaises(ValueError):
            g.subgraph_edges(self.adj, nodes[::-1])

    def test_class_weights(self):
        w = g.class_weights(np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(float(w[0]), 4 / 6, places=6)
        self.assertAlmostEqual(float(w[1]), 2.0, places=6)
        with self.assertRaises(ValueError):
            g.class_weights(np.array([0, 0]))

    def test_same_seed_same_scores_and_no_label_leak(self):
        y_train = np.where(self.step <= 7, self.y, -1)
        a = g.fit_period(self.X, y_train, self.step, self.adj, 7, (8, 8), seed=1)
        b2 = g.fit_period(self.X, y_train, self.step, self.adj, 7, (8, 8), seed=1)
        np.testing.assert_array_equal(a["оценки"], b2["оценки"])
        self.assertEqual(a["последний шаг этапа 1"], 6)
        self.assertGreaterEqual(a["этап 1"]["лучшая эпоха"], 1)
        self.assertEqual(a["этап 2"]["эпох пройдено"], a["этап 1"]["лучшая эпоха"])
        y_other = y_train.copy()
        y_other[self.step == 8] = 1                     # метки периода оценки не должны ни на что влиять
        c = g.fit_period(self.X, y_other, self.step, self.adj, 7, (8, 8), seed=1)
        np.testing.assert_array_equal(a["оценки"], c["оценки"])
        self.assertEqual(g.n_parameters(a["модель"]), 6 * 128 * 2 + 128 + 128 * 128 * 2 + 128 + 128 * 64 * 2 + 64
                         + 2 * (128 + 128 + 64) + 64 * 2 + 2)

    def test_eval_steps_after_training(self):
        with self.assertRaises(ValueError):
            g.fit_period(self.X, self.y, self.step, self.adj, 7, (7, 8), seed=1)


if __name__ == "__main__":
    unittest.main()
