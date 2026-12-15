"""Тесты baseline и метрик (ЛР 7). Запуск: python -m unittest test_baseline -v (из папки lab07, данные не нужны)."""
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import baseline as b
import metrics_v1 as mt


class Metrics(unittest.TestCase):
    def test_hand_example(self):
        # Очередь: 1, 0, 1, 0. Средняя точность = 0,5*1 + 0,5*2/3
        y, s, ids = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], [1, 2, 3, 4]
        self.assertAlmostEqual(mt.average_precision(y, s), 0.5 + 1 / 3)
        self.assertEqual(mt.top_k(y, s, ids, 2), {"k": 2, "найдено": 1, "precision": 0.5, "recall": 0.5})
        self.assertAlmostEqual(mt.roc_auc(y, s), 0.75)
        r = mt.recall_at_precision(y, s, 0.8)
        self.assertEqual((r["recall"], r["отмечено"], r["порог"]), (0.5, 1, 0.9))

    def test_same_as_sklearn_with_ties(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = rng.integers(0, 2, 300)
            s = np.round(rng.random(300), 1)          # много равных оценок
            self.assertAlmostEqual(mt.average_precision(y, s), average_precision_score(y, s), places=12)
            self.assertAlmostEqual(mt.roc_auc(y, s), roc_auc_score(y, s), places=12)

    def test_ties_ordered_by_id(self):
        y, s = np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])
        self.assertEqual(list(mt.queue_order(s, [40, 30, 20, 10])), [3, 2, 1, 0])
        self.assertEqual(mt.top_k(y, s, [40, 30, 20, 10], 1)["найдено"], 1)   # первым идет номер 10
        self.assertEqual(mt.top_k(y, s, [10, 20, 30, 40], 1)["найдено"], 0)   # первым идет номер 10, но он законный
        self.assertEqual(mt.tie_at_k(s, [1, 2, 3, 4], 2), {"равных оценок": 4, "из них в первых k": 2})
        self.assertAlmostEqual(mt.expected_precision_at_k(y, s, 2), 0.5)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            mt.average_precision([], [])                       # пустая выборка
        with self.assertRaises(ValueError):
            mt.average_precision([1, -1, 0], [0.3, 0.2, 0.1])   # транзакция без метки
        with self.assertRaises(ValueError):
            mt.average_precision([1, 0], [np.nan, 0.1])         # пропуск в оценке
        with self.assertRaises(ValueError):
            mt.average_precision([0, 0], [0.2, 0.1])            # нет незаконных
        with self.assertRaises(ValueError):
            mt.top_k([1, 0], [0.2, 0.1], [1, 2], 3)             # k больше выборки
        with self.assertRaises(ValueError):
            mt.top_k([1, 0], [0.2, 0.1], [7, 7], 1)             # повтор номера

    def test_threshold_without_flags(self):
        r = mt.at_threshold([1, 0, 1], [0.2, 0.1, 0.3], 0.5)
        self.assertEqual((r["отмечено"], r["recall"], r["fn"]), (0, 0.0, 2))
        self.assertTrue(np.isnan(r["precision"]))
        self.assertEqual(mt.recall_at_precision([0, 1], [0.9, 0.1], 0.8)["recall"], 0.0)

    def test_bootstrap_reproducible(self):
        rng = np.random.default_rng(1)
        y = (rng.random(500) < 0.2).astype(int)
        s = y * 0.5 + rng.random(500)
        a = mt.bootstrap_ci(y, s, np.arange(500), k=50, n_boot=200, seed=7)
        self.assertEqual(a, mt.bootstrap_ci(y, s, np.arange(500), k=50, n_boot=200, seed=7))
        lo, hi = a["PR-AUC"]
        self.assertTrue(lo <= mt.average_precision(y, s) <= hi)


class Model(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.X = rng.normal(size=(400, 5))
        self.y = (self.X[:, 0] + 0.5 * rng.normal(size=400) > 1).astype(int)

    def test_deterministic(self):
        m1, m2 = b.fit(self.X, self.y), b.fit(self.X, self.y)
        self.assertTrue(np.array_equal(m1.coef_, m2.coef_))
        self.assertEqual(b.model_fingerprint(m1), b.model_fingerprint(m2))

    def test_refuses_unlabeled_and_missing(self):
        with self.assertRaises(ValueError):
            b.fit(self.X, np.r_[self.y[:-1], -1])
        X = self.X.copy()
        X[0, 0] = np.nan
        with self.assertRaises(ValueError):
            b.fit(X, self.y)

    def test_contributions_explain_logit(self):
        m = b.fit(self.X, self.y)
        logit = b.contributions(m, self.X).sum(1) + m.intercept_[0]
        self.assertTrue(np.allclose(1 / (1 + np.exp(-logit)), b.score(m, self.X)))

    def test_settings_hash(self):
        changed = {**b.SETTINGS, "модель": {**b.SETTINGS["модель"], "C": 0.5}}
        self.assertEqual(b.settings_sha256(), b.settings_sha256(dict(b.SETTINGS)))
        self.assertNotEqual(b.settings_sha256(), b.settings_sha256(changed))


class DataAndSplits(unittest.TestCase):
    def test_features_from_roles(self):
        names, cols = b.elliptic_features()
        self.assertEqual(len(names), 165)
        self.assertFalse({"txId", "time_step", "class", "step"} & set(names))
        self.assertEqual(cols.min(), 0)
        self.assertEqual(cols.max(), 164)

    def test_masks_and_hidden_test_labels(self):
        arrays = {"elliptic_split": np.array([0, 0, 1, 1, 2, 2], np.int8),
                  "elliptic_y": np.array([1, -1, 0, -1, 1, 0], np.int8)}
        hidden = b.hide_test_labels(arrays)
        self.assertEqual(list(hidden["elliptic_y"]), [1, -1, 0, -1, -1, -1])
        self.assertEqual(list(arrays["elliptic_y"]), [1, -1, 0, -1, 1, 0])   # исходный массив не меняется
        m = b.elliptic_masks(hidden)
        self.assertEqual(list(np.where(m["train"])[0]), [0])
        self.assertEqual(list(np.where(m["val"])[0]), [2])
        self.assertEqual(list(np.where(m["val_all"])[0]), [2, 3])


class GraphAndRule(unittest.TestCase):
    def test_illicit_groups(self):
        # 0-1-2 незаконные цепочкой, 3 законная между 2 и 4, 4 незаконная одна
        y = np.array([1, 1, 1, 0, 1])
        src, dst = np.array([0, 1, 2, 3]), np.array([1, 2, 3, 4])
        comp, size = b.illicit_groups(y, src, dst)
        self.assertEqual(list(size), [3, 3, 3, 0, 1])
        self.assertEqual(comp[3], -1)
        self.assertNotEqual(comp[0], comp[4])

    def test_rule_ignores_own_label(self):
        # 0 и 1 незаконные соседи узла 2; узел 3 связан только с законным 4
        src, dst = np.array([0, 1, 3]), np.array([2, 2, 4])
        for own in (0, 1):
            flag, counts = b.rule_lr6(np.array([1, 1, own, 0, 0]), src, dst)
            self.assertTrue(flag[2])
            self.assertFalse(flag[3])
            self.assertEqual((counts["ill"][2], counts["lic"][3]), (2, 1))


class Cases(unittest.TestCase):
    def test_cases_reproducible_and_from_right_cells(self):
        rng = np.random.default_rng(3)
        n = 200
        detail = pd.DataFrame({"txId": np.arange(n) * 7, "оценка": rng.random(n), "клетка": rng.choice(b.CELLS, n),
                               "Н": 0, "З": 1, "правило ЛР 6": 0, "из самой большой группы": False,
                               "копия признаков": False, "связей": 1})
        c1, c2 = b.select_cases(detail), b.select_cases(detail)
        self.assertTrue(c1.equals(c2))
        self.assertEqual(len(c1), 20)
        self.assertTrue((c1["случай"].str[:2] == c1["клетка"]).all())
        self.assertEqual(list(c1["итог"].value_counts().sort_index()), [10, 10])


if __name__ == "__main__":
    unittest.main()
