"""Тесты эксперимента ЛР 9 на маленьких придуманных данных (настоящие данные не нужны).

Запуск из папки lab09:  python -m unittest test_experiment_h1 -v
"""
import json
import unittest
import warnings

import numpy as np

import experiment_h1 as ex

BASE_STEPS = {"31": 55, "32": 246, "33": 19, "34": 26, "35": 166}


def numbers(found=512, p100=0.84, iso=291, wo=468, steps=None):
    """Числа модели в том виде, в каком их отдает model_numbers (только нужные правилу)."""
    return {"найдено": found, "незаконных": 690, "Precision@100": p100,
            "без размеченных соседей: найдено": iso, "без размеченных соседей: незаконных": 310,
            "без двух больших схем: найдено": wo, "без двух больших схем: незаконных": 545,
            "без двух больших схем: Recall": wo / 545, "найдено по шагам": dict(steps or BASE_STEPS)}


def met_of(rule):
    return dict(zip(rule["№"], rule["выполнено"].astype(bool)))


class TestNeighbours(unittest.TestCase):
    # 0-1-2 цепочка, 3 связана с 2 дважды и встречным ребром, 4-5 отдельная пара, у 4 петля
    SRC = np.array([0, 1, 2, 3, 2, 4, 4])
    DST = np.array([1, 2, 3, 2, 3, 5, 4])

    def test_adjacency_counts_each_neighbour_once(self):
        adj = ex.adjacency(6, self.SRC, self.DST).toarray()
        self.assertTrue((adj == adj.T).all())
        self.assertEqual(adj.max(), 1.0)
        self.assertEqual(np.trace(adj), 0.0)                       # петля не делает транзакцию соседом себе
        self.assertEqual(adj.sum(axis=1).tolist(), [1, 2, 2, 1, 1, 1])

    def test_adjacency_rejects_bad_edges(self):
        with self.assertRaises(ValueError):
            ex.adjacency(3, np.array([0, 1]), np.array([1]))
        with self.assertRaises(ValueError):
            ex.adjacency(3, np.array([0]), np.array([3]))

    def test_neighbour_mean_by_hand(self):
        X = np.arange(12, dtype=float).reshape(6, 2)              # строка i: (2i, 2i+1)
        Z, deg = ex.neighbour_mean(X, self.SRC, self.DST)
        self.assertEqual(deg.tolist(), [1, 2, 2, 1, 1, 1])
        np.testing.assert_allclose(Z[0], X[1])
        np.testing.assert_allclose(Z[1], (X[0] + X[2]) / 2)
        np.testing.assert_allclose(Z[2], (X[1] + X[3]) / 2)        # повтор ребра 2-3 не удваивает соседа
        np.testing.assert_allclose(Z[4], X[5])
        rows = np.array([5, 2])
        Zr, degr = ex.neighbour_mean(X, self.SRC, self.DST, rows)
        np.testing.assert_allclose(Zr, Z[rows])
        self.assertEqual(degr.tolist(), [1, 2])

    def test_neighbour_mean_refuses_isolated(self):
        with self.assertRaises(ValueError):
            ex.neighbour_mean(np.ones((4, 2)), np.array([0]), np.array([1]))

    def test_standardize_uses_only_fit_rows(self):
        Z = np.array([[1.0, 5.0], [3.0, 5.0], [100.0, 7.0]])
        fit = np.array([True, True, False])
        Zs, params = ex.standardize(Z, fit)
        np.testing.assert_allclose(params["mean"], [2.0, 5.0])
        np.testing.assert_allclose(params["std"], [1.0, 1.0])      # нулевой разброс заменяется на 1
        np.testing.assert_allclose(Zs[:2].mean(axis=0), [0.0, 0.0])
        Z2 = Z.copy()
        Z2[2] = [-50.0, 0.0]
        np.testing.assert_allclose(ex.standardize(Z2, fit)[0][:2], Zs[:2])
        with self.assertRaises(ValueError):
            ex.standardize(Z, np.array([False, False, False]))


class TestFeatures(unittest.TestCase):
    """Три шага-компоненты: 0-3 обучение, 4-6 валидация, 7-9 тест. Ребер между шагами нет, как в Elliptic."""
    SRC = np.array([0, 1, 2, 4, 5, 7, 8])
    DST = np.array([1, 2, 3, 5, 6, 8, 9])

    def setUp(self):
        self.X = np.random.default_rng(0).normal(size=(10, 3))
        self.fit = np.zeros(10, dtype=bool)
        self.fit[:4] = True
        self.out = np.array([0, 1, 2, 3, 4, 5, 6])

    def test_baseline_mode_is_unchanged_features(self):
        F, info = ex.build_features("baseline", self.X, self.SRC, self.DST, self.fit, self.out)
        np.testing.assert_array_equal(F, self.X[self.out])
        self.assertEqual(info, {})

    def test_h1_mode_shape_and_standardization(self):
        F, info = ex.build_features("h1", self.X, self.SRC, self.DST, self.fit, self.out)
        self.assertEqual(F.shape, (7, 6))
        np.testing.assert_array_equal(F[:, :3], self.X[self.out])
        np.testing.assert_allclose(F[:4, 3:].mean(axis=0), 0.0, atol=1e-12)
        Z, _ = ex.neighbour_mean(self.X, self.SRC, self.DST)
        params = info["параметры"]
        np.testing.assert_allclose(F[4:, 3:], (Z[4:7] - params["mean"]) / params["std"])

    def test_test_rows_do_not_change_features(self):
        F, _ = ex.build_features("h1", self.X, self.SRC, self.DST, self.fit, self.out)
        X2 = self.X.copy()
        X2[7:] = 1000.0
        F2, _ = ex.build_features("h1", X2, self.SRC, self.DST, self.fit, self.out)
        np.testing.assert_array_equal(F, F2)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            ex.build_features("gnn", self.X, self.SRC, self.DST, self.fit, self.out)

    def test_feature_names(self):
        self.assertEqual(ex.feature_names("baseline", ["a", "b"]), ["a", "b"])
        self.assertEqual(ex.feature_names("h1", ["a"]), ["a", "среднее соседей: a"])


class TestRule(unittest.TestCase):
    def test_bounds_from_lr8(self):
        rule = ex.rule_table(numbers(), numbers(found=533, p100=0.81, iso=282), 0.001, 0)
        self.assertEqual(rule["граница"].tolist()[:2], ["найдено от 533", "больше 0"])
        self.assertTrue(all(met_of(rule).values()))
        rule = ex.rule_table(numbers(), numbers(found=532, p100=0.80, iso=281), 0.0, 1)
        self.assertEqual([c for c, ok in met_of(rule).items() if not ok], ["1", "2", "4а", "4б", "4в"])

    def test_condition_3_and_5(self):
        worse = dict(BASE_STEPS, **{"33": 18, "34": 25})
        rule = ex.rule_table(numbers(), numbers(found=540, wo=467, steps=worse), 0.01, 0)
        met = met_of(rule)
        self.assertFalse(met["3"])
        self.assertFalse(met["5"])
        self.assertEqual(rule.loc[rule["№"] == "5", "H1"].item(), "3 из 5")
        one_worse = dict(BASE_STEPS, **{"33": 18})
        self.assertTrue(met_of(ex.rule_table(numbers(), numbers(found=540, steps=one_worse), 0.01, 0))["5"])

    def test_decision_order(self):
        all_ok = {c: True for c in ("1", "2", "3", "4а", "4б", "4в", "5")}
        self.assertEqual(ex.decide(all_ok, True)[0], "включить")
        self.assertEqual(ex.decide(dict(all_ok, **{"4а": False}), False)[0], "проверить дополнительно")
        self.assertEqual(ex.decide(dict(all_ok, **{"1": False, "4б": False}), True)[0], "не включать")
        self.assertIn("4б", ex.decide(dict(all_ok, **{"1": False, "4б": False}), True)[1])
        self.assertEqual(ex.decide(dict(all_ok, **{"1": False}), True)[0], "не включать")
        self.assertEqual(ex.decide(dict(all_ok, **{"2": False}), True)[0], "проверить дополнительно")
        self.assertEqual(ex.decide(dict(all_ok, **{"3": False, "5": False}), True)[0], "проверить дополнительно")

    def test_verdict_marks_negative_result(self):
        all_ok = {c: True for c in ("1", "2", "3", "4а", "4б", "4в", "5")}
        self.assertEqual(ex.verdict(all_ok, True)["гипотеза"], "подтверждена")
        v = ex.verdict(dict(all_ok, **{"3": False}), True)
        self.assertEqual((v["гипотеза"], v["отрицательный результат"]), ("не подтверждена", True))
        v = ex.verdict(dict(all_ok, **{"5": False}), True)
        self.assertEqual((v["отрицательный результат"], v["решение"]), (False, "проверить дополнительно"))


class TestNumbersAndTables(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n = 400
        self.y = (rng.random(n) < 0.2).astype(int)
        self.s = np.round(rng.random(n) * 0.6 + 0.4 * self.y, 3)     # округление дает равные оценки
        self.ids = rng.permutation(n) + 1000
        self.steps = np.repeat(np.array(ex.STEPS), n // 5)
        self.iso = rng.random(n) < 0.3
        self.big = rng.random(n) < 0.1

    def test_model_numbers_match_queue(self):
        k = 60
        nums = ex.model_numbers(self.y, self.s, self.ids, self.iso, self.big, self.steps, k=k)
        first = np.lexsort((self.ids, -self.s))[:k]
        self.assertEqual(nums["найдено"], int(self.y[first].sum()))
        self.assertEqual(sum(nums["найдено по шагам"].values()), nums["найдено"])
        self.assertEqual(nums["без размеченных соседей: найдено"], int(self.y[first][self.iso[first]].sum()))
        self.assertEqual(nums["Precision@100"], self.y[np.lexsort((self.ids, -self.s))[:100]].mean())

    def test_transitions_and_segments_agree(self):
        s2 = self.s.copy()
        s2[self.y == 1] += 0.05
        k = 80
        qb, qn = ex.ev.in_first_k(self.s, self.ids, k), ex.ev.in_first_k(s2, self.ids, k)
        tr = ex.transitions(self.y, qb, qn)
        self.assertTrue((tr[["в первых 640 у обеих", "только у baseline", "только у H1", "ни у одной"]].sum(axis=1)
                         == tr["всего"]).all())
        cuts = {"шаг": (self.steps.astype(str), [str(t) for t in ex.STEPS])}
        seg = ex.segment_comparison(self.y, self.ids, self.s, s2, cuts, k=k)
        ill = tr.iloc[0]
        self.assertEqual(seg["разность"].sum(), ill["только у H1"] - ill["только у baseline"])

    def test_examples_follow_groups(self):
        import pandas as pd
        k = 80
        s2 = self.s[::-1].copy()
        qb, qn = ex.ev.in_first_k(self.s, self.ids, k), ex.ev.in_first_k(s2, self.ids, k)
        frame = pd.DataFrame({"txId": self.ids, "метка": self.y, "qb": qb, "qn": qn})
        out = ex.example_table(frame, qb, qn, n=2)
        self.assertTrue((out["метка"] == 1).all())
        up = out[out["группа"] == "H1 подняла в первые 640"]
        self.assertTrue((~up["qb"] & up["qn"]).all())
        self.assertLessEqual(out.groupby("группа").size().max(), 2)


class TestChecks(unittest.TestCase):
    def test_conditions_mismatch_stops(self):
        cond = json.loads(ex.CONDITIONS.read_text(encoding="utf-8"))
        code = dict(cond["код (sha256)"])
        ex.check_conditions(cond, cond["данные"]["sha256 манифеста"], cond["модель"]["настройки ЛР 7 (sha256)"], code)
        code["eval_v1.py"] = "0" * 64
        with self.assertRaises(RuntimeError):
            ex.check_conditions(cond, cond["данные"]["sha256 манифеста"], cond["модель"]["настройки ЛР 7 (sha256)"], code)

    def test_fit_records_non_convergence(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 4))
        y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
        settings = json.loads(json.dumps(ex.b.SETTINGS))
        settings["модель"]["max_iter"] = 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, info = ex.fit_recorded(X, y, settings)
        self.assertFalse(info["сошелся"])
        _, info = ex.fit_recorded(X, y)
        self.assertTrue(info["сошелся"])

    def test_clean_makes_plain_json(self):
        out = ex._clean({"a": np.float32(0.1234567), "b": np.int64(3), "c": np.bool_(True), "d": float("nan"),
                         "e": [np.float64(1 / 3)]})
        self.assertEqual(out, {"a": 0.123457, "b": 3, "c": True, "d": None, "e": [0.333333]})
        self.assertEqual(json.loads(json.dumps(out)), out)


if __name__ == "__main__":
    unittest.main()
