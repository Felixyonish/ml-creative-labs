"""Тесты подготовки v2 на маленьких искусственных данных: каждый тест проверяет конкретную возможную утечку
или конкретное правило инструкции, а не только наличие файлов. Запуск: python -m unittest -v test_prepare_v2"""
import unittest

import numpy as np
import pandas as pd

import prepare_v2 as p


class TrainOnlyTransforms(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(300, 4))
        self.split = np.array(["train"] * 200 + ["val"] * 50 + ["test"] * 50)

    def test_clip_scale_ignores_val_and_test(self):
        # Меняем валидацию и тест до неузнаваемости: параметры обрезки и масштаба не должны измениться
        before = p.fit_clip_scale(self.X, self.split == "train")
        X2 = self.X.copy()
        X2[self.split != "train"] = 1e6
        after = p.fit_clip_scale(X2, self.split == "train")
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_test_rows_are_only_transformed(self):
        # Строки теста не удаляются и не подстраиваются: результат совпадает с применением параметров train
        params = p.fit_clip_scale(self.X, self.split == "train")
        out = p.apply_clip_scale(self.X, params)
        self.assertEqual(out.shape, self.X.shape)
        manual = (np.clip(self.X[-1], params["lo"], params["hi"]) - params["mean"]) / params["std"]
        np.testing.assert_allclose(out[-1], manual.astype(np.float32), rtol=1e-6)


class SplitsAndGroups(unittest.TestCase):
    def test_elliptic_steps_do_not_overlap(self):
        split = p.assign_split(np.arange(1, 50), p.ELLIPTIC_SPLITS)
        steps = {s: set(np.arange(1, 50)[split == s]) for s in ("train", "val", "test")}
        self.assertFalse(steps["train"] & steps["val"] or steps["train"] & steps["test"] or steps["val"] & steps["test"])
        self.assertEqual(max(steps["train"]), 30)
        self.assertEqual(min(steps["test"]), 36)

    def test_unknown_group_is_rejected(self):
        with self.assertRaises(ValueError):
            p.assign_split(np.array([1, 50]), p.ELLIPTIC_SPLITS)

    def test_edge_between_steps_is_rejected(self):
        step = np.array([1, 1, 2])
        self.assertTrue(p.check_edges_within_groups(np.array([0]), np.array([1]), step))
        with self.assertRaises(ValueError):
            p.check_edges_within_groups(np.array([0]), np.array([2]), step)

    def test_paysim_days_do_not_overlap(self):
        day = p.paysim_day(np.arange(1, 744))
        split = p.assign_split(day, p.PAYSIM_SPLITS)
        for a in ("train", "val", "test", "stress"):
            for b in ("train", "val", "test", "stress"):
                if a < b:
                    self.assertFalse(set(day[split == a]) & set(day[split == b]))

    def test_recipient_groups_stay_within_day(self):
        # Один и тот же получатель в разные сутки дает разные группы: связь через сутки невозможна
        dest = np.array([7, 7, 7, 9], dtype=np.uint64)
        day = np.array([1, 1, 2, 1])
        g = p.dest_day_groups(dest, day)
        self.assertEqual(g[0], g[1])
        self.assertNotEqual(g[0], g[2])
        self.assertNotEqual(g[0], g[3])


class LabelsAndFields(unittest.TestCase):
    def test_unknown_is_never_zero(self):
        y = p.elliptic_label(pd.Series(["1", "2", "unknown"]))
        self.assertEqual(y.tolist(), [1, 0, -1])

    def test_bad_class_is_rejected(self):
        with self.assertRaises(ValueError):
            p.elliptic_label(pd.Series(["3"]))

    def test_forbidden_fields_are_rejected(self):
        self.assertTrue(p.check_feature_list(p.ELLIPTIC_FEATURES))
        for bad in ("txId", "time_step", "neighbour_labels", "oldbalanceOrg", "hour"):
            with self.assertRaises(ValueError):
                p.check_feature_list([*p.ELLIPTIC_FEATURES[:3], bad])

    def test_paysim_zero_amount_is_excluded(self):
        df = pd.DataFrame({"amount": [0.0, 5.0, 2e7]})
        reasons = p.paysim_rules(df)
        self.assertEqual((reasons != "").tolist(), [True, False, False])


class PaySimPipeline(unittest.TestCase):
    def test_small_file(self):
        # Маленький CSV в формате PaySim: нулевая сумма, сумма выше порога и один получатель в разные сутки
        import os
        import tempfile
        cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
                "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]
        rows = [(1, "TRANSFER", 100.0, "C1", 100.0, 0.0, "C9", 0.0, 0.0, 1, 0),
                (1, "CASH_OUT", 0.0, "C2", 0.0, 0.0, "C9", 0.0, 0.0, 1, 0),
                (300, "PAYMENT", 2e7, "C3", 0.0, 0.0, "M5", 0.0, 0.0, 0, 0),
                (25, "CASH_IN", 50.0, "C4", 0.0, 0.0, "C9", 0.0, 0.0, 0, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "paysim.csv")
            pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
            out = p.prepare_paysim(path, chunksize=2)
        self.assertEqual(len(out["y"]), 3)                                  # строка с нулевой суммой исключена
        self.assertEqual(out["excluded"]["строка"].tolist(), [3])           # и записана в журнал с номером строки CSV
        self.assertEqual(out["capped"], 1)
        mu, sd = out["amount_scale"]
        self.assertAlmostEqual(float(out["X"][1, -1]), (np.log1p(1e7) - mu) / sd, places=5)   # сумма обрезана до 10 млн
        self.assertAlmostEqual(mu, np.mean(np.log1p([100.0, 50.0])))         # масштаб только по суткам обучения
        self.assertEqual(out["split"].tolist(), ["train", "val", "train"])
        self.assertNotEqual(out["dest_day"][0], out["dest_day"][2])          # C9 в сутки 1 и 2 разные группы
        for field in ("oldbalanceOrg", "newbalanceDest", "step", "isFlaggedFraud"):
            self.assertNotIn(field, out["features"])


class GuidelineRules(unittest.TestCase):
    """Пограничные примеры из инструкции 1.0: код и инструкция должны давать одно и то же решение."""

    def test_decision_borderlines(self):
        self.assertEqual(p.guideline_decision(2, 0), ("1", "высокая"))
        self.assertEqual(p.guideline_decision(1, 0), ("1", "низкая"))
        self.assertEqual(p.guideline_decision(1, 1), ("1", "низкая"))      # поровну: передать
        self.assertEqual(p.guideline_decision(1, 2), ("0", "высокая"))     # законных больше
        self.assertEqual(p.guideline_decision(0, 3), ("0", "высокая"))
        self.assertEqual(p.guideline_decision(0, 0), ("0", "низкая"))      # размеченных связей нет

    def test_comment_templates(self):
        self.assertEqual(p.guideline_comment(1, 0, "цепочка"), "одна незаконная связь")
        self.assertEqual(p.guideline_comment(2, 1, "раздача"), "незаконных больше, но есть законные")
        self.assertEqual(p.guideline_comment(1, 1, "сбор"), "незаконных и законных поровну")
        self.assertEqual(p.guideline_comment(0, 0, "раздача"), "нет размеченных соседей, раздача")
        self.assertEqual(p.guideline_comment(2, 0, "сбор"), "")                # высокая уверенность
        self.assertTrue(p.comment_follows_template("незаконных и законных поровну; 1 исходящая не показана",
                                                   "незаконных и законных поровну"))
        self.assertFalse(p.comment_follows_template("нет размеченных соседей", "нет размеченных соседей, раздача"))

    def test_structure_borderlines(self):
        self.assertEqual(p.structure_type(1, 0), "одиночная")
        self.assertEqual(p.structure_type(1, 1), "цепочка")
        self.assertEqual(p.structure_type(1, 2), "раздача")                # 1 вход и 2 выхода не цепочка
        self.assertEqual(p.structure_type(0, 2), "раздача")
        self.assertEqual(p.structure_type(2, 0), "сбор")
        self.assertEqual(p.structure_type(3, 1), "сбор")
        self.assertEqual(p.structure_type(2, 2), "узел")


class Agreement(unittest.TestCase):
    def test_kappa_on_textbook_example(self):
        # 12 объектов, 10 совпадений, у обоих по 6 меток каждого класса: 0,8333, 0,5 и 0,6667
        a = ["x"] * 6 + ["y"] * 6
        b = ["x"] * 5 + ["y"] + ["x"] + ["y"] * 5
        r = p.cohen_kappa(a, b)
        self.assertAlmostEqual(r["po"], 10 / 12)
        self.assertAlmostEqual(r["pe"], 0.5)
        self.assertAlmostEqual(r["kappa"], 2 / 3)

    def test_kappa_perfect(self):
        self.assertEqual(p.cohen_kappa(["1", "0", "?"], ["1", "0", "?"])["kappa"], 1.0)


class Pilot(unittest.TestCase):
    def setUp(self):
        # 60 транзакций: шаги 1-30 обучение, 31-35 валидация, 36-49 тест; простая цепочка ребер внутри шагов
        rng = np.random.default_rng(1)
        n = 600
        self.step = np.repeat(np.arange(1, 50), n // 49 + 1)[:n]
        self.split = p.assign_split(self.step, p.ELLIPTIC_SPLITS)
        self.y = rng.choice([1, 0, -1], size=n, p=[0.2, 0.3, 0.5])
        src, dst = [], []
        for s in np.unique(self.step):
            idx = np.where(self.step == s)[0]
            for i in range(len(idx) - 1):
                src.append(idx[i])
                dst.append(idx[i + 1])
            if len(idx) > 3:
                src += [idx[0], idx[0]]
                dst += [idx[2], idx[3]]
        self.counts = p.neighbour_counts(n, np.array(src), np.array(dst), self.y)

    def test_pilot_takes_only_validation(self):
        sizes = {"поток": 3, "кандидаты": 1, "контроль незаконные": 1, "контроль законные": 1, "граница: поровну": 0,
                 "граница: законных больше": 0, "граница: 1 вход и 2 выхода": 0, "граница: цепочка без меток": 1}
        table = p.select_pilot(self.y, self.split, self.counts, seed=3, sizes=sizes)
        self.assertTrue((self.split[table["pos"]] == "val").all())
        self.assertEqual(len(set(table["pos"])), len(table))
        self.assertNotIn("y", table.columns)                                # метка в таблицу карточек не попадает


if __name__ == "__main__":
    unittest.main()
