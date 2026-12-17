"""Синтетические периоды для примеров, тестов и сложных случаев.

Это не транзакции Elliptic: признаки собираются из параметров масштаба модели (среднее и разброс шагов 1-30)
так, чтобы логит получился заданным, а txId начинаются с 9 000 000 001 и в Elliptic не встречаются. Меток
у синтетических транзакций нет, оценка риска для них ничего не говорит о настоящих переводах: они нужны,
чтобы модуль можно было запустить и проверить без набора данных (данные Elliptic в репозиторий не кладутся).
"""
import random

FIRST_ID = 9_000_000_001


def _features(model, target_logit, rng, noise=0.03):
    """Признаки, при которых логит модели близок к target_logit: сдвиг вдоль вектора коэффициентов и шум."""
    coef, b = model["coef"], model["intercept"]
    norm2 = sum(c * c for c in coef)
    s = (target_logit - b) / norm2
    z = [s * c + rng.gauss(0.0, noise) for c in coef]
    return [round(model["mean"][j] + model["std"][j] * z[j], 6) for j in range(len(coef))]


def synthetic_period(model, period="demo-1", n=40, n_risky=8, n_edges=50, k=5, seed=11, first_id=FIRST_ID):
    """Закрытый период: n транзакций, из них n_risky с высоким логитом и связанных в цепочку (как схема),
    остальные со случайными связями. Порядок транзакций во входе перемешан."""
    rng = random.Random(seed)
    txs = []
    for i in range(n):
        target = rng.uniform(8.0, 20.0) if i < n_risky else rng.uniform(-14.0, -3.0)   # после обрезки логит -1...+4
        txs.append({"txId": first_id + i, "features": _features(model, target, rng)})
    ids = [t["txId"] for t in txs]
    pairs = {(ids[i], ids[i + 1]) for i in range(n_risky - 1)}           # цепочка подозрительных
    while len(pairs) < min(n_edges, n * (n - 1) // 2):
        a, c = rng.sample(ids, 2)
        pairs.add((min(a, c), max(a, c)))
    rng.shuffle(txs)
    return {"period": period, "transactions": txs, "edges": sorted([list(p) for p in pairs]), "k": k}


def out_of_range_period(model, seed=12):
    """Маленький период, где у одной транзакции признаки в 1000 раз больше обычных: модуль обрезает их по
    границам обучения и помечает карточку (аналог незнакомого входа)."""
    req = synthetic_period(model, period="demo-oor", n=6, n_risky=2, n_edges=5, k=6, seed=seed,
                           first_id=FIRST_ID + 1000)
    odd = req["transactions"][0]
    odd["features"] = [round(v * 1000.0, 6) for v in odd["features"]]
    return req, odd["txId"]
