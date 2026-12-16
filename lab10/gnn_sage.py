"""Вариант В в ЛР 10: графовая нейросеть GraphSAGE из прототипа диссертации и протокол ее обучения.

Слои, функция потерь, оптимизатор, расписание и ранняя остановка взяты из прототипа (models/gnn_models.py,
классы GraphSAGE и FocalLoss, функция train_gnn) без подбора. Отличия записаны в comparison_plan.md до запуска:
граф без направлений, прямой проход при обучении только по шагам обучения периода, второй этап обучения
на всех шагах обучения с числом эпох из первого этапа, оценка транзакции как разность логитов.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import BatchNorm, SAGEConv

CONFIG = {
    "архитектура": "GraphSAGE прототипа: SAGEConv 165-128, 128-128, 128-64 (среднее по соседям), после каждого "
                   "BatchNorm, ReLU и dropout; линейный слой 64-2",
    "hidden": 128, "слоев": 3, "dropout": 0.3, "выходов": 2,
    "потери": {"focal gamma": 2.0, "веса классов": "n / (2 * n_класса) по размеченным транзакциям обучения"},
    "оптимизатор": {"класс": "Adam", "lr": 0.005, "weight_decay": 5e-4, "косинусное расписание T_max": 300,
                    "обрезка нормы градиента": 1.0},
    "этап 1": {"доля шагов до ранней остановки": 0.85, "терпение": 30, "эпох не больше": 300,
               "критерий": "потеря на размеченных транзакциях последних шагов обучения"},
    "этап 2": "та же сеть с тем же seed заново на всех шагах обучения; эпох столько, сколько у лучшей эпохи этапа 1",
    "граф": "ребра в обе стороны, только внутри шага, без петель и повторов (как у варианта Б)",
    "оценка": "логит класса «незаконная» минус логит класса «законная»",
    "seeds": [1, 2, 3, 4, 5], "потоков": 4, "устройство": "cpu", "детерминированные алгоритмы": True,
}


class GraphSAGE(nn.Module):
    """GraphSAGE прототипа: num_layers слоев SAGEConv, последний сужает до hidden // 2, затем линейный классификатор."""

    def __init__(self, in_channels, hidden=128, out_channels=2, num_layers=3, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(in_channels, hidden)])
        self.bns = nn.ModuleList([BatchNorm(hidden)])
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden, hidden))
            self.bns.append(BatchNorm(hidden))
        self.convs.append(SAGEConv(hidden, hidden // 2))
        self.bns.append(BatchNorm(hidden // 2))
        self.classifier = nn.Linear(hidden // 2, out_channels)
        self.num_layers = num_layers
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = x
        for i in range(self.num_layers):
            h = self.convs[i](h, edge_index)
            h = self.bns[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


class FocalLoss(nn.Module):
    """Focal loss прототипа: взвешенная кросс-энтропия, умноженная на (1 - pt) в степени gamma."""

    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


def setup(threads=CONFIG["потоков"]):
    """Одинаковые условия вычислений: фиксированное число потоков и детерминированные алгоритмы."""
    torch.set_num_threads(int(threads))
    torch.use_deterministic_algorithms(True)


def inner_split(t_end, share=CONFIG["этап 1"]["доля шагов до ранней остановки"]):
    """Последний шаг этапа 1 по правилу прототипа: steps[int(len(steps) * 0,85)]; шаги после него до t_end
    идут на раннюю остановку."""
    steps = list(range(1, int(t_end) + 1))
    if len(steps) < 2:
        raise ValueError("для ранней остановки нужно хотя бы два шага обучения")
    return steps[int(len(steps) * share)]


def subgraph_edges(adj, nodes):
    """edge_index подграфа на узлах nodes (возрастающий массив номеров) в номерах внутри подграфа."""
    nodes = np.asarray(nodes, dtype=np.int64)
    if len(nodes) and np.any(np.diff(nodes) <= 0):
        raise ValueError("номера узлов подграфа должны возрастать без повторов")
    sub = adj[nodes][:, nodes].tocoo()
    return torch.from_numpy(np.vstack([sub.row, sub.col]).astype(np.int64))


def tensors(X, y, adj, nodes):
    nodes = np.asarray(nodes, dtype=np.int64)
    x = torch.from_numpy(np.ascontiguousarray(X[nodes], dtype=np.float32))
    labels = torch.from_numpy(np.asarray(y[nodes], dtype=np.int64))
    return x, subgraph_edges(adj, nodes), labels


def class_weights(labels):
    """Веса классов прототипа n / (2 * n_класса) по размеченным транзакциям (метки 0 и 1)."""
    labels = np.asarray(labels)
    n0, n1 = int((labels == 0).sum()), int((labels == 1).sum())
    if n0 == 0 or n1 == 0:
        raise ValueError("для весов классов нужны и законные, и незаконные транзакции")
    total = n0 + n1
    return torch.tensor([total / (2 * n0), total / (2 * n1)], dtype=torch.float32)


def make_model(in_channels, seed):
    torch.manual_seed(int(seed))
    return GraphSAGE(in_channels, hidden=CONFIG["hidden"], out_channels=CONFIG["выходов"],
                     num_layers=CONFIG["слоев"], dropout=CONFIG["dropout"])


def n_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def train(model, x, edge_index, labels, epochs, weights, early=None):
    """Один этап обучения, как train_gnn прототипа.

    early: (x, edge_index, labels) шагов ранней остановки или None (тогда ровно epochs эпох).
    Возвращает модель (при ранней остановке с весами лучшей эпохи) и сведения об обучении.
    Если потеря стала NaN или бесконечностью, обучение останавливается и отмечается сбой.
    """
    opt_cfg = CONFIG["оптимизатор"]
    criterion = FocalLoss(alpha=weights, gamma=CONFIG["потери"]["focal gamma"])
    optimizer = torch.optim.Adam(model.parameters(), lr=opt_cfg["lr"], weight_decay=opt_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt_cfg["косинусное расписание T_max"])
    mask = labels >= 0
    history, stop_history = [], []
    best, best_epoch, best_state, wait, failed = float("inf"), -1, None, 0, False
    for epoch in range(int(epochs)):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x, edge_index)[mask], labels[mask])
        if not torch.isfinite(loss):
            failed = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=opt_cfg["обрезка нормы градиента"])
        optimizer.step()
        scheduler.step()
        history.append(loss.item())
        if early is None:
            continue
        xv, ev_, yv = early
        mv = yv >= 0
        model.eval()
        with torch.no_grad():
            val = criterion(model(xv, ev_)[mv], yv[mv]).item()
        stop_history.append(val)
        if not np.isfinite(val):
            failed = True
            break
        if val < best:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= CONFIG["этап 1"]["терпение"]:
                break
    if early is not None and best_state is not None:
        model.load_state_dict(best_state)
    info = {"эпох пройдено": len(history), "сбой": failed, "потеря обучения": history,
            "последняя потеря обучения": history[-1] if history else float("nan")}
    if early is not None:
        info.update({"лучшая эпоха": best_epoch + 1 if best_state is not None else 0,
                     "лучшая потеря остановки": best, "потеря остановки": stop_history})
    return model, info


def score(model, x, edge_index):
    """Оценка риска: логит незаконной минус логит законной (float64)."""
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index).double()
    return (out[:, 1] - out[:, 0]).numpy()


def fit_period(X, y, step, adj, t_end, eval_steps, seed, extra_adj=None):
    """Два этапа обучения для одного периода и одного seed и оценки транзакций периода оценки.

    X: признаки всех транзакций (float32), y: метки (-1 у транзакций без метки и у теста), step: шаг,
    adj: матрица соседства без направлений, t_end: последний шаг обучения, eval_steps: (первый, последний) шаг
    оценки. extra_adj: словарь «название: матрица соседства» для оценки на измененном графе (устойчивость).
    Метки шагов оценки в обучение не попадают: используются только узлы шагов до t_end.
    """
    if eval_steps[0] <= t_end:
        raise ValueError("шаги оценки должны идти после шагов обучения")
    setup()
    X, y, step = np.asarray(X), np.asarray(y), np.asarray(step)
    s1 = inner_split(t_end)
    n1 = np.flatnonzero(step <= s1)
    nv = np.flatnonzero((step > s1) & (step <= t_end))
    nt = np.flatnonzero(step <= t_end)
    ne = np.flatnonzero((step >= eval_steps[0]) & (step <= eval_steps[1]))
    times = {}

    t0 = time.perf_counter()
    x1, e1, y1 = tensors(X, y, adj, n1)
    early = tensors(X, y, adj, nv)
    model1 = make_model(X.shape[1], seed)
    model1, info1 = train(model1, x1, e1, y1, CONFIG["этап 1"]["эпох не больше"],
                          class_weights(y1.numpy()[y1.numpy() >= 0]), early=early)
    times["этап 1, с"] = time.perf_counter() - t0
    del model1, x1, e1, y1, early

    epochs = info1["лучшая эпоха"]
    t0 = time.perf_counter()
    xt, et, yt = tensors(X, y, adj, nt)
    model2 = make_model(X.shape[1], seed)
    if info1["сбой"] or epochs < 1:
        info2 = {"эпох пройдено": 0, "сбой": True, "потеря обучения": [], "последняя потеря обучения": float("nan")}
    else:
        model2, info2 = train(model2, xt, et, yt, epochs, class_weights(yt.numpy()[yt.numpy() >= 0]))
    times["этап 2, с"] = time.perf_counter() - t0
    del xt, et, yt

    t0 = time.perf_counter()
    xe = torch.from_numpy(np.ascontiguousarray(X[ne], dtype=np.float32))
    scores = score(model2, xe, subgraph_edges(adj, ne))
    times["оценка периода, с"] = time.perf_counter() - t0
    extra = {name: score(model2, xe, subgraph_edges(a, ne)) for name, a in (extra_adj or {}).items()}
    failed = bool(info1["сбой"] or info2["сбой"] or not np.isfinite(scores).all())
    return {"узлы оценки": ne, "оценки": scores, "оценки на измененном графе": extra, "модель": model2,
            "последний шаг этапа 1": s1, "этап 1": info1, "этап 2": info2, "время": times, "сбой": failed,
            "узлов: этап 1": len(n1), "узлов: остановка": len(nv), "узлов: этап 2": len(nt)}
