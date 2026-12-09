# Карточки для разметки: окружение транзакции в графе и таблица фактов. Метка самой транзакции не показывается.
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a6a6a6"
INK, INK2 = "#191919", "#666666"
NODE_COLOR = {1: ORANGE, 0: BLUE, -1: GRAY}
LABEL_ORDER = {1: 0, 0: 1, -1: 2}
MAX_SIDE = 8


def directed_lists(n, src, dst):
    order_out = np.argsort(src, kind="stable")
    order_in = np.argsort(dst, kind="stable")
    out_ptr = np.searchsorted(src[order_out], np.arange(n + 1))
    in_ptr = np.searchsorted(dst[order_in], np.arange(n + 1))
    return {"out_nb": dst[order_out], "out_ptr": out_ptr, "in_nb": src[order_in], "in_ptr": in_ptr}


def side(lists, i, kind, y, txid):
    nb = lists[f"{kind}_nb"][lists[f"{kind}_ptr"][i]:lists[f"{kind}_ptr"][i + 1]]
    return sorted(nb.tolist(), key=lambda j: (LABEL_ORDER[int(y[j])], int(txid[j])))


def draw_card(path, title, i, lists, y, txid):
    # Карточка рисуется со стандартными настройками matplotlib, чтобы не зависеть от стиля остальных рисунков
    with plt.style.context("default"):
        return _draw_card(path, title, i, lists, y, txid)


def _draw_card(path, title, i, lists, y, txid):
    inn, out = side(lists, i, "in", y, txid), side(lists, i, "out", y, txid)
    shown_in, shown_out = inn[:MAX_SIDE], out[:MAX_SIDE]
    fig = plt.figure(figsize=(8.6, 4.6))
    ax = fig.add_axes([0.0, 0.07, 0.56, 0.84])
    at = fig.add_axes([0.58, 0.0, 0.42, 1.0])
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    at.axis("off")

    def place(nodes, left):
        k = len(nodes)
        if k == 0:
            return []
        span = min(150, 25 * (k - 1))
        angles = np.linspace(-span / 2, span / 2, k) if k > 1 else np.array([0.0])
        angles = np.deg2rad(180 - angles if left else angles)
        return [(np.cos(a), np.sin(a)) for a in angles]

    for nodes, left in [(shown_in, True), (shown_out, False)]:
        for j, (x0, y0) in zip(nodes, place(nodes, left)):
            start, end = ((x0, y0), (0, 0)) if left else ((0, 0), (x0, y0))
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color="#8a8a8a",
                                         linewidth=1.3, shrinkA=9, shrinkB=9, zorder=1))
            ax.scatter([x0], [y0], s=150, color=NODE_COLOR[int(y[j])], edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter([0], [0], s=520, color="white", edgecolor=INK, linewidth=2.2, zorder=4)
    ax.text(0, 0, "?", ha="center", va="center", fontsize=12, color=INK, zorder=5)
    ax.text(-1.0, -1.12, "входящие", ha="center", color=INK2, fontsize=9)
    ax.text(1.0, -1.12, "исходящие", ha="center", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=4)

    ill = sum(int(y[j]) == 1 for j in inn + out)
    lic = sum(int(y[j]) == 0 for j in inn + out)
    unk = len(inn) + len(out) - ill - lic
    lines = [("Связей всего", str(len(inn) + len(out))), ("", ""),
             ("Соседи с подтвержденной меткой:", ""), ("  незаконных", str(ill)), ("  законных", str(lic)),
             ("Соседи без метки", str(unk)), ("", "")]
    hidden_in, hidden_out = inn[MAX_SIDE:], out[MAX_SIDE:]
    if hidden_in or hidden_out:
        def describe(nodes):
            parts = [f"{name} {sum(int(y[j]) == lab for j in nodes)}" for name, lab in
                     [("незак.", 1), ("закон.", 0), ("без метки", -1)] if sum(int(y[j]) == lab for j in nodes)]
            return f"{len(nodes)}" + (f" ({', '.join(parts)})" if parts else "")
        lines += [("Не показаны на рисунке:", ""), ("  входящие", describe(hidden_in)), ("  исходящие", describe(hidden_out))]
    else:
        lines += [("На рисунке показаны все связи", "")]
    yy = 0.9
    for left_text, right_text in lines:
        at.text(0.02, yy, left_text, fontsize=10.5, color=INK, va="top", transform=at.transAxes)
        at.text(0.92, yy, right_text, fontsize=10.5, color=INK, va="top", ha="right", transform=at.transAxes)
        yy -= 0.066
    handles = [Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=c, markeredgecolor=e, label=t)
               for c, e, t in [(ORANGE, ORANGE, "незаконная"), (BLUE, BLUE, "законная"), (GRAY, GRAY, "без метки"),
                               ("white", INK, "проверяемая, метка скрыта")]]
    at.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.02), frameon=False, fontsize=9, labelcolor=INK2)
    fig.savefig(path, dpi=110, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return {"ill": ill, "lic": lic, "unk": unk, "indeg": len(inn), "outdeg": len(out)}
