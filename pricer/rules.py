"""Правила-бейзлайны и постобработка (этап 3).

Работают на уровне УПОМИНАНИЙ: у одного упоминания несколько вариантов записи
(`800` / `800тыс` / `800тыс руб`), поэтому сначала выбираем сумму, потом форму записи.
"""
from __future__ import annotations

import pandas as pd

NONE = "NONE"


def rule_baseline(frame: pd.DataFrame, pick: str) -> dict:
    """pick='last' | 'max': берём последнюю / максимальную сумму покупателя. Если сумм нет - NONE.

    Форма записи по умолчанию: с множителем ('mag'), если он есть, иначе голое число ('num').
    """
    if pick not in ("last", "max"):
        raise ValueError(pick)
    # предпочитаем форму с множителем/словом, иначе голое число
    prefer = {"mag": 0, "w_full": 0, "comp": 0, "range": 0, "cur": 1, "w_cur": 1, "num": 2, "w_part": 3, "tail": 4}
    f = frame[frame.variant.isin(prefer)].copy()
    f["prio"] = f.variant.map(prefer).fillna(5).astype(int)
    rep = f.sort_values(["chat_id", "mention_id", "prio"], kind="stable").drop_duplicates(["chat_id", "mention_id"])
    out = {}
    for chat_id, g in rep.groupby("chat_id", sort=False):
        if pick == "last":
            row = g.sort_values("mention_id").iloc[-1]
        else:  # при равенстве значений - более позднее упоминание
            row = g.sort_values(["value", "mention_id"]).iloc[-1]
        out[chat_id] = row.text
    return out


def mention_table(frame: pd.DataFrame, proba) -> pd.DataFrame:
    """Строки-кандидаты -> по строке на упоминание: score (сумма p вариантов), value, лучшая форма записи.

    Форму записи выбираем так: среди вариантов с p >= max_p - 0.08 берём самый длинный.
    Это чинит частые промахи `3млн` vs `3млн.`, `250т.р` vs `250т.р.`, `80.000 руб` vs `80.000 руб/мес`.
    """
    f = frame[["chat_id", "mention_id", "text", "value"]].copy()
    f["p"] = proba
    f["tlen"] = f.text.str.len()
    mx = f.groupby(["chat_id", "mention_id"], sort=False)["p"].transform("max")
    near = f[f.p >= mx - 0.08]
    best = near.sort_values(["tlen", "p"]).drop_duplicates(["chat_id", "mention_id"], keep="last")[
        ["chat_id", "mention_id", "text"]
    ]
    ment = f.groupby(["chat_id", "mention_id"], sort=False).agg(score=("p", "sum"), value=("value", "first")).reset_index()
    return ment.merge(best, on=["chat_id", "mention_id"])


def decide(
    frame: pd.DataFrame,
    proba,
    thr: float,
    mode: str = "max_value",
    ment: pd.DataFrame | None = None,
    *,
    exclude_mention_ids: dict | None = None,
) -> dict:
    """Вероятности кандидатов -> ответ по диалогу (диалоги без ответа = NONE).

    1) score упоминания = сумма вероятностей его вариантов записи;
    2) оставляем упоминания со score >= thr (если таких нет - NONE);
    3) mode='max_value': из оставшихся берём наибольшую сумму (гипотеза «покупатель повышает цену»);
       mode='argmax': упоминание с наибольшим score;
    4) форма записи - вариант с наибольшей вероятностью.
    `ment` - готовая mention_table (чтобы не пересчитывать при переборе порога).
    """
    if mode not in ("max_value", "argmax"):
        raise ValueError(mode)
    if ment is None:
        ment = mention_table(frame, proba)
    if exclude_mention_ids:
        keys: list[tuple] = []
        for chat_id, mids in exclude_mention_ids.items():
            for mid in mids:
                keys.append((chat_id, mid))
        if keys:
            ex = pd.DataFrame(keys, columns=["chat_id", "mention_id"])
            ment = ment.merge(ex, on=["chat_id", "mention_id"], how="left", indicator=True)
            ment = ment[ment["_merge"] == "left_only"].drop(columns=["_merge"])
    ok = ment[ment.score >= thr]
    key = ["value", "mention_id"] if mode == "max_value" else ["score", "mention_id"]
    chosen = ok.sort_values(key).drop_duplicates("chat_id", keep="last")
    return dict(zip(chosen.chat_id, chosen.text))


def decide_by_vertical(
    frame: pd.DataFrame,
    proba,
    thr_by_vertical: dict[str, float],
    mode: str = "argmax",
    ment: pd.DataFrame | None = None,
    *,
    default_thr: float = 0.2,
) -> dict:
    """Как decide, но порог зависит от vertical диалога (E4)."""
    if mode not in ("max_value", "argmax"):
        raise ValueError(mode)
    if ment is None:
        ment = mention_table(frame, proba)
    chat_vert = frame.drop_duplicates("chat_id")[["chat_id", "vertical"]]
    m = ment.merge(chat_vert, on="chat_id", how="left")
    m["thr"] = m["vertical"].map(thr_by_vertical).fillna(default_thr).astype(float)
    ok = m[m.score >= m.thr]
    key = ["value", "mention_id"] if mode == "max_value" else ["score", "mention_id"]
    chosen = ok.sort_values(key).drop_duplicates("chat_id", keep="last")
    return dict(zip(chosen.chat_id, chosen.text))


def proba_gap12_by_chat(frame: pd.DataFrame, proba) -> dict:
    """Разрыв top1-top2 по p среди строк-кандидатов (аналог gbm_gap12 в C3)."""
    f = frame[["chat_id"]].copy()
    f["p"] = proba
    out: dict = {}
    for chat_id, g in f.groupby("chat_id", sort=False):
        s = g["p"].sort_values(ascending=False)
        out[chat_id] = float(s.iloc[0] - s.iloc[1]) if len(s) > 1 else float("inf")
    return out


def mention_score_gap12(ment: pd.DataFrame) -> dict:
    """Разрыв top1-top2 по score упоминаний (после mention_table)."""
    out: dict = {}
    for chat_id, g in ment.groupby("chat_id", sort=False):
        s = g["score"].sort_values(ascending=False)
        out[chat_id] = float(s.iloc[0] - s.iloc[1]) if len(s) > 1 else float("inf")
    return out


def apply_small_gap_rule(
    preds: dict,
    frame: pd.DataFrame,
    ment: pd.DataFrame,
    gaps_by_chat: dict,
    *,
    gap_thr: float,
    fallback: str = "none",
    min_mentions: int = 2,
) -> dict:
    """Если несколько офферов и gap мал — NONE или последнее упоминание покупателя.

    Не исключает кандидатов (в отличие от correction hard filter): только меняет ответ decide.
    """
    if fallback not in ("none", "last"):
        raise ValueError(fallback)
    n_ment = frame.groupby("chat_id", sort=False)["mention_id"].nunique().to_dict()
    last_by_chat = rule_baseline(frame, "last")
    out = dict(preds)
    for chat_id, n in n_ment.items():
        if n < min_mentions:
            continue
        gap = gaps_by_chat.get(chat_id, float("inf"))
        if gap >= gap_thr:
            continue
        if fallback == "none":
            out[chat_id] = NONE
        else:
            out[chat_id] = last_by_chat.get(chat_id, NONE)
    return out
