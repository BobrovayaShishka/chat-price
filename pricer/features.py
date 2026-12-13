"""Признаки кандидатов (вход этапа 2).

Одна строка = один кандидат-вариант записи. Блоки:
  * dense  - числа/флаги (позиция, ранг, сравнение с продавцом, отрицания/отзывы)
  * ctx    - TF-IDF-документ из токенов вокруг суммы
  * bert_text - строка «контекст [SEP] кандидат» для RuBERT

Метка: text == target (дословно). Для target == NONE все кандидаты отрицательные.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from .extract import Candidate, extract_candidates, extract_from_text

TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[а-яёa-z]+|[?!₽$€%+]", re.IGNORECASE)
VERTICALS = ["Goods", "Realty", "Services", "Transport"]
VARIANTS = [
    "num", "mag", "cur", "num.", "mag.", "cur.",
    "w_part", "w_full", "w_cur", "w_part.", "w_full.", "w_cur.",
    "comp", "comp.", "range", "tail",
]
KINDS = ["digit", "word", "comp", "range"]

# отрицание / отзыв предложения в окне вокруг кандидата
NEGATION_RE = re.compile(
    r"\b(не|нет|неа|нельзя|нельзя|никто|ничего|нисколько|отказ\w*|отмен\w*|передумал\w*|"
    r"передумала|забей|забудьте|мимо|дорого|дороговато|жестко|жёстко|много|не\s+буду|"
    r"не\s+возьму|не\s+куплю|не\s+могу|не\s+подход\w*|не\s+интерес\w*|не\s+актуал\w*|"
    r"снял\w*\s+предложен\w*|забрал\w*\s+слов\w*|ошиб\w*|неверно|неправильно)\b",
    re.IGNORECASE,
)
# явные маркеры приемлемой цены
ACCEPT_RE = re.compile(
    r"\b(заберу|готов\w*|возьму|куплю|могу|договоримся|устраивает|ок|окей|давай\w*|"
    r"согласен|согласна|беру|предложу|предлагаю|максимум|бюджет|итог\w*|финал\w*|край)\b",
    re.IGNORECASE,
)
CORRECT_RE = re.compile(r"\b(ошиб\w*|имел\w*\s+в\s+виду|исправ\w*|точн\w*)\b", re.I)
RATE_TAIL_RE = re.compile(r"(/мес|в\s+месяц|за\s+квадрат|за\s+сутки|/час|/кг|/м2|/м²)", re.I)
# явный потолок / максимум около суммы
EXPLICIT_MAX_RE = re.compile(
    r"(?:"
    r"\b(?:мой\s+)?(?:максимум|макс\.?|потолок|край|лимит)\b|"
    r"\bне\s+(?:больше|более|выше)\b|"
    r"\bне\s+могу\s+больше\b"
    r")",
    re.IGNORECASE,
)
BUDGET_RE = re.compile(r"\b(?:бюджет|в\s+пределах\s+бюджета|укладыва\w*\s+в)\b", re.IGNORECASE)
# Soft Offer Recovery: мягкие обозначения приемлемой цены
BUDGET_PHRASE_RE = re.compile(
    r"\b(?:"
    r"бюджет|бюджетом|бюджета|"
    r"располагаю|располагаем|"
    r"рассчитывал\w*|рассчитываем|"
    r"укладыва\w*\s+в|в\s+пределах\s+бюджета"
    r")\b",
    re.IGNORECASE,
)
APPROX_BUDGET_RE = re.compile(
    r"(?:"
    r"\bв\s+районе\b|\bоколо\b|\bпримерно\b|\bпорядка\b|\bгде[- ]то\b|"
    r"\bблиз\w*\s+к\b|\bближе\s+к\b|"
    r"\+\-|±|~\s*\d"
    r")",
    re.IGNORECASE,
)
SOFT_OFFER_RE = re.compile(
    r"\b(?:"
    r"думал\w*|думаю|думали|"
    r"интересно|интересн\w*|"
    r"рассмотр\w*|рассматриваю|"
    r"могу\s+отдать|готов\s+отдать|"
    r"хотел\s+бы|хотелось\s+бы"
    r")\b",
    re.IGNORECASE,
)
# вопросительная оферта: узкие шаблоны («за N сможете?», «N устроит?»)
QUESTION_OFFER_RE = re.compile(
    r"(?:"
    r"\bза\b.{0,24}\b(?:сможете|сможешь|отдадите|отдашь|возьм[её]те|возьм[её]шь|"
    r"устрои\w*|подойд[её]т|можно|готовы)\b.{0,8}\?|"
    r"\b(?:сможете|сможешь|отдадите|отдашь|устроит|подойдёт|подойдет)\b\s*\?|"
    r"(?:ха\s+)?(?:сутки|день|/сут)\s*\?"
    r")",
    re.IGNORECASE,
)
PRICE_UNIT_RE = re.compile(
    r"(?:"
    r"\b(?:руб(?:л\w*)?|р\.|₽|тыс\w*|т\.?\s*р\.?|тр\b|\bк\b|млн|мил|лям)\b|"
    r"/мес|/час|/сут|в\s+сутки|за\s+сутки|ха\s+сутки"
    r")",
    re.IGNORECASE,
)
DIM_NXM_RE = re.compile(r"\d+\s*[xх×]\s*\d+", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
AGE_RE = re.compile(r"\b\d{1,2}\s*(?:лет|года|год)\b", re.IGNORECASE)
# Модель/артикул: латиница у числа (ALEKS 390, iPhone12), не «слово 50»
MODEL_ARTICLE_RE = re.compile(
    r"(?:"
    r"[A-Za-z]{2,}\s*\d{2,}|"
    r"\d{2,}\s*[A-Za-z]{2,}|"
    r"[A-Za-z]{2,}\d{2,}|\d{2,}[A-Za-z]{2,}"
    r")"
)
COMPETITOR_RE = re.compile(
    r"\b(?:фирма|компани\w*|конкурент\w*|у\s+них|сказала|сказали|оценивают|"
    r"предлагают|прайс|по\s+рынку)\b",
    re.IGNORECASE,
)
FORM_FIELD_RE = re.compile(
    r"(?:"
    r"Вот подробности|Что сделать:|Сколько комнат:|Какая уборка|"
    r"Где сделать|·\s*\d+\s*·|\d+\s*м²"
    r")",
    re.IGNORECASE,
)


def hard_neg_flags(msg: str, win: str, left_win: str, c: Candidate) -> dict[str, int]:
    """Признаки hard-negative чисел (сигнал для GBM, не жёсткий фильтр)."""
    right = msg[c.end : c.end + 30]
    around = f"{left_win}{c.text}{right}"
    n_dig = len(re.sub(r"\D", "", c.text))
    is_dim_nxm = int(bool(DIM_NXM_RE.search(win) or DIM_NXM_RE.search(around)))
    year_m = YEAR_RE.search(win) or YEAR_RE.fullmatch(c.text.strip())
    is_year_like = int(
        bool(YEAR_RE.fullmatch(c.text.strip()))
        or (year_m is not None and 1900 <= c.value <= 2100 and n_dig == 4)
        or (1900 <= c.value <= 2100 and n_dig == 4 and not c.mag_kind and not c.cur_kind)
    )
    is_age_like = int(bool(AGE_RE.search(win) or AGE_RE.search(around)))
    is_model_or_article = int(
        bool(MODEL_ARTICLE_RE.search(around) or MODEL_ARTICLE_RE.search(c.text))
        and not bool(PRICE_UNIT_RE.search(win))
        and not c.mag_kind
        and not c.cur_kind
        and not bool(re.search(r"\bза\b", left_win, re.I))
    )
    is_competitor_quote = int(bool(COMPETITOR_RE.search(msg)))
    is_form_field_value = int(bool(FORM_FIELD_RE.search(msg)))
    return {
        "is_dim_nxm": is_dim_nxm,
        "is_year_like": is_year_like,
        "is_age_like": is_age_like,
        "is_model_or_article": is_model_or_article,
        "is_competitor_quote": is_competitor_quote,
        "is_form_field_value": is_form_field_value,
    }


# отказ продавца (на уровне реплики)
SELLER_REFUSE_RE = re.compile(
    r"(?:"
    r"^\s*(?:нет|неа|не)\s*[,!.]?$|"
    r"\b(?:не\s+могу|не\s+отдам|не\s+прода\w*|не\s+соглас\w*|ниже\s+не\s+могу|"
    r"меньше\s+не\s+(?:могу|отдам)|дорого|мало|мимо|отказ\w*|"
    r"минимал\w*|ниже\s+не\s+опущ\w*)\b"
    r")",
    re.IGNORECASE,
)
HAS_NUMBER_RE = re.compile(r"\d")
SEP = " [SEP] "


def _soft_ctx_suffix(soft: dict[str, int], c: Candidate, is_services: int, is_single: int) -> str:
    """Доп. TF-IDF токены Soft Offer — чтобы LR тоже видел сигнал."""
    toks: list[str] = []
    if soft["is_budget_phrase"]:
        toks.append("FEAT_BUDGET_PHRASE")
    if soft["is_approximate_budget"]:
        toks.append("FEAT_APPROX_BUDGET")
    if soft["is_soft_offer"]:
        toks.append("FEAT_SOFT_OFFER")
    if soft["is_question_offer"]:
        toks.append("FEAT_QUESTION_OFFER")
    if soft["is_maximum_statement"]:
        toks.append("FEAT_MAX_STATEMENT")
    if soft["has_explicit_price_context"]:
        toks.append("FEAT_PRICE_CTX")
    if c.range_upper:
        toks.append("FEAT_RANGE_UPPER")
    if is_single:
        toks.append("FEAT_SINGLE_PRICE")
    if is_services and soft["is_soft_offer"]:
        toks.append("FEAT_SVC_SOFT")
    if is_services and soft["is_question_offer"]:
        toks.append("FEAT_SVC_QOFFER")
    if is_services and c.range_upper:
        toks.append("FEAT_SVC_RANGE_UP")
    if is_services and is_single:
        toks.append("FEAT_SVC_SINGLE")
    return (" " + " ".join(toks)) if toks else ""


def soft_offer_flags(msg: str, win: str, left_win: str, c: Candidate) -> dict[str, int]:
    """Флаги Soft Offer Recovery вокруг одного кандидата."""
    is_budget_phrase = int(bool(BUDGET_PHRASE_RE.search(win) or BUDGET_PHRASE_RE.search(msg)))
    is_approximate_budget = int(bool(APPROX_BUDGET_RE.search(win) or APPROX_BUDGET_RE.search(left_win)))
    has_explicit_price_context = int(
        bool(
            c.mag_kind
            or c.cur_kind
            or RATE_TAIL_RE.search(c.text)
            or PRICE_UNIT_RE.search(win)
            or PRICE_UNIT_RE.search(c.text)
        )
    )
    soft_lex = bool(SOFT_OFFER_RE.search(win) or SOFT_OFFER_RE.search(msg))
    # «интересно?» само по себе слабо: нужна цена/единица/приближение/«за»
    is_soft_offer = int(
        soft_lex
        and (
            has_explicit_price_context
            or is_approximate_budget
            or is_budget_phrase
            or bool(re.search(r"\bза\b", left_win, re.I))
            or bool(c.in_range)
        )
    )
    is_maximum_statement = int(bool(EXPLICIT_MAX_RE.search(win) or EXPLICIT_MAX_RE.search(left_win)))
    # Узко: явный question-offer шаблон ИЛИ (бюджет/approx/soft + «?» у этой суммы)
    q_cue = bool(QUESTION_OFFER_RE.search(msg))
    local_q = "?" in win or "?" in msg[c.end : min(len(msg), c.end + 12)]
    is_question_offer = int(
        local_q
        and (
            q_cue
            or (
                (is_budget_phrase or is_approximate_budget or is_soft_offer or is_maximum_statement)
                and (has_explicit_price_context or bool(re.search(r"\bза\b", left_win, re.I)))
            )
            or (
                bool(re.search(r"\bза\b", left_win, re.I))
                and has_explicit_price_context
                and bool(re.search(r"(?:сможете|отдадите|устроит|можно)\b", msg[c.end : c.end + 40], re.I))
            )
        )
    )
    has_negated_offer = int(
        bool(NEGATION_RE.search(left_win) or NEGATION_RE.search(win[: max(0, c.end - c.start) + 25]))
    )
    return {
        "is_budget_phrase": is_budget_phrase,
        "is_approximate_budget": is_approximate_budget,
        "is_soft_offer": is_soft_offer,
        "is_question_offer": is_question_offer,
        "is_maximum_statement": is_maximum_statement,
        "has_explicit_price_context": has_explicit_price_context,
        "has_negated_offer": has_negated_offer,
    }


def tokens(s: str) -> list[str]:
    out = []
    for t in TOKEN_RE.findall(s.lower()):
        out.append("<n>" if t[0].isdigit() else t)
    return out


def _seller_values(dialog: list[dict]) -> list[tuple[int, float]]:
    vals = []
    for mi, m in enumerate(dialog):
        if m["side"]:
            vals += [(mi, f["value"]) for f in extract_from_text(m["text"]) if f["value"] > 0]
    return vals


def _window(msg: str, start: int, end: int, left: int = 40, right: int = 40) -> str:
    return msg[max(0, start - left):end + right]


def _ctx_doc(c: Candidate, dialog: list[dict], retracted: bool, accepted: bool) -> str:
    msg = dialog[c.message_id]["text"]
    left = tokens(msg[max(0, c.start - 80):c.start])
    right = tokens(msg[c.end:c.end + 80])
    toks: list[str] = [f"KIND_{c.kind}", f"VAR_{c.variant.split('.')[0]}"]
    if retracted:
        toks.append("FEAT_RETRACT")
    if accepted:
        toks.append("FEAT_ACCEPT")
    for i, t in enumerate(reversed(left[-3:]), 1):
        toks.append(f"L{i}_{t}")
    if len(left) >= 2:
        toks.append(f"LL_{left[-2]}_{left[-1]}")
    toks += [f"Lb_{t}" for t in left[-8:]]
    for i, t in enumerate(right[:3], 1):
        toks.append(f"R{i}_{t}")
    if len(right) >= 2:
        toks.append(f"RR_{right[0]}_{right[1]}")
    toks += [f"Rb_{t}" for t in right[:8]]
    if not left:
        toks.append("L_START")
    if not right:
        toks.append("R_END")
    toks += [f"M_{t}" for t in tokens(msg)[:40]]
    for off, tag in ((-1, "P"), (1, "N")):
        j = c.message_id + off
        if 0 <= j < len(dialog):
            who = "S" if dialog[j]["side"] else "B"
            toks.append(f"{tag}{who}_exists")
            toks += [f"{tag}{who}_{t}" for t in tokens(dialog[j]["text"])[:25]]
            if extract_from_text(dialog[j]["text"]):
                toks.append(f"{tag}{who}_HASNUM")
            if NEGATION_RE.search(dialog[j]["text"]):
                toks.append(f"{tag}{who}_NEG")
        else:
            toks.append(f"{tag}_none")
    return " ".join(toks)


def _bert_text(c: Candidate, dialog: list[dict], vertical: str) -> str:
    """Контекст диалога + [SEP] + кандидат. Короткие соседние реплики, сумма выделена маркерами."""
    msg = dialog[c.message_id]["text"]
    marked = msg[:c.start] + " «" + c.text + "» " + msg[c.end:]
    parts = [f"vertical={vertical}"]
    for j in range(max(0, c.message_id - 2), min(len(dialog), c.message_id + 2)):
        who = "продавец" if dialog[j]["side"] else "покупатель"
        body = marked if j == c.message_id else dialog[j]["text"]
        parts.append(f"{who}: {body}")
    ctx = " | ".join(parts)
    # ограничим длину слева, чтобы кандидат не обрезался токенизатором
    if len(ctx) > 450:
        ctx = ctx[-450:]
    return ctx + SEP + c.text


def _resolve_soft_offer(soft_offer: bool | str, vertical: str) -> bool:
    """soft_offer: True/False/'services' — для E4 soft только на Services."""
    if isinstance(soft_offer, str):
        mode = soft_offer.lower()
        if mode in ("1", "true", "all", "on"):
            return True
        if mode in ("0", "false", "off", "none"):
            return False
        if mode == "services":
            return vertical == "Services"
        raise ValueError(f"unknown soft_offer mode: {soft_offer!r}")
    return bool(soft_offer)


def dialog_frame(
    dialog: list[dict],
    chat_id,
    vertical: str,
    target: str | None,
    *,
    soft_offer: bool | str = False,
) -> list[dict]:
    soft_offer = _resolve_soft_offer(soft_offer, vertical)
    cands = extract_candidates(dialog, chat_id)
    if not cands:
        return []
    n_msgs = len(dialog)
    buyer_idx = [i for i, m in enumerate(dialog) if not m["side"]]
    seller_idx = [i for i, m in enumerate(dialog) if m["side"]]
    seller_vals = _seller_values(dialog)

    mentions: dict[int, Candidate] = {}
    for c in cands:
        mentions.setdefault(c.mention_id, c)
    n_ment = len(mentions)
    values = [m.value for m in mentions.values()]
    raws = [m.raw_value for m in mentions.values()]
    max_val, max_raw = max(values), max(raws)
    first_val = values[0]
    rank_val = {mid: 1 + sum(v > m.value for v in values) for mid, m in mentions.items()}

    # предыдущие предложения покупателя (по упоминаниям)
    ment_list = sorted(mentions.items())
    ment_order = {mid: i for i, (mid, _) in enumerate(ment_list)}
    maxlen_by_ment = {}
    for c in cands:
        maxlen_by_ment[c.mention_id] = max(maxlen_by_ment.get(c.mention_id, 0), len(c.text))

    # --- признаки диалога (общие для всех кандидатов чата) ---
    n_buyer_msgs = len(buyer_idx)
    buyer_msg_share = n_buyer_msgs / max(n_msgs, 1)
    n_msgs_with_numbers = sum(1 for m in dialog if HAS_NUMBER_RE.search(m["text"] or ""))
    n_money_candidates = len(cands)
    n_seller_offers = len(seller_vals)
    n_seller_refusals = sum(
        1 for i in seller_idx if SELLER_REFUSE_RE.search((dialog[i]["text"] or "").strip())
    )
    dialog_len_chars = sum(len(m["text"] or "") for m in dialog)
    ment_msg_ids = [m.message_id for _, m in ment_list]
    first_price_msg_rel = ment_msg_ids[0] / max(n_msgs - 1, 1)
    last_price_msg_rel = ment_msg_ids[-1] / max(n_msgs - 1, 1)
    first_price_pos = ment_msg_ids[0]
    last_price_pos = ment_msg_ids[-1]
    # динамика торга покупателя на уровне диалога
    ment_vals = [m.value for _, m in ment_list]
    n_buyer_raises = sum(
        1 for i in range(1, len(ment_vals)) if ment_vals[i] > ment_vals[i - 1] + 1e-6
    )
    n_buyer_lowers = sum(
        1 for i in range(1, len(ment_vals)) if ment_vals[i] < ment_vals[i - 1] - 1e-6
    )

    rows = []
    for c in cands:
        msg = dialog[c.message_id]["text"]
        win = _window(msg, c.start, c.end)
        left_win = msg[max(0, c.start - 40):c.start]
        retracted = bool(NEGATION_RE.search(win))
        accepted = bool(ACCEPT_RE.search(win))
        soft = soft_offer_flags(msg, win, left_win, c)
        hard = hard_neg_flags(msg, win, left_win, c)
        if not soft_offer:
            soft = {k: 0 for k in soft}
        is_explicit_maximum = int(
            bool(EXPLICIT_MAX_RE.search(win))
            or (soft_offer and soft["is_maximum_statement"])
        )
        is_budget = int(bool(BUDGET_RE.search(win)) or (soft_offer and soft["is_budget_phrase"]))
        # отрицание ближе к сумме (левый контекст + короткое окно)
        has_negation = int(
            bool(NEGATION_RE.search(left_win) or NEGATION_RE.search(win[: max(0, c.end - c.start) + 25]))
        )
        soft_price_signal = soft_offer and (
            soft["is_budget_phrase"]
            or soft["is_approximate_budget"]
            or soft["is_soft_offer"]
            or soft["is_question_offer"]
            or soft["is_maximum_statement"]
            or (int(c.range_upper) and soft["is_question_offer"])
        )
        # Soft Offer: "?" не штрафует вопросительную/бюджетную оферту
        question = "?" in msg and not accepted and not soft_price_signal
        neg_wo_acc = int(retracted and not accepted)
        acc_not_neg = int(accepted and not retracted)
        is_single_price_candidate = int(n_ment == 1) if soft_offer else 0
        is_services = int(vertical == "Services")
        # отрицание в следующем сообщении покупателя про это же предложение
        later_buyer = [dialog[j]["text"] for j in range(c.message_id + 1, n_msgs) if not dialog[j]["side"]]
        retract_next = any(NEGATION_RE.search(t[:160] if t else "") for t in later_buyer)
        later_accept = any(ACCEPT_RE.search(t[:200] if t else "") for t in later_buyer)
        later_correct = any(CORRECT_RE.search(t[:200] if t else "") for t in later_buyer)
        # более поздняя сумма покупателя (часто исправление «ошибся, хотел 850»)
        later_vals = [m.value for mid, m in ment_list if mid > c.mention_id]
        has_later_buyer_price = int(bool(later_vals))
        replaced_by_later = int(bool(later_vals) and abs(later_vals[-1] - c.value) > 1e-6)
        superseded = int(
            bool(later_vals)
            and (replaced_by_later or retract_next or retracted)
            and (later_accept or later_correct)
        )

        prev_sel = [v for mi, v in seller_vals if mi < c.message_id]
        next_sel = [v for mi, v in seller_vals if mi > c.message_id]
        last_seller = prev_sel[-1] if prev_sel else float("nan")
        first_seller = seller_vals[0][1] if seller_vals else float("nan")
        same_as_seller = any(abs(v - c.value) < 1e-6 for _, v in seller_vals)
        same_as_seller_raw = any(abs(v - c.raw_value) < 1e-6 for _, v in seller_vals)
        # ближайшая цена продавца (по лог-шкале)
        if seller_vals:
            closest = min(seller_vals, key=lambda sv: abs(math.log10(max(sv[1], 1e-3)) - math.log10(max(c.value, 1e-3))))[1]
        else:
            closest = float("nan")

        prev_buyer_vals = [m.value for mid, m in ment_list if mid < c.mention_id]
        last_buyer = prev_buyer_vals[-1] if prev_buyer_vals else float("nan")
        raised = int(bool(prev_buyer_vals) and c.value > last_buyer + 1e-6)
        lowered = int(bool(prev_buyer_vals) and c.value < last_buyer - 1e-6)
        price_change = (c.value - last_buyer) if prev_buyer_vals else float("nan")
        log_prev_buyer = math.log10(max(last_buyer, 1e-3)) if prev_buyer_vals else float("nan")
        price_change_log = (
            math.log10(max(c.value, 1e-3)) - log_prev_buyer if prev_buyer_vals else float("nan")
        )

        def ratio(a, b):
            return a / b if b and b == b and b != 0 else float("nan")

        is_last_buyer_price = int(c.mention_id == ment_list[-1][0])
        is_max_buyer_price = int(abs(c.value - max_val) < 1e-6)
        buyer_price_count = n_ment
        price_rank = rank_val[c.mention_id]

        row = dict(
            chat_id=chat_id, vertical=vertical, mention_id=c.mention_id, text=c.text, variant=c.variant,
            value=c.value, kind=c.kind,
            label=int(target is not None and target != "NONE" and c.text == target),
            mag_kind=c.mag_kind, cur_kind=c.cur_kind,
            in_range=int(c.in_range), range_upper=int(c.range_upper), covered=int(c.covered),
            glued_before=int(c.glued_before), glued_after=int(c.glued_after),
            has_decimal=int(bool(re.search(r"[.,]\d{1,2}$", c.num_text))),
            has_sep=int(bool(re.search(r"\d[ .,\u00a0]\d{3}", c.num_text))),
            n_digits=len(re.sub(r"\D", "", c.num_text)),
            text_len=len(c.text), is_word=int(c.kind == "word"), is_comp=int(c.kind == "comp"),
            log_value=math.log10(max(c.value, 1e-3)), log_raw=math.log10(max(c.raw_value, 1e-3)),
            n_msgs=n_msgs, n_buyer_msgs=n_buyer_msgs, msg_id=c.message_id,
            msg_rel=c.message_id / max(n_msgs - 1, 1),
            buyer_msg_rank=buyer_idx.index(c.message_id),
            buyer_msg_from_end=len(buyer_idx) - 1 - buyer_idx.index(c.message_id),
            msg_len=len(msg), rel_start=c.start / max(len(msg), 1),
            only_number=int(msg.strip().strip(".,!? ") == c.text.strip(".,!? ")),
            n_mentions=n_ment, mention_from_end=n_ment - 1 - ment_order[c.mention_id],
            is_first=int(ment_order[c.mention_id] == 0), is_last=is_last_buyer_price,
            is_max_value=is_max_buyer_price, is_max_raw=int(abs(c.raw_value - max_raw) < 1e-6),
            rank_value=price_rank,
            ratio_to_max=ratio(c.value, max_val), ratio_to_first=ratio(c.value, first_val),
            n_seller_nums=n_seller_offers,
            same_as_seller=int(same_as_seller), same_as_seller_raw=int(same_as_seller_raw),
            has_prev_seller=int(bool(prev_sel)), has_next_seller=int(bool(next_sel)),
            ratio_to_prev_seller=ratio(c.value, last_seller),
            ratio_to_prev_seller_raw=ratio(c.raw_value, last_seller),
            ratio_to_first_seller=ratio(c.value, first_seller),
            ratio_to_closest_seller=ratio(c.value, closest),
            below_last_seller=int(bool(prev_sel) and c.value < last_seller - 1e-6),
            above_last_seller=int(bool(prev_sel) and c.value > last_seller + 1e-6),
            near_last_seller=int(bool(prev_sel) and last_seller == last_seller and last_seller > 0
                                 and 0.85 <= c.value / last_seller <= 1.05),
            n_same_value=sum(abs(m.value - c.value) < 1e-6 for m in mentions.values()),
            # торг покупателя (история)
            has_prev_buyer=int(bool(prev_buyer_vals)),
            ratio_to_prev_buyer=ratio(c.value, last_buyer),
            raised_offer=raised, lowered_offer=lowered,
            is_last_buyer_price=is_last_buyer_price,
            is_max_buyer_price=is_max_buyer_price,
            buyer_price_count=buyer_price_count,
            prev_buyer_price=log_prev_buyer,
            price_change=price_change,
            price_change_log=price_change_log,
            price_rank=price_rank,
            is_explicit_maximum=is_explicit_maximum,
            is_budget=is_budget,
            has_negation=has_negation,
            # Soft Offer Recovery
            is_budget_phrase=soft["is_budget_phrase"],
            is_approximate_budget=soft["is_approximate_budget"],
            is_soft_offer=soft["is_soft_offer"],
            is_question_offer=soft["is_question_offer"],
            is_maximum_statement=soft["is_maximum_statement"],
            has_explicit_price_context=soft["has_explicit_price_context"],
            has_negated_offer=soft["has_negated_offer"] if soft_offer else has_negation,
            is_single_price_candidate=is_single_price_candidate,
            services_soft_offer=is_services * soft["is_soft_offer"] if soft_offer else 0,
            services_question_offer=is_services * soft["is_question_offer"] if soft_offer else 0,
            services_range_upper=is_services * int(c.range_upper) if soft_offer else 0,
            services_single_price_candidate=is_services * is_single_price_candidate if soft_offer else 0,
            # Hard negatives (E6) — всегда считаем, GBM учится на них
            is_dim_nxm=hard["is_dim_nxm"],
            is_year_like=hard["is_year_like"],
            is_age_like=hard["is_age_like"],
            is_model_or_article=hard["is_model_or_article"],
            is_competitor_quote=hard["is_competitor_quote"],
            is_form_field_value=hard["is_form_field_value"],
            is_seller_price_unaccepted=int(
                bool(same_as_seller) and (has_negation or ("?" in msg and not accepted))
            ),
            # признаки диалога
            buyer_msg_share=buyer_msg_share,
            n_msgs_with_numbers=n_msgs_with_numbers,
            n_money_candidates=n_money_candidates,
            n_seller_offers=n_seller_offers,
            n_seller_refusals=n_seller_refusals,
            dialog_len_chars=dialog_len_chars,
            first_price_msg_rel=first_price_msg_rel,
            last_price_msg_rel=last_price_msg_rel,
            first_price_pos=first_price_pos,
            last_price_pos=last_price_pos,
            n_buyer_raises=n_buyer_raises,
            n_buyer_lowers=n_buyer_lowers,
            # отзыв / отрицание
            retracted=int(retracted), retract_next=int(retract_next), accepted=int(accepted),
            question_without_accept=int(question),
            neg_without_accept=neg_wo_acc, accept_not_neg=acc_not_neg,
            later_accept=int(later_accept), later_correct=int(later_correct),
            superseded_by_later=superseded,
            has_later_buyer_price=has_later_buyer_price, replaced_by_later=replaced_by_later,
            has_rate_tail=int(bool(RATE_TAIL_RE.search(c.text))),
            ends_with_period=int(c.text.endswith(".")),
            is_longest_variant=int(len(c.text) == maxlen_by_ment[c.mention_id]),
            n_range_part=int(c.in_range and not c.range_upper),
            ctx=(
                _ctx_doc(c, dialog, retracted, accepted)
                + (
                    _soft_ctx_suffix(soft, c, is_services, is_single_price_candidate)
                    if soft_offer
                    else ""
                )
            ),
            bert_text=_bert_text(c, dialog, vertical),
        )
        rows.append(row)
    return rows


def build_frame(df: pd.DataFrame, *, soft_offer: bool | str = False) -> pd.DataFrame:
    has_t = "target" in df.columns
    rows: list[dict] = []
    for r in df.itertuples():
        rows += dialog_frame(
            r.dialog, r.chat_id, r.vertical, r.target if has_t else None, soft_offer=soft_offer
        )
    return pd.DataFrame(rows)


SOFT_OFFER_DENSE = [
    "is_budget_phrase", "is_approximate_budget", "is_soft_offer", "is_question_offer",
    "is_maximum_statement", "has_explicit_price_context", "has_negated_offer",
    "is_single_price_candidate",
    "services_soft_offer", "services_question_offer", "services_range_upper",
    "services_single_price_candidate",
]

HARD_NEG_DENSE = [
    "is_dim_nxm", "is_year_like", "is_age_like", "is_model_or_article",
    "is_competitor_quote", "is_form_field_value", "is_seller_price_unaccepted",
]

DENSE_NUM = [
    "log_value", "log_raw", "n_digits", "text_len", "has_decimal", "has_sep",
    "in_range", "range_upper", "covered", "glued_before", "glued_after",
    "is_word", "is_comp",
    "n_msgs", "n_buyer_msgs", "msg_id", "msg_rel", "buyer_msg_rank", "buyer_msg_from_end",
    "msg_len", "rel_start", "only_number", "n_mentions", "mention_from_end", "is_first", "is_last",
    "is_max_value", "is_max_raw", "rank_value", "ratio_to_max", "ratio_to_first",
    "n_seller_nums", "same_as_seller", "same_as_seller_raw",
    "has_prev_seller", "has_next_seller",
    "ratio_to_prev_seller", "ratio_to_prev_seller_raw", "ratio_to_first_seller", "ratio_to_closest_seller",
    "below_last_seller", "above_last_seller", "near_last_seller",
    "n_same_value", "has_prev_buyer", "ratio_to_prev_buyer", "raised_offer", "lowered_offer",
    # история торга
    "is_last_buyer_price", "is_max_buyer_price", "buyer_price_count",
    "prev_buyer_price", "price_change", "price_change_log", "price_rank",
    "is_explicit_maximum", "is_budget", "has_negation",
    # Soft Offer Recovery
    *SOFT_OFFER_DENSE,
    # Hard negatives (E6)
    *HARD_NEG_DENSE,
    # признаки диалога
    "buyer_msg_share", "n_msgs_with_numbers", "n_money_candidates",
    "n_seller_offers", "n_seller_refusals", "dialog_len_chars",
    "first_price_msg_rel", "last_price_msg_rel", "first_price_pos", "last_price_pos",
    "n_buyer_raises", "n_buyer_lowers",
    "retracted", "retract_next", "accepted",
    "question_without_accept", "neg_without_accept", "accept_not_neg",
    "later_accept", "later_correct", "superseded_by_later",
    "has_later_buyer_price", "replaced_by_later",
    "has_rate_tail", "ends_with_period", "is_longest_variant", "n_range_part",
]


def dense_matrix(
    frame: pd.DataFrame,
    *,
    soft_offer: bool = False,
    hard_neg: bool = False,
) -> pd.DataFrame:
    cols = list(DENSE_NUM)
    if not soft_offer:
        cols = [c for c in cols if c not in SOFT_OFFER_DENSE]
    if not hard_neg:
        cols = [c for c in cols if c not in HARD_NEG_DENSE]
    X = frame[cols].copy().astype(float)
    for v in VARIANTS:
        X[f"variant={v}"] = (frame.variant == v).astype(float)
    for k in KINDS:
        X[f"kind={k}"] = (frame.kind == k).astype(float)
    for k in ("", "k", "m"):
        X[f"mag={k}"] = (frame.mag_kind == k).astype(float)
    for k in ("", "rub", "usd", "eur", "other"):
        X[f"cur={k}"] = (frame.cur_kind == k).astype(float)
    for v in VERTICALS:
        X[f"vert={v}"] = (frame.vertical == v).astype(float)
    return X.replace([np.inf, -np.inf], np.nan)
