"""Span extraction v2: кандидаты с точными границами и Decimal-нормализацией.

Поверх ядра extract_legacy добавлены:
  — опечатки (тиш, 20ть), суммы через «+», «1.м ..400т»;
  — диапазоны «от X до Y»;
  — дополнительные голые числа;
  — извлечение с обеих сторон диалога (опция);
  — диагностические признаки для последующих моделей.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from . import extract_legacy as leg

SP = leg.SP
MULT = leg.MULT
_NOT_LETTER = r"(?![^\W\d_])"
NUM = (
    rf"(?:\d{{1,4}}(?:{SP}|[.,:’'`´]|\. | ,)\d{{3}}(?!\d)(?:(?:{SP}|[.,:’'`´])\d{{3}}(?!\d))*(?:[.,]\d{{1,2}}(?!\d))?"
    rf"|\d+(?:{SP}?(?:[.,]|’'`´){SP}?\d+)?)"
)
# + опечатки «тиш», «ть» после цифры как тысячи
MAG_EXT = (
    r"(?:тысяч[а-я]*|тыщ[а-я]*|тис(?:яч|ич)[а-я]*|тысч|тис|тыч[а-я]*|тыс|тиш[а-я]*|тч|тсч|тр|тыр|тым|ток|т"
    r"|кк|ка|к|k|мил+и+он[а-я]*|мильон[а-я]*|лям[а-я]*|лимон[а-я]*|млн|мил[а-я]?|мл|м|ть)"
)
CUR = leg.CUR
PLUS_COMPOUND_RE = re.compile(
    rf"(?<!\d)(?P<a>{NUM})\s*\+\s*(?P<b>{NUM})(?:{SP}?(?P<mag>{MAG_EXT})(?P<cursep>\.?{SP}?{CUR})?|{SP}?(?P<cur>{CUR}))?",
    re.IGNORECASE,
)
DOTS_MILL_RE = re.compile(
    rf"(?<!\d)(?P<a>\d{{1,2}})\.(?P<mag1>м)(?:[.\s\u00a0]+)+(?P<b>\d{{1,4}})(?P<mag2>т)\.?",
    re.IGNORECASE,
)
FROM_TO_RE = re.compile(
    rf"(?<!\d)от{SP}(?P<lo>{NUM})(?:{SP}?(?P<mag_lo>{MAG_EXT}))?{SP}до{SP}(?P<hi>{NUM})"
    rf"(?:{SP}?(?P<mag_hi>{MAG_EXT})(?P<cursep>\.?{SP}?{CUR})?|{SP}?(?P<cur>{CUR}))?",
    re.IGNORECASE,
)
TYT_TYPO_RE = re.compile(rf"(?<!\d)(?P<num>\d+(?:[.,]\d+)?){SP}(?P<mag>тиш[а-я]*){_NOT_LETTER}", re.I)
DIGIT_T_RE = re.compile(rf"(?<!\d)(?P<num>\d+)(?P<mag>ть)(?![а-яёa-z])", re.I)

YEAR_CTX = re.compile(r"(?:год|г\.|году|года|выпуск|г\.в\.)\s*$", re.I)
MILEAGE_CTX = re.compile(r"(?:пробег|км|тыс\.?\s*км|прогон)\s*$", re.I)
AREA_CTX = re.compile(r"(?:кв|квадрат|м2|м²|кв\.?\s*м|соток|сотки)\s*$", re.I)
DELIV_CTX = re.compile(r"(?:доставк\w*|дост\w*|пересыл\w*|почт\w*)\s*$", re.I)
DISC_CTX = re.compile(r"(?:скидк\w*|торг|уступ\w*)\s*$", re.I)
MEAS_CTX = re.compile(
    r"(?:шт|штук\w*|кг|л|литр|мм|см|метр\w*|км|час\w*|мес\w*|мин|сек|дн\w*|квт|кв)\s*$",
    re.I,
)
PHONE_CTX = re.compile(r"(?:\+7|8)\s*$|тел\.?\s*$", re.I)


def mag_kind(mag: str | None) -> str:
    if not mag:
        return ""
    u = mag.lower()
    if u in ("ть", "ка") or u.startswith(("тыс", "тыщ", "тис", "тыч", "тиш")):
        return "k"
    return leg.mag_kind(mag)


def parse_number(s: str, kind: str = "") -> float | None:
    v = leg.parse_number(s, kind)
    return v


def decimal_value(v: float | None) -> Decimal | None:
    if v is None:
        return None
    try:
        return Decimal(str(v))
    except (InvalidOperation, ValueError):
        return None


def normalized_decimal_string(d: Decimal | None) -> str | None:
    if d is None:
        return None
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def candidate_type_for(kind: str, mag_kind_s: str, cur_kind_s: str, bare: bool = False) -> str:
    if kind == "range":
        return "range"
    if kind == "word":
        return "word_amount"
    if kind == "comp":
        return "compound"
    if mag_kind_s or cur_kind_s:
        return "explicit_amount"
    if bare:
        return "bare_numeric"
    return "bare_numeric"


def _diag_flags(text: str, start: int, end: int) -> dict[str, bool]:
    left = text[max(0, start - 35):start].lower()
    right = text[end:min(len(text), end + 20)].lower()
    ctx = left + "|" + right
    looks_year = bool(re.search(r"\b(19|20)\d{2}\b", text[start:end])) or bool(YEAR_CTX.search(left))
    return {
        "looks_like_mileage": bool(MILEAGE_CTX.search(left) or re.search(r"\b\d+\s*к\s*$", left)),
        "looks_like_year": looks_year,
        "looks_like_area": bool(AREA_CTX.search(left) or AREA_CTX.search(right)),
        "looks_like_delivery": bool(DELIV_CTX.search(left)),
        "looks_like_discount": bool(DISC_CTX.search(left)),
        "looks_like_address_or_phone": bool(PHONE_CTX.search(left) or "<address" in ctx),
        "looks_like_measurement": bool(MEAS_CTX.search(right) or MEAS_CTX.search(left)),
        "ambiguous_word_amount": False,
    }


def _mention_dict(
    text: str,
    start: int,
    variants: list[tuple[str, int]],
    *,
    kind: str,
    end_num: int,
    num_text: str,
    mag_k: str,
    cur_k: str,
    raw_value: float,
    value: float,
    in_range: bool = False,
    range_upper: bool = False,
    lower_bound: Decimal | None = None,
    upper_bound: Decimal | None = None,
    glued_before: bool = False,
    glued_after: bool = False,
    covered: bool = False,
    parse_status: str = "success",
    ambiguous: bool = False,
) -> dict[str, Any]:
    end_all = leg.variants_end(variants) if variants else end_num
    unit = text[end_num:end_all].strip() if end_num < end_all else ""
    return dict(
        kind=kind,
        start=start,
        end_num=end_num,
        end_all=end_all,
        variants=variants,
        num_text=num_text,
        unit=unit,
        mag_kind=mag_k,
        cur_kind=cur_k,
        raw_value=raw_value,
        value=value,
        in_range=in_range,
        range_upper=range_upper,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        glued_before=glued_before,
        glued_after=glued_after,
        covered=covered,
        parse_status=parse_status,
        ambiguous=ambiguous,
    )


def _variants_from_ends(ends: list[tuple[str, int]], text: str) -> list[tuple[str, int]]:
    return leg._add_variants(ends, text)


def _digit_from_match(text: str, masked: str, m: re.Match) -> dict | None:
    gd = m.groupdict(default="")
    num_s, num_e = m.span("num")
    mag, cur, cursep = gd.get("mag", ""), gd.get("cur", ""), gd.get("cursep", "")
    sep = gd.get("sep", "")
    mk = mag_kind(mag)
    ck = leg.cur_kind(cur or cursep)
    raw = leg.parse_number(masked[num_s:num_e], mk)
    if raw is None:
        return None
    ends: list[tuple[str, int]] = [("num", num_e)]
    if mag:
        mag_e = num_e + len(sep) + len(mag)
        ends.append(("mag", mag_e))
        if cursep:
            ends.append(("cur", mag_e + len(cursep)))
    elif cur:
        ends.append(("cur", num_e + len(sep) + len(cur)))
    if not cur and not mag:
        sym = leg.CUR_SYM_RE.match(text, num_e)
        if sym:
            ends.append(("cur", sym.end()))
            ck = leg.cur_kind(sym.group())
    variants = _variants_from_ends(ends, text)
    prev_ch = text[num_s - 1] if num_s else ""
    next_ch = text[ends[-1][1]] if ends[-1][1] < len(text) else ""
    val = raw * MULT.get(mk, 1)
    return _mention_dict(
        text, num_s, variants,
        kind="digit", end_num=num_e,
        num_text=text[num_s:num_e],
        mag_k=mk, cur_k=ck or ("rub" if cur else ""),
        raw_value=raw, value=val,
        glued_before=bool(prev_ch) and prev_ch.isalpha(),
        glued_after=bool(next_ch) and next_ch.isalpha(),
    )


def _v2_digit_mentions(text: str, masked: str) -> list[dict]:
    return leg._digit_mentions(text, masked)


def _enrich_typo_mags(text: str, masked: str, atoms: list[dict]) -> list[dict]:
    """Расширяет варианты спана при опечатках «тиш» / «ть» (не отдельным атомом)."""
    extra: list[dict] = []
    for m in TYT_TYPO_RE.finditer(masked):
        num_e, mag_e = m.end("num"), m.end()
        raw = leg.parse_number(masked[m.start("num"):num_e], "k") or 0
        for a in atoms:
            if a["start"] == m.start() and a["kind"] == "digit":
                a["mag_kind"] = "k"
                a["value"] = raw * 1000
                a["variants"] = list(a["variants"]) + _variants_from_ends([("mag", mag_e)], text)
                a["end_all"] = max(a["end_all"], mag_e)
                break
        else:
            d = _digit_from_match(text, masked, m)
            if d:
                d["mag_kind"] = "k"
                d["value"] = raw * 1000
                extra.append(d)
    for m in DIGIT_T_RE.finditer(masked):
        num_e, mag_e = m.end("num"), m.end()
        for a in atoms:
            if a["start"] == m.start() and a["kind"] == "digit":
                a["mag_kind"] = "k"
                a["value"] = a["raw_value"] * 1000
                a["variants"] = list(a["variants"]) + _variants_from_ends([("mag", mag_e)], text)
                a["end_all"] = max(a["end_all"], mag_e)
                break
        else:
            d = _digit_from_match(text, masked, m)
            if d:
                d["mag_kind"] = "k"
                d["value"] = d["raw_value"] * 1000
                d["variants"] = _variants_from_ends([("num", num_e), ("mag", mag_e)], text)
                d["end_all"] = mag_e
                extra.append(d)
    return extra


def _extra_mentions(text: str, masked: str, atoms: list[dict] | None = None) -> list[dict]:
    extra: list[dict] = []
    if atoms is not None:
        extra.extend(_enrich_typo_mags(text, masked, atoms))

    for m in PLUS_COMPOUND_RE.finditer(masked):
        gd = m.groupdict(default="")
        a_s, a_e = m.span("a")
        b_e = m.end("b")
        mag = gd.get("mag", "")
        cur = gd.get("cur", "") or gd.get("cursep", "")
        mk = mag_kind(mag)
        raw_a = leg.parse_number(masked[a_s:a_e], "") or 0
        raw_b = leg.parse_number(masked[m.start("b"):b_e], mk) or 0
        val = raw_a + raw_b * MULT.get(mk, 1)
        end_full = m.end()
        variants = [("comp", b_e), ("comp", end_full)]
        if end_full < len(text) and text[end_full] == ".":
            variants.append(("comp.", end_full + 1))
        extra.append(_mention_dict(
            text, a_s, variants,
            kind="comp", end_num=b_e,
            num_text=masked[a_s:b_e],
            mag_k=mk or "m" if val >= 1e6 else "",
            cur_k=leg.cur_kind(cur) if cur else "",
            raw_value=val, value=val,
        ))

    for m in DOTS_MILL_RE.finditer(masked):
        val = float(m.group("a")) * 1e6 + float(m.group("b")) * 1000
        end = m.end()
        variants = [("comp", end)]
        if end < len(text) and text[end] == ".":
            variants.append(("comp.", end + 1))
        extra.append(_mention_dict(
            text, m.start(), variants,
            kind="comp", end_num=end,
            num_text=masked[m.start():end],
            mag_k="m", cur_k="",
            raw_value=val / 1e6, value=val,
        ))

    for m in FROM_TO_RE.finditer(masked):
        lo_s, hi_s = m.start("lo"), m.start("hi")
        lo_e, hi_e = m.span("lo")[1], m.span("hi")[1]
        mag_hi = m.group("mag_hi") or m.group("mag_lo") or ""
        mk = mag_kind(mag_hi)
        lo_raw = leg.parse_number(masked[lo_s:lo_e], mk) or 0
        hi_raw = leg.parse_number(masked[hi_s:hi_e], mk) or 0
        lo_d = decimal_value(lo_raw * MULT.get(mk, 1))
        hi_d = decimal_value(hi_raw * MULT.get(mk, 1))
        end = m.end()
        variants = [("range", hi_e), ("range", end)]
        variants = leg._add_variants([("range", end)], text)
        extra.append(_mention_dict(
            text, m.start(), variants,
            kind="range", end_num=hi_e,
            num_text=masked[lo_s:hi_e],
            mag_k=mk, cur_k=leg.cur_kind(m.group("cur") or ""),
            raw_value=hi_raw, value=hi_raw * MULT.get(mk, 1),
            in_range=True,
            lower_bound=lo_d, upper_bound=hi_d,
        ))

    return extra


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _merge_mentions(base: list[dict], extra: list[dict]) -> list[dict]:
    for e in extra:
        sp = (e["start"], e["end_all"])
        # Составные суммы замещают перекрывающиеся атомы; диапазоны — дополняют (границы нужны отдельно).
        if e["kind"] == "comp":
            base = [
                b for b in base
                if not (b["start"] >= sp[0] and b["end_all"] <= sp[1] and b["kind"] in ("digit", "comp"))
            ]
        if any(_overlaps(sp, (b["start"], b["end_all"])) for b in base if b["kind"] == e["kind"]):
            continue
        if e["kind"] in ("comp", "range") or not any(_overlaps(sp, (b["start"], b["end_all"])) for b in base):
            base.append(e)
    return base


def extract_from_text(text: str) -> list[dict]:
    """Совместимый с legacy формат упоминаний + lower/upper_bound, parse_status."""
    masked = leg._mask(text)
    digits = _v2_digit_mentions(text, masked)
    span_d = [(d["start"], d["end_all"]) for d in digits]
    words = [w for w in leg._word_mentions(text, masked)
             if not any(s < w["end_all"] and w["start"] < e for s, e in span_d)]
    atoms = sorted(digits + words, key=lambda d: (d["start"], d["end_all"]))
    extra_comp = leg._compound_and_range(atoms, masked)
    for e in extra_comp:
        for p in e["parts"]:
            p["covered"] = True
    atoms = [a for a in atoms if not a.get("bare_mag") or a["covered"]]
    augmented = _extra_mentions(text, masked, atoms)
    allm = sorted(_merge_mentions(atoms + extra_comp, augmented),
                  key=lambda d: (d["start"], d["end_all"], d["kind"] in ("comp", "range")))
    for m in allm:
        m.setdefault("parse_status", "success")
        m.setdefault("lower_bound", None)
        m.setdefault("upper_bound", None)
        m.setdefault("ambiguous", False)
        tm = leg.TAIL_RE.match(masked, m["end_all"])
        if tm:
            m["variants"] = list(m["variants"]) + [("tail", tm.end())]
        o_tail = re.match(r"\s?[Оо]$", masked[m["end_all"]:m["end_all"] + 2])
        if o_tail and m["kind"] == "digit":
            m["variants"] = list(m["variants"]) + [("tail", m["end_all"] + o_tail.end())]
        punct = re.match(r"[?!]+", masked[m["end_all"]:m["end_all"] + 3])
        if punct:
            m["variants"] = list(m["variants"]) + [("punct", m["end_all"] + punct.end())]
    return allm


@dataclass
class SpanCandidate:
    raw_text: str
    start: int
    end: int
    message_id: int
    side: bool
    candidate_type: str
    normalized_value: str | None
    lower_bound: str | None
    upper_bound: str | None
    multiplier: str | None
    parse_status: str
    chat_id: int | str = ""
    mention_id: int = 0
    variant: str = ""
    looks_like_mileage: bool = False
    looks_like_year: bool = False
    looks_like_area: bool = False
    looks_like_delivery: bool = False
    looks_like_discount: bool = False
    looks_like_address_or_phone: bool = False
    looks_like_measurement: bool = False
    ambiguous_word_amount: bool = False
  # legacy fields for features.py
    text: str = ""
    num_text: str = ""
    unit: str = ""
    mag_kind: str = ""
    cur_kind: str = ""
    value: float = 0.0
    raw_value: float = 0.0
    kind: str = "digit"
    covered: bool = False
    in_range: bool = False
    range_upper: bool = False
    glued_before: bool = False
    glued_after: bool = False
    end_all: int = 0
    extra: dict = field(default_factory=dict)


Candidate = SpanCandidate  # alias


def _span_from_mention(
    msg: str,
    f: dict,
    name: str,
    end: int,
    *,
    chat_id,
    message_id: int,
    mention_id: int,
    side: bool,
) -> SpanCandidate:
    raw = msg[f["start"]:end]
    diag = _diag_flags(msg, f["start"], end)
    if f.get("ambiguous"):
        diag["ambiguous_word_amount"] = True
    dec = decimal_value(f.get("value"))
    mul = MULT.get(f.get("mag_kind", ""), 1)
    mul_dec = Decimal(mul) if f.get("mag_kind") else None
    ctype = candidate_type_for(
        f["kind"], f.get("mag_kind", ""), f.get("cur_kind", ""),
        bare=(f["kind"] == "digit" and not f.get("mag_kind") and not f.get("cur_kind")),
    )
    lb = f.get("lower_bound")
    ub = f.get("upper_bound")
    return SpanCandidate(
        raw_text=raw,
        start=f["start"],
        end=end,
        message_id=message_id,
        side=side,
        candidate_type=ctype,
        normalized_value=normalized_decimal_string(dec),
        lower_bound=normalized_decimal_string(lb) if lb is not None else None,
        upper_bound=normalized_decimal_string(ub) if ub is not None else None,
        multiplier=normalized_decimal_string(mul_dec) if mul_dec is not None else None,
        parse_status=f.get("parse_status", "success" if dec is not None else "failed"),
        chat_id=chat_id,
        mention_id=mention_id,
        variant=name,
        text=raw,
        num_text=f.get("num_text", ""),
        unit=f.get("unit", ""),
        mag_kind=f.get("mag_kind", ""),
        cur_kind=f.get("cur_kind", ""),
        value=float(f.get("value") or 0),
        raw_value=float(f.get("raw_value") or 0),
        kind=f.get("kind", "digit"),
        covered=bool(f.get("covered")),
        in_range=bool(f.get("in_range")),
        range_upper=bool(f.get("range_upper")),
        glued_before=bool(f.get("glued_before")),
        glued_after=bool(f.get("glued_after")),
        end_all=f.get("end_all", end),
        **diag,
    )


def extract_span_candidates(
    dialog: list[dict],
    chat_id: int | str = "",
    buyer_only: bool = False,
) -> list[SpanCandidate]:
    cands: list[SpanCandidate] = []
    mention_id = 0
    for mi, msg in enumerate(dialog):
        if buyer_only and msg["side"]:
            continue
        for f in extract_from_text(msg["text"]):
            seen = set()
            for name, e in f["variants"]:
                t = msg["text"][f["start"]:e]
                if not t or t in seen:
                    continue
                seen.add(t)
                cands.append(_span_from_mention(
                    msg["text"], f, name, e,
                    chat_id=chat_id, message_id=mi, mention_id=mention_id, side=msg["side"],
                ))
            mention_id += 1
    return cands


def prefer_range_upper(cands: list[SpanCandidate]) -> list[SpanCandidate]:
    """Правило до модели: для диапазона в отбор идёт верхняя граница с исходным текстом.

    «12–15 тысяч» → «15» / «15 тысяч» (range_upper). Полный span и нижняя граница
    отбрасываются: модель выбирает цену предложения, а не запись диапазона.
    """
    out: list[SpanCandidate] = []
    for c in cands:
        if c.kind == "range":
            continue
        if c.in_range and not c.range_upper:
            continue
        out.append(c)
    return out


def extract_candidates(
    dialog: list[dict],
    chat_id: int | str = "",
    buyer_only: bool = True,
    *,
    range_upper_only: bool = True,
) -> list[SpanCandidate]:
    """API для pipeline: по умолчанию только сообщения покупателя (как раньше).

    range_upper_only: для диапазонов в модель идёт верхняя граница с исходным текстом.
    """
    cands = extract_span_candidates(dialog, chat_id, buyer_only=buyer_only)
    if range_upper_only:
        cands = prefer_range_upper(cands)
    return cands