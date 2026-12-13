"""Замороженная реализация извлечения кандидатов (baseline для сравнения).

Из сообщений покупателя (side=False) достаём все ценовые упоминания.
Для каждого хранится оригинальная строка (она же вернётся в ответе) и
нормализованное значение (нужно только для сравнения сумм).

Виды упоминаний (`kind`):
  digit  - число цифрами: 500, 12к, 15 тыс рублей, 2 500 000, 1.2 млн
  word   - слова: «пять», «пятьсот тысяч», «лям», «сотку», «полтинник», «миллион двести»
  comp   - составная сумма: «1 млн 200», «миллион 700», «лям 150», «1м 400т.р», «мил 5»
  range  - диапазон: «250-280», «60-80 к»

target в данных - дословная подстрока, и граница спана плавает, поэтому на каждое
упоминание создаётся несколько КАНДИДАТОВ-вариантов записи; какой правильный,
решает классификатор.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SP = r"[ \u00a0\u202f]"

_MASKS = [
    re.compile(r"<[^<>]{1,60}>"),
    re.compile(r"\\u[0-9A-Fa-f]{4}"),
    re.compile(r"(?:\+7|\b8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}"),
    re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b"),
    re.compile(r"\b\d{1,2}:\d{2}\b"),
    re.compile(r"https?://\S+"),
]

# 2 500 000 | 200.000 | 1’850 | 1'5 | 500:000 | 1 ,7 | 12 | 12,5
# апостроф/штрих часто как разделитель тысяч: 1’850, 1'500
AP = r"[’'`´]"
NUM = (
    rf"(?:\d{{1,4}}(?:{SP}|[.,:]|{AP}|\. | ,)\d{{3}}(?!\d)(?:(?:{SP}|[.,:]|{AP})\d{{3}}(?!\d))*(?:[.,]\d{{1,2}}(?!\d))?"
    rf"|\d+(?:{SP}?(?:[.,]|{AP}){SP}?\d+)?)"
)

# множитель: тыс / тысяч / тыщ / тисч / тыр / ток / тч / т / к / ка / кк / млн / мил / милиион / лям / лимон / м
# «ка» — сленг тысяч («2ка» ≈ 2000); «милиион» — частая опечатка
MAG = (
    r"(?:тысяч[а-я]*|тыщ[а-я]*|тис(?:яч|ич)[а-я]*|тысч|тис|тыч[а-я]*|тыс|тч|тсч|тр|тыр|тым|ток|т"
    r"|кк|ка|к|k|мил+и+он[а-я]*|мильон[а-я]*|лям[а-я]*|лимон[а-я]*|млн|мил[а-я]?|мл|м)"
)
# «рр» — опечатка «руб»; cursep ниже допускает «т/р»
CUR = r"(?:руб(?:л[а-я]*)?|рэ|рр+|р[тэ]?|₽|\$|€|rub|usd|евро|доллар[а-я]*|дирхам[а-я]*|лур|лари)"
_NOT_LETTER = r"(?![^\W\d_])"

NUMBER_RE = re.compile(
    rf"(?<!\d)(?<!\d[.,])(?<![#@/])(?<![^\W\d_]-)(?P<num>{NUM})"
    # единица сразу / через пробел / точку / слэш: «70.тр», «50т/р», «5000.т.р», «1.500.000.Р»
    rf"(?:(?P<sep>{SP}?\.?{SP}?)(?:(?P<mag>{MAG})(?P<cursep>[./]?{SP}?{CUR})?|(?P<cur>{CUR})){_NOT_LETTER}|)",
    re.IGNORECASE,
)
CUR_AFTER_RE = re.compile(rf"(?P<cur>\.?{SP}?{CUR}){_NOT_LETTER}", re.IGNORECASE)
# валютный символ без буквенной границы после (350₽цена)
CUR_SYM_RE = re.compile(r"[₽$€]")

TAIL_RE = re.compile(
    r"(?:\s?/\s?(?:мес\w*|час\w*|сут\w*|день|кг|шт|м2|м²|кв\.?\s?м\.?)"
    r"|\s(?:в|за)\s(?:месяц|сутки|день|час|квадрат\w*|куб\w*|кв\.?\s?м\.?|человек\w*|кг|штуку|сотку|смену)"
    r"|\s?\+?\s?(?:нал\w*|максимум|потолок|штук\w*|ндс|ку|счетчик\w*|коммуналк\w*|мес))" + _NOT_LETTER,
    re.IGNORECASE,
)

RANGE_SEP_RE = re.compile(r"^\s*(?:-|–|—|/|до)\s*$", re.IGNORECASE)
ADJACENT_RE = re.compile(r"^[ \u00a0]{0,2}$")
MULT = {"k": 1_000, "m": 1_000_000}

# контекст слева, при котором маленькие числительные («две», «три») - цена
PRICE_CUE_RE = re.compile(
    r"(?:за|до|от|по|около|примерно|бюджет|готов(?:а|ы)?|могу|возьму|заберу|куплю|предложу|"
    r"предлагаю|отдам|отдадите|договоримся|уступите|рассмотрите|интересует)\s*$",
    re.IGNORECASE,
)


def mag_kind(mag: str | None) -> str:
    if not mag:
        return ""
    u = mag.lower()
    if u.startswith(("тыс", "тыщ", "тис", "тыч")) or u in ("тч", "тсч", "тр", "тыр", "тым", "ток", "т", "к", "k", "ка"):
        return "k"
    if u.startswith(("мил", "лям", "лимон", "мл")) or u in ("млн", "м", "кк"):
        return "m"
    return ""


def cur_kind(cur: str | None) -> str:
    if not cur:
        return ""
    c = cur.lower().strip(". \u00a0")
    if c in ("$", "usd") or c.startswith("доллар"):
        return "usd"
    if c in ("€", "евро"):
        return "eur"
    if c.startswith("дирхам") or c in ("лур", "лари"):
        return "other"
    return "rub"


def parse_number(s: str, kind: str = "") -> float | None:
    s = s.replace("\u00a0", " ").replace("\u202f", " ").replace(":", ".").strip()
    # апостроф как разделитель тысяч: 1’850 -> 1850, 1'5 -> 1.5 (короткий хвост = дробь/миллионы)
    if re.fullmatch(rf"\d+{AP}\d+", s):
        a, b = re.split(AP, s)
        return float(a + b) if len(b) == 3 else float(f"{a}.{b}")
    s = re.sub(r"\s*,\s*", ",", s)
    s = re.sub(r"\s*\.\s*", ".", s)
    if s.isdigit():
        return float(s)
    m = re.fullmatch(r"(\d+)[.,](\d+)", s)
    if m:
        int_part, frac = m.groups()
        if len(frac) == 3 and kind == "" and (len(int_part) == 3 or frac == "000"):
            return float(int_part + frac)
        return float(f"{int_part}.{frac}")
    m = re.fullmatch(r"([\d .,]+?)[.,](\d{1,2})", s)
    if m:
        return float(re.sub(r"\D", "", m.group(1)) + "." + m.group(2))
    digits = re.sub(r"\D", "", s)
    return float(digits) if digits else None


# ----------------------------------------------------------------------------------------------
# Слова-числительные и денежный сленг
# ----------------------------------------------------------------------------------------------
def _fill(table: dict, forms: str, value) -> None:
    for f in forms.split():
        table[f] = value


WORD_INFO: dict[str, tuple[str, float]] = {}
# единицы / десятки / сотни
for _forms, _v in [
    ("один одна одну одного единичка единичку", 1), ("два две двух пару пара пары", 2),
    ("три трех трёх", 3), ("четыре четырех", 4),
    ("пять пяти пятерка пятерку пятерки", 5), ("шесть шести", 6),
    ("семь семи", 7), ("восемь восьми", 8), ("девять девяти", 9),
    ("десять десяти десятка десятку десятки", 10), ("одиннадцать", 11), ("двенадцать", 12),
    ("тринадцать", 13), ("четырнадцать", 14), ("пятнадцать", 15), ("шестнадцать", 16),
    ("семнадцать", 17), ("восемнадцать", 18), ("девятнадцать", 19), ("двадцать двадцати", 20),
    ("тридцать тридцати", 30), ("сорок сорока", 40),
    ("пятьдесят пятидесяти пятьсят полтинник полтинника полтос", 50),
    ("шестьдесят шестидесяти", 60), ("семьдесят семидесяти", 70), ("восемьдесят восьмидесяти", 80),
    ("девяносто девяноста", 90),
    # сотни + сленг «сотка/стольник»; опечатки вроде «двестиписят»
    ("сто сотка сотку сотки стольник", 100), ("двести двухсот", 200),
    ("триста трехсот трёхсот", 300), ("четыреста четырехсот", 400), ("пятьсот пятисот", 500),
    ("шестьсот шестисот", 600), ("семьсот семисот", 700), ("восемьсот восьмисот", 800),
    ("девятьсот девятисот", 900), ("полтора полторы", 1.5),
]:
    _fill(WORD_INFO, _forms, ("n", _v))
WORD_INFO["двестиписят"] = ("n", 250)  # опечатка ≈ «двести пятьдесят»
_fill(WORD_INFO, "тысяча тысячи тысяч тысячу тыщу тыща тыщи тыщ тыс т к косарь косаря косарей", ("k", 1000))
_fill(WORD_INFO, "миллион миллиона миллионов миллиону мильон мильона милион милиона мил лям ляма лямов лямон лимон лимона лимонов", ("m", 1e6))
_fill(WORD_INFO, "полмиллиона полляма", ("a", 500_000))
_fill(WORD_INFO, "полцены", ("a", -1))  # относительное; отфильтруем по value < 0

SMALL_SINGLE = {
    "один", "одна", "одну", "одного", "два", "две", "двух", "пару", "пара", "пары",
    "три", "трех", "трёх", "четыре", "четырех", "пять", "шесть", "семь", "восемь", "девять",
}
BARE_MAG = {"тыс", "тыщ", "тысяч", "мил", "т", "к"}
STOP_NEXT = set(
    "раз раза дня дней день минут минуты минуту час часа часов лет год года месяц месяца месяцев "
    "недели неделю недель человек человека комнаты комнат этаж этажа метров метра км секунд дверей мест "
    "штук штуки фото сообщений".split()
)
WORD_RE = re.compile(r"[а-яёА-ЯЁ]+")


def _norm(w: str) -> str:
    return w.lower().replace("ё", "е")


def _word_runs(masked: str) -> list[tuple[list[tuple], str | None]]:
    """Склеиваем соседние слова-числительные. Возврат: (токены, следующее слово после ряда)."""
    runs: list[tuple[list[tuple], str | None]] = []
    cur: list[tuple] = []
    for m in WORD_RE.finditer(masked):
        w = _norm(m.group())
        info = WORD_INFO.get(w)
        if info is not None and cur and ADJACENT_RE.match(masked[cur[-1][1]:m.start()]):
            cur.append((m.start(), m.end(), w, info))
            continue
        if cur:
            nxt = w if ADJACENT_RE.match(masked[cur[-1][1]:m.start()]) else None
            runs.append((cur, nxt))
            cur = []
        if info is not None:
            cur.append((m.start(), m.end(), w, info))
    if cur:
        runs.append((cur, None))
    return runs


def _eval_run(infos: list[tuple[str, float]]) -> tuple[float, str]:
    """Считаем значение словесной суммы.

    «пятьсот тысяч» = 500_000; «миллион двести» = 1_200_000;
    «тысячи две» / «тысяч 10»-стиль (mag затем число) = число * 1000;
    «четыре четыреста» в авто-сленге ≈ 4_400_000 (N + сотни -> N млн + сотни*1000).
    """
    # mag-first: первая единица - тысяч/миллион, дальше только числа
    if infos and infos[0][0] in ("k", "m") and all(k == "n" for k, _ in infos[1:]):
        scale = 1000 if infos[0][0] == "k" else 1_000_000
        rest = sum(v for _, v in infos[1:]) or 1
        return rest * scale, infos[0][0]

    total, cur, has_m, has_k = 0.0, 0.0, False, False
    for kind, v in infos:
        if kind == "n":
            cur += v
        elif kind == "k":
            total += (cur or 1) * 1000
            cur, has_k = 0.0, True
        elif kind == "m":
            total += (cur or 1) * 1e6
            cur, has_m = 0.0, True
        else:  # абсолютное
            total += v
            has_m = True
    if cur:
        if has_m and cur < 1000:
            total += cur * 1000
        elif (not has_m and not has_k and len(infos) >= 2
              and infos[0][0] == "n" and infos[0][1] < 20 and cur >= 100):
            # «четыре четыреста» / «два пятьсот» ≈ N млн + cur*1000
            total = infos[0][1] * 1e6 + (cur - infos[0][1]) * 1000
            has_m = True
        else:
            total += cur
    return total, ("m" if has_m else "k" if has_k else "")


def _word_mentions(text: str, masked: str) -> list[dict]:
    out = []
    for toks, nxt in _word_runs(masked):
        if nxt in STOP_NEXT:
            continue
        start, end = toks[0][0], toks[-1][1]
        infos = [t[3] for t in toks]
        cur_m = CUR_AFTER_RE.match(masked, end)
        # маленькие числительные без валюты - только в «ценовом» контексте
        if len(toks) == 1 and toks[0][2] in SMALL_SINGLE and not cur_m:
            left = masked[max(0, start - 40):start]
            if not PRICE_CUE_RE.search(left):
                continue
        if any(v < 0 for _, v in infos):  # «полцены» и т.п. - без нормализованного числа
            continue
        bare_mag = len(toks) == 1 and toks[0][2] in BARE_MAG
        value, mk = _eval_run(infos)
        variants = [("w_full" if i == len(toks) - 1 else "w_part", t[1]) for i, t in enumerate(toks)]
        if cur_m:
            variants.append(("w_cur", cur_m.end()))
        for name, e in list(variants):
            if e < len(text) and text[e] == ".":
                variants.append((name + ".", e + 1))
        out.append(dict(
            kind="word", start=start, end_num=end, end_all=variants_end(variants), variants=variants,
            num_text=text[start:end], unit="", mag_kind=mk, cur_kind="rub" if cur_m else "",
            raw_value=value / MULT.get(mk, 1) if mk else value, value=value,
            in_range=False, range_upper=False, glued_before=False, glued_after=False,
            covered=False, bare_mag=bare_mag,
        ))
    return out


def variants_end(variants: list[tuple[str, int]]) -> int:
    return max((e for n, e in variants if not n.endswith(".")), default=0)


# ----------------------------------------------------------------------------------------------
# Цифровые упоминания
# ----------------------------------------------------------------------------------------------
def _add_variants(ends: list[tuple[str, int]], text: str) -> list[tuple[str, int]]:
    variants = []
    for name, e in ends:
        variants.append((name, e))
        if e < len(text) and text[e] == ".":
            variants.append((name + ".", e + 1))
        # «1.500.000.Р» - заглавная Р как рубль после точки
        if e < len(text) and text[e] == "." and e + 1 < len(text) and text[e + 1] in "Рр":
            variants.append(("cur", e + 2))
    return variants


def _digit_mentions(text: str, masked: str) -> list[dict]:
    found = []
    for m in NUMBER_RE.finditer(masked):
        num_s, num_e = m.span("num")
        mag, cur, cursep = m.group("mag") or "", m.group("cur") or "", m.group("cursep") or ""
        sep = m.group("sep") or ""
        mk = mag_kind(mag)
        ck = cur_kind(cur or cursep)
        raw = parse_number(masked[num_s:num_e], mk)
        if raw is None:
            continue

        ends: list[tuple[str, int]] = [("num", num_e)]
        if mag:
            mag_e = num_e + len(sep) + len(mag)
            ends.append(("mag", mag_e))
            if cursep:
                ends.append(("cur", mag_e + len(cursep)))
        elif cur:
            ends.append(("cur", num_e + len(sep) + len(cur)))
        # валютный символ, прилипший к следующему слову: «350₽цена»
        if not cur and not mag:
            sym = CUR_SYM_RE.match(text, num_e)
            if sym:
                ends.append(("cur", sym.end()))
                ck = cur_kind(sym.group())

        variants = _add_variants(ends, text)
        prev_ch = text[num_s - 1] if num_s else ""
        next_ch = text[ends[-1][1]] if ends[-1][1] < len(text) else ""
        found.append(dict(
            kind="digit", start=num_s, end_num=num_e, end_all=ends[-1][1], variants=variants,
            num_text=text[num_s:num_e],
            unit=text[num_e:ends[-1][1]].strip() if len(ends) > 1 else "",
            mag_kind=mk, cur_kind=ck or ("rub" if cur else ""),
            raw_value=raw, value=raw * MULT.get(mk, 1), in_range=False, range_upper=False,
            glued_before=bool(prev_ch) and prev_ch.isalpha(),
            glued_after=bool(next_ch) and next_ch.isalpha(),
            covered=False,
        ))
    return found


def _comp_tail_thousands(b: dict) -> float:
    """Хвост после миллионов: «200»/«200тыс»/«200 тысяч» -> тысячи рублей."""
    if b["mag_kind"] == "k":
        return b["value"]
    if b["raw_value"] >= 1000:
        return b["raw_value"]
    return b["raw_value"] * 1000


def _compound_and_range(atoms: list[dict], masked: str) -> list[dict]:
    """Составные суммы («1 млн 200», «миллион 700», «мил 5») и диапазоны («250-280»)."""
    extra = []
    for a, b in zip(atoms, atoms[1:]):
        gap = masked[a["end_all"]:b["start"]]
        near = bool(ADJACENT_RE.match(gap) or gap == "")
        # <миллионы> <малое число [тыс]>
        if (a["mag_kind"] == "m" and near and b["kind"] in ("digit", "word") and not b.get("glued_before")
                and b["mag_kind"] in ("", "k") and b["cur_kind"] in ("", "rub") and a["cur_kind"] == ""
                and (b["mag_kind"] == "k" or b["raw_value"] < 1e6)):
            a_word = a["num_text"].lower().replace("ё", "е")
            # «мил 5» = 5 млн; «лям 150» / «миллион 700» = 1 млн + хвост в тысячах
            if a_word in ("мил", "мильон", "милион") and b["mag_kind"] == "" and b["raw_value"] < 100:
                val = b["raw_value"] * 1e6
            else:
                val = a["value"] + _comp_tail_thousands(b)
            variants = [("comp", b["end_num"])] + [(n, e) for n, e in b["variants"] if e > b["end_num"]]
            if b["end_num"] < len(masked) and masked[b["end_num"]] == ".":
                variants.append(("comp.", b["end_num"] + 1))
            extra.append(dict(
                b, kind="comp", start=a["start"], end_all=b["end_all"],
                num_text=masked[a["start"]:b["end_num"]], variants=variants,
                value=val, raw_value=val / 1e6, mag_kind="m", in_range=False, range_upper=False,
                glued_before=a["glued_before"], covered=False, parts=(a, b),
            ))
        elif a["kind"] == "digit" and b["kind"] == "digit" and RANGE_SEP_RE.match(gap):
            a["in_range"] = b["in_range"] = True
            b["range_upper"] = True
            if not a["mag_kind"] and b["mag_kind"]:
                a["value"] = a["raw_value"] * MULT[b["mag_kind"]]
                a["mag_kind"] = b["mag_kind"]
            variants = [("range", e) for n, e in [("x", b["end_num"])] + list(b["variants"]) if e >= b["end_num"]]
            # unique ends
            seen, uniq = set(), []
            for n, e in [("range", b["end_num"])] + [(n, e) for n, e in b["variants"] if e >= b["end_num"]]:
                if e not in seen:
                    seen.add(e)
                    uniq.append(("range" if e == b["end_num"] else n, e))
            extra.append(dict(
                b, kind="range", start=a["start"], num_text=masked[a["start"]:b["end_num"]],
                variants=uniq, in_range=True, range_upper=False, glued_before=a["glued_before"],
                covered=False, parts=(a, b),
            ))
        # «тысяч 10» / «тысяч 50»
        elif (a["kind"] == "word" and a["mag_kind"] == "k" and near
              and b["kind"] == "digit" and b["mag_kind"] == "" and b["raw_value"] < 1000):
            val = b["raw_value"] * 1000
            extra.append(dict(
                b, kind="comp", start=a["start"], num_text=masked[a["start"]:b["end_num"]],
                variants=[("comp", b["end_num"])] + list(b["variants"]),
                value=val, raw_value=b["raw_value"], mag_kind="k", covered=False, parts=(a, b),
            ))
        # «2миль500т» без пробела: миллионы + тысячи
        elif (a["mag_kind"] == "m" and b["mag_kind"] == "k" and a["kind"] == "digit" and b["kind"] == "digit"
              and a["end_all"] == b["start"]):
            val = a["value"] + b["value"]
            variants = [("comp", b["end_num"])] + [(n, e) for n, e in b["variants"] if e > b["end_num"]]
            extra.append(dict(
                b, kind="comp", start=a["start"], num_text=masked[a["start"]:b["end_num"]],
                variants=variants, value=val, raw_value=val / 1e6, mag_kind="m",
                glued_before=a["glued_before"], covered=False, parts=(a, b),
            ))
    # Тройной бюджетный диапазон: «200-250-300» (верхняя граница = value)
    for a, b, c in zip(atoms, atoms[1:], atoms[2:]):
        if not (a["kind"] == "digit" and b["kind"] == "digit" and c["kind"] == "digit"):
            continue
        gap1 = masked[a["end_all"]:b["start"]]
        gap2 = masked[b["end_all"]:c["start"]]
        if not (RANGE_SEP_RE.match(gap1) and RANGE_SEP_RE.match(gap2)):
            continue
        a["in_range"] = b["in_range"] = c["in_range"] = True
        c["range_upper"] = True
        mk = c["mag_kind"] or b["mag_kind"] or a["mag_kind"]
        if mk:
            for node in (a, b, c):
                if not node["mag_kind"]:
                    node["value"] = node["raw_value"] * MULT[mk]
                    node["mag_kind"] = mk
        seen, uniq = set(), []
        for n, e in [("range3", c["end_num"])] + [(n, e) for n, e in c["variants"] if e >= c["end_num"]]:
            if e not in seen:
                seen.add(e)
                uniq.append(("range3" if e == c["end_num"] else n, e))
        extra.append(dict(
            c, kind="range", start=a["start"], num_text=masked[a["start"]:c["end_num"]],
            variants=uniq, in_range=True, range_upper=False, glued_before=a["glued_before"],
            covered=False, parts=(a, b, c), value=c["value"], raw_value=c["raw_value"],
            mag_kind=c["mag_kind"],
        ))
    return extra


def extract_from_text(text: str) -> list[dict]:
    masked = _mask(text)
    digits = _digit_mentions(text, masked)
    spans = [(d["start"], d["end_all"]) for d in digits]
    words = [w for w in _word_mentions(text, masked)
             if not any(s < w["end_all"] and w["start"] < e for s, e in spans)]
    atoms = sorted(digits + words, key=lambda d: (d["start"], d["end_all"]))
    extra = _compound_and_range(atoms, masked)
    for e in extra:
        for p in e["parts"]:
            p["covered"] = True
    atoms = [a for a in atoms if not a.get("bare_mag") or a["covered"]]
    allm = sorted(atoms + extra, key=lambda d: (d["start"], d["end_all"], d["kind"] in ("comp", "range")))
    for m in allm:
        tm = TAIL_RE.match(masked, m["end_all"])
        if tm:
            m["variants"] = list(m["variants"]) + [("tail", tm.end())]
        # «+ счетчики» и т.п. уже в TAIL; «5 О» / кириллическая О как хвост опечатки
        o_tail = re.match(r"\s?[Оо]$", masked[m["end_all"]:m["end_all"] + 2])
        if o_tail and m["kind"] == "digit":
            m["variants"] = list(m["variants"]) + [("tail", m["end_all"] + o_tail.end())]
        # хвост оферты «80?», «2.9?» — exact-match к target с «?»
        punct = re.match(r"[?!]+", masked[m["end_all"]:m["end_all"] + 3])
        if punct:
            m["variants"] = list(m["variants"]) + [("punct", m["end_all"] + punct.end())]
    return allm


@dataclass
class Candidate:
    chat_id: int | str
    message_id: int
    mention_id: int
    text: str
    variant: str
    start: int
    end: int
    num_text: str
    unit: str
    mag_kind: str
    cur_kind: str
    value: float
    raw_value: float
    kind: str = "digit"
    covered: bool = False
    in_range: bool = False
    range_upper: bool = False
    glued_before: bool = False
    glued_after: bool = False
    side: bool = False
    end_all: int = 0
    extra: dict = field(default_factory=dict)


def _mask(text: str) -> str:
    out = text
    for rx in _MASKS:
        out = rx.sub(lambda m: " " * len(m.group(0)), out)
    return out


def extract_candidates(dialog: list[dict], chat_id: int | str = "", buyer_only: bool = True) -> list[Candidate]:
    cands: list[Candidate] = []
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
                cands.append(Candidate(
                    chat_id=chat_id, message_id=mi, mention_id=mention_id, text=t, variant=name,
                    start=f["start"], end=e, num_text=f["num_text"], unit=f.get("unit", ""),
                    mag_kind=f["mag_kind"], cur_kind=f["cur_kind"], value=f["value"],
                    raw_value=f["raw_value"], kind=f["kind"], covered=f.get("covered", False),
                    in_range=f["in_range"], range_upper=f["range_upper"],
                    glued_before=f["glued_before"], glued_after=f["glued_after"], side=msg["side"],
                    end_all=f["end_all"],
                ))
            mention_id += 1
    return cands
