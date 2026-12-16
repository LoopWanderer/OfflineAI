"""numbers_ja.py -- Japanese numbers as words, for the voice (KI-234).

XTTS writes numbers out as words in six of its languages, but not in Japanese: "3500円"
reached the voice as it stands and came out as gibberish, while 三千五百円 is spoken right.
So `say_numbers` writes every number in digits the way it is read: in kanji, which the
voice's own reading step turns into the right sounds (三百 -> sanbyaku), and in kana where
that step gets the word wrong (四月 -> shigatsu, 九時 -> kuji, 三本 -> sanbon).
Nothing else in the text changes.
"""

from __future__ import annotations

import re
import unicodedata

_DIGITS = "〇一二三四五六七八九"
_SMALL_UNITS = ("", "十", "百", "千")
_BIG_UNITS = ("", "万", "億", "兆")


def in_kanji(number: int) -> str:
    """3500 -> 三千五百. A number beyond 10^16 is read digit by digit."""
    if number == 0:
        return "零"
    if number >= 10 ** 16:
        return _digit_by_digit(str(number))
    words = ""
    for power in range(3, -1, -1):
        group = number // 10 ** (4 * power) % 10 ** 4
        if not group:
            continue
        for place in range(3, -1, -1):
            digit = group // 10 ** place % 10
            if digit:
                # 千, not 一千, but 一千万
                one = digit == 1 and place and not (place == 3 and power)
                words += ("" if one else _DIGITS[digit]) + _SMALL_UNITS[place]
        words += _BIG_UNITS[power]
    return words


# Below, in kana, what the voice's reading step gets wrong in kanji: chosen by trying all the
# spellings on it (cutlet), which is why a few are in katakana. It splits "ろっぷん" in two.
_DAYS = {1: "ついたち", 2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか", 6: "むいか", 7: "なのか", 8: "ようか",
         9: "ここのか", 10: "とおか", 14: "じゅうよっか", 20: "ハツカ", 24: "にじゅうよっか"}
_MONTHS = {4: "しがつ", 7: "しちがつ", 9: "くがつ"}
_FLOORS = {1: "いっかい", 3: "さんがい", 6: "ろっかい", 8: "はっかい", 0: "じゅっかい"}
_YEARS_OLD = {1: "いっさい", 8: "はっさい", 0: "じゅっさい"}
_MONTHS_LONG = {1: "いっかげつ", 6: "ろっかげつ", 8: "はっかげつ", 0: "じゅっかげつ"}
# Counter -> how it sounds together with a last digit (0: a whole ten).
_COUNTERS = {
    "分": {1: "いっぷん", 3: "さんぷん", 4: "よんぷん", 6: "ろっぷン", 8: "ハップン", 0: "じゅっぷん"},
    "本": {1: "いっぽん", 2: "にほん", 3: "さんぼん", 4: "よんほん", 5: "ごほん", 6: "ろっぽん", 7: "ななほん",
          8: "はっぽん", 9: "きゅうほん", 0: "じゅっぽん"},
    "匹": {1: "いっぴき", 3: "さんびき", 6: "ろっぴき", 8: "はっぴき", 0: "じゅっぴき"},
    "杯": {1: "いっぱい", 2: "にはい", 4: "よんはい", 5: "ごはい", 6: "ろっぱい", 7: "ななはい", 8: "はっぱい",
          9: "きゅうはい", 0: "じゅっぱイ"},
    "回": {last: said for last, said in _FLOORS.items() if last != 3},
    "階": _FLOORS,
    "個": {1: "いっこ", 6: "ろっこ", 8: "ハッコ", 0: "じゅっこ"},
    "歳": _YEARS_OLD, "才": _YEARS_OLD,
    "冊": {1: "いっさつ", 8: "ハッサツ", 0: "じゅっさつ"},
    "週": {1: "いっしゅう", 8: "はっしゅう", 0: "じゅっしゅう"},
    "か月": _MONTHS_LONG, "ヶ月": _MONTHS_LONG, "カ月": _MONTHS_LONG, "ヵ月": _MONTHS_LONG, "ケ月": _MONTHS_LONG,
    "人": {4: "よにん"}, "年": {4: "よねん"}, "円": {4: "よえん"},
    "つ": {4: "よっつ", 6: "むっつ", 8: "やっつ"},
    "時": {4: "よじ", 7: "しちじ", 9: "くじ"},
}
_MONEY = {"¥": "円", "￥": "円", "$": "ドル", "＄": "ドル", "€": "ユーロ", "£": "ポンド", "￡": "ポンド"}

_D = r"[0-9]"
_NUMBER = rf"{_D}{{1,3}}(?:,{_D}{{3}})+(?!{_D})|{_D}+"
_DATE_RE = re.compile(rf"(?<![\d/.-])({_D}{{4}})([/-])({_D}{{1,2}})\2({_D}{{1,2}})(?![\d/-])")
_CLOCK_RE = re.compile(rf"(?<![\d:])({_D}{{1,2}}):({_D}{{2}})(?::{_D}{{2}})?(?![\d:])")
_MONTH_RE = re.compile(rf"(?<!\d)({_D}{{1,2}})月(?:({_D}{{1,2}})日)?")
_DAY_RE = re.compile(rf"(?<![\d.,])({_D}{{1,2}})日(?!本)")
_MONEY_RE = re.compile(rf"([¥￥$＄€£￡])\s*((?:{_NUMBER})(?:\.{_D}+)?)([万億兆]?)")
_RANGE_RE = re.compile(rf"({_NUMBER})\s*[~〜～]\s*({_NUMBER})")
_CODE_RE = re.compile(rf"(?<!\d)({_D}+(?:-{_D}+)+)(?!\d)")  # a telephone or post code, or "2-3"
_COUNTED_RE = re.compile(rf"(?<![\d.,])({_NUMBER})({'|'.join(_COUNTERS)})(?!の{_D})")  # not "4分の1"
_PLAIN_RE = re.compile(rf"([-−－+＋]?)(?<!\d)({_NUMBER})((?:\.{_D}+)*)\s*([%％℃]?)")


def _value(digits: str) -> int:
    return int(digits.replace(",", ""))


def _digit_by_digit(digits: str) -> str:
    return "".join("ゼロ" if d == "0" else _DIGITS[int(d)] for d in digits if d.isdigit())


def _read(digits: str) -> str:
    """A whole number; one with a leading zero ("090", "007") digit by digit."""
    return _digit_by_digit(digits) if len(digits) > 1 and digits[0] == "0" else in_kanji(_value(digits))


def _code(match: "re.Match[str]") -> str:
    parts = match[1].split("-")
    if len(parts) == 2 and all(len(p) < 3 or len(p) == 4 for p in parts) and not any(p[0] == "0" for p in parts):
        return _from_to(*parts)  # "2-3日", "1990-2000年"
    return "の".join(_digit_by_digit(part) for part in parts)


def _from_to(first: str, last: str) -> str:
    """"2〜3" is "two, three", "10〜15" is "ten to fifteen"."""
    if len(first) == len(last) == 1 and int(last) == int(first) + 1:
        return f"{_DIGITS[int(first)]}、{_DIGITS[int(last)]}"
    return f"{first}から{last}"


def _month_and_day(match: "re.Match[str]") -> str:
    month, day = int(match[1]), int(match[2] or 0)
    said = _MONTHS.get(month) or f"{in_kanji(month)}月"
    return said + ((_DAYS.get(day) or f"{in_kanji(day)}日") if match[2] else "")


def _counted(match: "re.Match[str]") -> str:
    number, counter = _value(match[1]), match[2]
    sounds, last = _COUNTERS[counter], number % 10
    if counter in "歳才" and number == 20:
        return "はたち"
    if match[1][0] == "0" or last not in sounds or number % 100 == 0:
        return (_read(match[1]) if number else "零" if counter == "時" else "ゼロ") + counter
    if last == 0:
        return in_kanji(number)[:-1] + sounds[0]  # 三十分 -> 三 + じゅっぷん
    return (in_kanji(number - last) if number >= 10 else "") + sounds[last]


def _plain(match: "re.Match[str]") -> str:
    sign, whole, rest, unit = match.groups()
    said = "ゼロ" if whole == "0" and not rest else _read(whole)
    for part in rest.split(".")[1:]:
        said += "点" + (_digit_by_digit(part) if rest.count(".") == 1 else _read(part))
    before = {"": "", "+": "プラス", "＋": "プラス"}.get(sign, "マイナス")
    return before + said + {"%": "パーセント", "％": "パーセント", "℃": "度"}.get(unit, "")


def say_numbers(text: str) -> str:
    """`text` with its numbers in digits written as words."""
    if not re.search(r"\d", text):
        return text
    # Full-width digits, and the signs between them, as ordinary ones.
    text = re.sub(r"[０-９]+(?:[，．：／][０-９]+)*", lambda m: unicodedata.normalize("NFKC", m[0]), text)
    text = _DATE_RE.sub(lambda m: f"{m[1]}年{int(m[3])}月{int(m[4])}日", text)
    text = _CLOCK_RE.sub(lambda m: f"{int(m[1])}時" + (f"{int(m[2])}分" if int(m[2]) else ""), text)
    text = _MONEY_RE.sub(lambda m: f"{m[2]}{m[3]}{_MONEY[m[1]]}", text)
    text = _RANGE_RE.sub(lambda m: _from_to(m[1], m[2]), text)
    text = _CODE_RE.sub(_code, text)
    text = _MONTH_RE.sub(_month_and_day, text)
    text = _DAY_RE.sub(lambda m: (_DAYS.get(int(m[1])) if int(m[1]) > 1 else None) or f"{in_kanji(int(m[1]))}日", text)
    text = _COUNTED_RE.sub(_counted, text)
    return _PLAIN_RE.sub(_plain, text)
