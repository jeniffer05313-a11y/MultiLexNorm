"""Script-view transforms for non-Latin lexical-normalization experiments.

The public interface intentionally stays small: model code should call
``transform_text`` for its internal training/inference view, then restore model
outputs with a lookup map before writing final task predictions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re
import unicodedata
from typing import Optional


SUPPORTED_LANGS = {"ko", "th", "ja", "vi"}
SUPPORTED_VARIANTS = {"native", "decompose", "latin", "safe"}

_HANGUL_BASE = 0xAC00
_HANGUL_END = 0xD7A3
_L_COUNT = 19
_V_COUNT = 21
_T_COUNT = 28
_N_COUNT = _V_COUNT * _T_COUNT

_KO_L_COMPAT = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
_KO_V_COMPAT = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
_KO_T_COMPAT = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
_KO_L_LATIN = [
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s",
    "ss", "ng", "j", "jj", "ch", "k", "t", "p", "h",
]
_KO_V_LATIN = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa",
    "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
]
_KO_T_LATIN = [
    "", "k", "kk", "ks", "n", "nj", "nh", "t", "l", "lk",
    "lm", "lb", "ls", "lt", "lp", "lh", "m", "p", "ps", "t",
    "ss", "ng", "j", "ch", "k", "t", "p", "h",
]

_TH_LATIN = {
    "ก": "k", "ข": "kh", "ฃ": "kh", "ค": "kh", "ฅ": "kh", "ฆ": "kh",
    "ง": "ng", "จ": "ch", "ฉ": "ch", "ช": "ch", "ซ": "s", "ฌ": "ch",
    "ญ": "y", "ฎ": "d", "ฏ": "t", "ฐ": "th", "ฑ": "th", "ฒ": "th",
    "ณ": "n", "ด": "d", "ต": "t", "ถ": "th", "ท": "th", "ธ": "th",
    "น": "n", "บ": "b", "ป": "p", "ผ": "ph", "ฝ": "f", "พ": "ph",
    "ฟ": "f", "ภ": "ph", "ม": "m", "ย": "y", "ร": "r", "ล": "l",
    "ว": "w", "ศ": "s", "ษ": "s", "ส": "s", "ห": "h", "ฬ": "l",
    "อ": "o", "ฮ": "h", "ะ": "a", "ั": "a", "า": "a", "ำ": "am",
    "ิ": "i", "ี": "i", "ึ": "ue", "ื": "ue", "ุ": "u", "ู": "u",
    "เ": "e", "แ": "ae", "โ": "o", "ใ": "ai", "ไ": "ai", "ๅ": "ue",
    "ๆ": "repeat", "ฯ": "paiyan", "์": "", "่": "", "้": "", "๊": "", "๋": "",
    "็": "", "ํ": "", "ฺ": "",
}

_KANA_LATIN = {
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo", "ら": "ra", "り": "ri",
    "る": "ru", "れ": "re", "ろ": "ro", "わ": "wa", "を": "wo",
    "ん": "n", "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "っ": "q", "ー": "-",
}
_KANA_DIGRAPHS = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "しゃ": "sha", "しゅ": "shu",
    "しょ": "sho", "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "にゃ": "nya",
    "にゅ": "nyu", "にょ": "nyo", "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo",
    "みゃ": "mya", "みゅ": "myu", "みょ": "myo", "りゃ": "rya", "りゅ": "ryu",
    "りょ": "ryo", "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo", "じゃ": "ja",
    "じゅ": "ju", "じょ": "jo", "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
}

_LATIN_SAFE_RE = re.compile(r"\s+")


def transform_text(text: str, lang: str, variant: str) -> str:
    """Return an internal model view for one token or text fragment.

    Variants:
    - ``native``: preserve the original script.
    - ``decompose``: expose sub-character marks where useful.
    - ``latin``: deterministic Latin proxy for Korean/Thai/kana; Vietnamese is
      kept in NFC because destructive diacritic stripping would lose signal.
    - ``safe``: conservative Unicode cleanup, mainly useful for Vietnamese.
    """

    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; choose from {sorted(SUPPORTED_VARIANTS)}")
    if lang not in SUPPORTED_LANGS:
        return _safe_normalize(text)
    if variant == "native":
        return text
    if variant == "safe":
        return _safe_normalize(text)
    if variant == "decompose":
        return _decompose(text, lang)
    if lang == "vi":
        return _safe_normalize(text)
    return _latinize(text, lang)


def transform_tokens(tokens: list[str], lang: str, variant: str) -> list[str]:
    return [transform_text(token, lang, variant) for token in tokens]


def build_restoration_map(records, lang: str, variant: str) -> dict[str, str]:
    """Map internal predictions back to the most frequent original-script norm."""

    counts: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        if record.get("lang") != lang:
            continue
        for raw, norm in zip(record.get("raw", []), record.get("norm", [])):
            target = norm if norm else raw
            view = transform_text(target, lang, variant)
            counts[view][target] += 1
    return {view: counter.most_common(1)[0][0] for view, counter in counts.items()}


def restore_text(
    text: str,
    raw: str,
    lang: str,
    variant: str,
    restoration_map: Optional[dict[str, str]] = None,
) -> str:
    """Restore an internal prediction to final submission text.

    Exact lookup is preferred. If the model already emitted native text, it is
    passed through. For unresolved non-native views we fall back to the raw token
    to avoid submitting romanized Korean/Thai/Japanese.
    """

    restoration_map = restoration_map or {}
    if text in restoration_map:
        return restoration_map[text]
    if variant in {"native", "safe"} or lang == "vi":
        return text
    if transform_text(raw, lang, variant) == text:
        return raw
    return raw


def restore_tokens(
    predictions: list[str],
    raw_tokens: list[str],
    lang: str,
    variant: str,
    restoration_map: Optional[dict[str, str]] = None,
) -> list[str]:
    return [
        restore_text(pred, raw, lang, variant, restoration_map)
        for pred, raw in zip(predictions, raw_tokens)
    ]


def _safe_normalize(text: str) -> str:
    return _LATIN_SAFE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def _decompose(text: str, lang: str) -> str:
    if lang == "ko":
        return " ".join(_decompose_hangul_char(ch, latin=False) for ch in text)
    if lang == "ja":
        return unicodedata.normalize("NFKC", text).translate(_KATAKANA_TO_HIRAGANA)
    return unicodedata.normalize("NFKD", text)


def _latinize(text: str, lang: str) -> str:
    if lang == "ko":
        return " ".join(_decompose_hangul_char(ch, latin=True) for ch in text)
    if lang == "th":
        return " ".join(_TH_LATIN.get(ch, ch) for ch in unicodedata.normalize("NFC", text))
    if lang == "ja":
        return _romanize_japanese(text)
    return _safe_normalize(text)


def _decompose_hangul_char(ch: str, latin: bool) -> str:
    code = ord(ch)
    if not (_HANGUL_BASE <= code <= _HANGUL_END):
        return ch
    syllable_index = code - _HANGUL_BASE
    l_index = syllable_index // _N_COUNT
    v_index = (syllable_index % _N_COUNT) // _T_COUNT
    t_index = syllable_index % _T_COUNT
    if latin:
        return _KO_L_LATIN[l_index] + _KO_V_LATIN[v_index] + _KO_T_LATIN[t_index]
    return "".join([_KO_L_COMPAT[l_index], _KO_V_COMPAT[v_index], _KO_T_COMPAT[t_index]])


def _romanize_japanese(text: str) -> str:
    hira = unicodedata.normalize("NFKC", text).translate(_KATAKANA_TO_HIRAGANA)
    out: list[str] = []
    i = 0
    while i < len(hira):
        pair = hira[i : i + 2]
        if pair in _KANA_DIGRAPHS:
            out.append(_KANA_DIGRAPHS[pair])
            i += 2
            continue
        out.append(_KANA_LATIN.get(hira[i], hira[i]))
        i += 1
    return " ".join(out)


_KATAKANA_TO_HIRAGANA = str.maketrans({
    chr(code): chr(code - 0x60)
    for code in range(0x30A1, 0x30F7)
})
