
# -*- coding: utf-8 -*-
import re
import unicodedata

_CHAR_MAP = {
    "ي": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "أ": "ا", "إ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ی",
    "\u200c": "",   # نیم‌فاصله حذف می‌شود، نه تبدیل به فاصله — "قطره‌ای" باید "قطرهای" بماند، نه دو کلمه شود
    "\u200f": "", "\u200e": "", "\u200b": "",
}
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_ARABIC_PUNCT = re.compile(r"[،؛؟٪ـ]")
_NON_WORD = re.compile(r"[^\u0600-\u06FF0-9a-zA-Z\s]")
_MULTI_SPACE = re.compile(r"\s+")

_MOSTLY_DIGITS = re.compile(r"^[0-9]+[a-zA-Zا-ی]{0,3}$|^[a-zA-Zا-ی]{0,3}[0-9]+$")

DOMAIN_SHORT_WORDS = {"سد", "چاه", "برق", "نفت", "گاز", "آب", "مس"}

_SUFFIXES = ["های", "هایی", "ها", "ات", "یی", "ی"]
_MIN_STEM_LEN = 3


def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)   # <-- این خط جدید، اول از همه
    for src, dst in _CHAR_MAP.items():
        text = text.replace(src, dst)
    text = _DIACRITICS.sub("", text)
    text = _ARABIC_PUNCT.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


def stem(word: str) -> str:
    if word in DOMAIN_SHORT_WORDS:
        return word
    for suffix in sorted(_SUFFIXES, key=len, reverse=True):
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM_LEN:
            return word[: -len(suffix)]
    return word


def is_meaningful_keyword(word: str) -> bool:
    if word in DOMAIN_SHORT_WORDS:
        return True
    if not word or len(word) < 2:
        return False
    if _MOSTLY_DIGITS.match(word):
        return False
    return True


def tokenize(text: str, remove_stopwords: bool = False, apply_stemming: bool = True) -> list:
    text = normalize(text)
    if not text:
        return []
    tokens = text.split(" ")
    tokens = [t for t in tokens if is_meaningful_keyword(t)]
    if apply_stemming:
        tokens = [stem(t) for t in tokens]
        tokens = [t for t in tokens if is_meaningful_keyword(t)]
    return tokens


def extract_keywords(text: str) -> list:
    return sorted(set(tokenize(text)))