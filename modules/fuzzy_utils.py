
# -*- coding: utf-8 -*-
from rapidfuzz import process, fuzz

def standardize_keywords_with_fuzzy(keywords: list, threshold: int = 85) -> list:
    """
    لیستی از کلمات را دریافت می‌کند و اگر کلماتی شباهت املایی بسیار بالایی
    (بالای آستانه مشخص شده) به هم داشته باشند، آن‌ها را یکدست می‌کند
    تا غلط‌های املایی جزئی و جابجایی حروف اصلاح شوند.
    """
    if not keywords:
        return []

    standardized = []
    seen = set()

    # مرتب‌سازی برای اینکه کلمات مرجع ثابت بمانند
    sorted_words = sorted(keywords, key=len, reverse=True)

    for word in sorted_words:
        if not standardized:
            standardized.append(word)
            seen.add(word)
            continue

        # بررسی شباهت فازی با کلماتِ قبلاً تاییدشده
        match = process.extractOne(word, standardized, scorer=fuzz.ratio)
        
        if match and match[1] >= threshold:
            # کلمه مشابه وجود دارد، پس از همان کلمه استاندارد قبلی استفاده می‌کنیم
            continue
        else:
            standardized.append(word)
            seen.add(word)

    return standardized