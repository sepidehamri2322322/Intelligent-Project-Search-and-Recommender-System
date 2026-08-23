# -*- coding: utf-8 -*-
"""
ontology_updater.py
یک نقطه‌ی ورود مجزا و قابل استفاده‌ی مجدد برای زمانی که فایل اکسل به‌روزرسانی می‌شود.
این ماژول:
1. فایل اکسل جدید را می‌خواند (حتی اگر ردیف‌های تازه اضافه شده باشند)
2. فقط پروژه‌ها و کلمات کلیدی «جدید» را نسبت به اجرای قبلی تشخیص می‌دهد
3. مدل زبانی را فقط برای کلمات کلیدی جدید صدا می‌زند (نه کل مجموعه از اول)
4. آنتولوژی و نمایه‌ی مفاهیم قبلی را تکمیل می‌کند، نه بازنویسی از صفر

می‌توان این تابع را هر وقت فایل اکسل به‌روز شد، مستقل و جداگانه فراخوانی کرد.
"""

import os

from modules.excel_loader import load_projects, warn_about_abnormal_titles, DEFAULT_TITLE_COLUMN
from modules.keyword_extractor import build_and_save, load_concept_index, load_all_keywords
from modules.synonym_generator import (
    load_model,
    build_or_update_ontology,
    load_ontology,
    DEFAULT_BATCH_SIZE,
)


def _load_previous_row_ids(ontology_dir: str) -> set:
    """شناسه‌ی پروژه‌هایی که در اجرای قبلی قبلاً پردازش شده‌اند را برمی‌گرداند."""
    concept_index_path = os.path.join(ontology_dir, "concept_index.json")
    if not os.path.exists(concept_index_path):
        return set()
    try:
        previous_index = load_concept_index(concept_index_path)
        return set(previous_index.keys())
    except Exception:
        return set()


def _load_previous_keywords(ontology_dir: str) -> set:
    """کلمات کلیدی‌ای که در اجرای قبلی قبلاً استخراج شده‌اند را برمی‌گرداند."""
    all_keywords_path = os.path.join(ontology_dir, "all_keywords.json")
    if not os.path.exists(all_keywords_path):
        return set()
    try:
        return set(load_all_keywords(all_keywords_path))
    except Exception:
        return set()


def update_ontology(
        excel_path: str,
        ontology_dir: str,
        model=None,
        tokenizer=None,
        title_column: str = DEFAULT_TITLE_COLUMN,
        batch_size: int = DEFAULT_BATCH_SIZE,
        limit: int = None,
):
    """
    نقطه‌ی ورود اصلی برای به‌روزرسانی آنتولوژی از یک فایل اکسل (که ممکن است جدید یا به‌روزشده باشد).

    قابل فراخوانی هر بار که داده‌ی جدید اضافه می‌شود، بدون نیاز به پردازش دوباره‌ی
    داده‌های قبلی. فقط ردیف‌ها/کلمات جدید پردازش می‌شوند.

    پارامترها:
        excel_path: مسیر فایل اکسل (نسخه‌ی جدید یا به‌روزشده)
        ontology_dir: پوشه‌ای که concept_index.json / all_keywords.json / ontology.json در آن هستند
        model, tokenizer: در صورت از قبل لود بودن مدل، برای جلوگیری از لود مجدد پاس داده شوند
        title_column: نام ستون عنوان در اکسل
        batch_size: اندازه‌ی دسته برای فراخوانی مدل
        limit: سقف تعداد کلمات جدیدی که در این اجرا پردازش شوند (برای تست یا کنترل هزینه)

    خروجی:
        دیکشنری شامل concept_index، all_keywords، ontology، و یک گزارش (report)
        از تعداد پروژه‌ها/کلمات جدیدی که در این اجرا کشف و پردازش شده‌اند.
    """
    os.makedirs(ontology_dir, exist_ok=True)

    print("=== وضعیت قبل از به‌روزرسانی ===")
    previous_row_ids = _load_previous_row_ids(ontology_dir)
    previous_keywords = _load_previous_keywords(ontology_dir)
    previous_ontology = load_ontology(os.path.join(ontology_dir, "ontology.json"))
    print(f"پروژه‌های ثبت‌شده از قبل: {len(previous_row_ids)}")
    print(f"کلمات کلیدی ثبت‌شده از قبل: {len(previous_keywords)}")
    print(f"کلمات دارای مترادف در آنتولوژی: {len(previous_ontology)}")

    print("\n=== مرحله ۱: خواندن فایل اکسل (نسخه‌ی فعلی) ===")
    df = load_projects(excel_path, title_column=title_column)
    warn_about_abnormal_titles(df, title_column=title_column)

    print("\n=== مرحله ۲: بازسازی نمایه‌ی مفاهیم و کلمات کلیدی ===")
    # این مرحله ارزان است (بدون LLM)، پس همیشه از نو محاسبه می‌شود
    # تا هم ردیف‌های جدید هم ردیف‌های تغییر‌کرده به‌درستی به‌روزرسانی شوند.
    concept_index, all_keywords = build_and_save(df, ontology_dir, title_column=title_column)

    new_row_ids = set(concept_index.keys()) - previous_row_ids
    new_keywords = set(all_keywords) - previous_keywords

    print(f"پروژه‌های جدید نسبت به اجرای قبلی: {len(new_row_ids)}")
    print(f"کلمات کلیدی جدید نسبت به اجرای قبلی: {len(new_keywords)}")

    if not new_keywords and previous_ontology:
        print("\nهیچ کلمه‌ی کلیدی جدیدی برای پردازش با مدل وجود ندارد. آنتولوژی به‌روز است.")
        return {
            "concept_index": concept_index,
            "all_keywords": all_keywords,
            "ontology": previous_ontology,
            "report": {
                "new_projects": len(new_row_ids),
                "new_keywords": len(new_keywords),
                "processed_by_llm": 0,
            },
        }

    print("\n=== مرحله ۳: تکمیل آنتولوژی فقط برای کلمات جدید ===")
    if model is None or tokenizer is None:
        model, tokenizer = load_model()

    ontology_path = os.path.join(ontology_dir, "ontology.json")
    # build_or_update_ontology به‌طور خودکار کلمات موجود در ontology.json را رد می‌کند
    # و فقط کلمات جدید را با مدل پردازش می‌کند.
    ontology = build_or_update_ontology(
        all_keywords,
        ontology_path,
        model,
        tokenizer,
        concept_index=concept_index,
        batch_size=batch_size,
        limit=limit,
    )

    processed_count = len(ontology) - len(previous_ontology)

    print("\n=== به‌روزرسانی تمام شد ✅ ===")
    print(f"تعداد کلماتی که در این اجرا واقعاً با مدل پردازش شدند: {max(processed_count, 0)}")

    return {
        "concept_index": concept_index,
        "all_keywords": all_keywords,
        "ontology": ontology,
        "report": {
            "new_projects": len(new_row_ids),
            "new_keywords": len(new_keywords),
            "processed_by_llm": max(processed_count, 0),
        },
    }
