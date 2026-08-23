# -*- coding: utf-8 -*-
"""
ontology_pipeline.py
فقط ماژول‌ها را به ترتیب درست صدا می‌زند:
Excel -> keyword_extractor -> synonym_generator -> ontology.json
"""

import os

from modules.excel_loader import load_projects, warn_about_abnormal_titles, DEFAULT_TITLE_COLUMN
from modules.keyword_extractor import build_and_save
from modules.synonym_generator import load_model, build_or_update_ontology


def build_ontology_pipeline(
        excel_path: str,
        ontology_dir: str,
        model=None,
        tokenizer=None,
        title_column: str = DEFAULT_TITLE_COLUMN,
        limit: int = None,
):
    print("=== مرحله ۱: خواندن فایل اکسل ===")
    df = load_projects(excel_path, title_column=title_column)
    warn_about_abnormal_titles(df, title_column=title_column)

    print("\n=== مرحله ۲: استخراج کلمات کلیدی ===")
    concept_index, all_keywords = build_and_save(df, ontology_dir, title_column=title_column)
    print(f"تعداد پروژه‌ها: {len(concept_index)}")
    print(f"تعداد کلمات کلیدی: {len(all_keywords)}")

    print("\n=== مرحله ۳: ساخت آنتولوژی با LLM ===")
    if model is None or tokenizer is None:
        model, tokenizer = load_model()

    ontology_path = os.path.join(ontology_dir, "ontology.json")
    ontology = build_or_update_ontology(
        all_keywords,
        ontology_path,
        model,
        tokenizer,
        concept_index=concept_index,   # <-- خط جدید: پاس دادن context واقعی
        limit=limit,
    )

    print("\n=== تمام شد ✅ ===")
    return concept_index, all_keywords, ontology
