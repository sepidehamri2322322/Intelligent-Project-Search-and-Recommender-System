# -*- coding: utf-8 -*-
"""
excel_loader.py
مسئول فقط: خواندن اکسل، پاکسازی عنوان پروژه، اعتبارسنجی داده.
بدون LLM و بدون Ontology.
"""

import re
import pandas as pd

DEFAULT_TITLE_COLUMN = "عنوان پروژه"
DEFAULT_ROW_ID_COLUMN = "ردیف"
MAX_NORMAL_TITLE_LEN = 400


def clean_title(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    # حذف هر چیزی بعد از ... (عنوان‌های بریده‌شده‌ی خود فایل اکسل)
    text = re.split(r"\.\.\.+", text)[0]
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_projects(excel_path, title_column=DEFAULT_TITLE_COLUMN, sheet_name=0):
    print(f"در حال خواندن فایل اکسل از: {excel_path}")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    if title_column not in df.columns:
        raise ValueError(f"ستون {title_column} پیدا نشد\n{list(df.columns)}")

    df[title_column] = df[title_column].astype(str).apply(clean_title)
    return df


def find_abnormal_titles(df, title_column=DEFAULT_TITLE_COLUMN, max_len=MAX_NORMAL_TITLE_LEN):
    lengths = df[title_column].astype(str).apply(len)
    abnormal = lengths[lengths > max_len]
    return list(abnormal.items())


def warn_about_abnormal_titles(df, title_column=DEFAULT_TITLE_COLUMN, row_id_column=DEFAULT_ROW_ID_COLUMN):
    abnormal = find_abnormal_titles(df, title_column)
    if not abnormal:
        return abnormal

    rows = ", ".join(
        str(df.loc[i, row_id_column] if row_id_column in df.columns else i)
        for i, _ in abnormal
    )
    print(f"⚠ {len(abnormal)} عنوان طولانی/خراب پیدا شد: {rows}")
    return abnormal


def get_safe_title(text, max_len=MAX_NORMAL_TITLE_LEN):
    text = clean_title(text)
    if len(text) > max_len:
        text = text[:max_len]
    return text
