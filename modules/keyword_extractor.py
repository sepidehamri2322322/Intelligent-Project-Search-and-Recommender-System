# -*- coding: utf-8 -*-
import json
import os
from collections import Counter

from modules.text_utils import tokenize, is_meaningful_keyword, normalize
from modules.excel_loader import DEFAULT_TITLE_COLUMN, DEFAULT_ROW_ID_COLUMN, get_safe_title
from modules.fuzzy_utils import standardize_keywords_with_fuzzy


def is_llm_worthy(word: str) -> bool:
    if not is_meaningful_keyword(word):
        return False
    if word.isascii():
        return False
    return True


def build_concept_index(df, title_column=DEFAULT_TITLE_COLUMN, row_id_column=DEFAULT_ROW_ID_COLUMN):
    concept_index = {}
    for idx in df.index:
        title = df.loc[idx, title_column]
        safe_title = get_safe_title(str(title))
        row_id = df.loc[idx, row_id_column] if row_id_column in df.columns else idx
        
        raw_tokens = tokenize(safe_title)
        cleaned_tokens = standardize_keywords_with_fuzzy(raw_tokens, threshold=85)
        
        concept_index[str(row_id)] = {
            "title": safe_title,
            "tokens": sorted(set(cleaned_tokens)),
        }
    return concept_index


def get_unique_keywords(concept_index, filter_meaningful=True):
    all_tokens = []
    for entry in concept_index.values():
        all_tokens.extend(entry["tokens"])
    
    # اولویت‌بندی بر اساس بیشترین تکرار در کل دیتاست
    counter = Counter(all_tokens)
    sorted_by_freq = [word for word, freq in counter.most_common()]
    
    standardized_keywords = standardize_keywords_with_fuzzy(sorted_by_freq, threshold=88)

    if filter_meaningful:
        standardized_keywords = [w for w in standardized_keywords if is_llm_worthy(w)]
        
    return standardized_keywords


def save_concept_index(concept_index, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(concept_index, f, ensure_ascii=False, indent=2, sort_keys=True)


def save_all_keywords(keywords, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(keywords, f, ensure_ascii=False, indent=2)


def load_concept_index(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_keywords(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_and_save(df, ontology_dir, title_column=DEFAULT_TITLE_COLUMN, row_id_column=DEFAULT_ROW_ID_COLUMN):
    concept_index = build_concept_index(df, title_column, row_id_column)
    all_keywords = get_unique_keywords(concept_index, filter_meaningful=True)

    save_concept_index(concept_index, os.path.join(ontology_dir, "concept_index.json"))
    save_all_keywords(all_keywords, os.path.join(ontology_dir, "all_keywords.json"))

    return concept_index, all_keywords
