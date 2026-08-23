# -*- coding: utf-8 -*-
"""
ontology_relations.py (نسخه‌ی اصلاح‌شده با قابلیت رد کردن مترادف‌های نامرتبط)
"""

import json
import os

RELATION_TYPES = ["exactMatch", "narrowMatch", "broadMatch", "relatedMatch"]
DEFAULT_BATCH_SIZE = 4


def load_flat_ontology(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_relations_ontology(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_relations_ontology(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)


def _build_relation_prompt(batch: dict) -> str:
    lines = []
    for word, synonyms in batch.items():
        syn_str = ", ".join(synonyms)
        lines.append(f"- کلمه اصلی: «{word}»  |  مترادف‌های نامرتب: [{syn_str}]")
    words_block = "\n".join(lines)

    return (
        "تو یک متخصص هستی‌شناسی (Ontology) و طبقه‌بندی معنایی دقیق هستی. وسواس بالایی روی کیفیت داری "
        "و ترجیح می‌دهی یک مورد را رد کنی تا اینکه یک رابطه‌ی نادرست ثبت کنی.\n\n"
        "برای هر «کلمه اصلی»، مترادف‌های داده‌شده را دقیقاً بر اساس رابطه‌ی معنایی‌شان با کلمه‌ی اصلی، "
        "در یکی از این پنج دسته قرار بده:\n\n"
        "1. exactMatch: هم‌معنی کامل یا شکل دیگر نوشتاری همان مفهوم (مثلاً «ابزاردقیق» و «ابزار دقیق»)\n"
        "2. narrowMatch: مفهومی خاص‌تر و زیرمجموعه‌ی کلمه‌ی اصلی (مثلاً «آبیاری» -> «آبیاری قطره‌ای»)\n"
        "3. broadMatch: مفهومی کلی‌تر که کلمه‌ی اصلی زیرمجموعه‌ی آن است (مثلاً «آبیاری» -> «مدیریت منابع آب»)\n"
        "4. relatedMatch: مرتبط با موضوع کلمه‌ی اصلی ولی نه هم‌معنی، نه خاص‌تر، نه کلی‌تر (مثلاً «آبیاری» -> «زهکشی»)\n"
        "5. reject: هیچ ارتباط معنایی واقعی با کلمه‌ی اصلی ندارد و اشتباهاً به‌عنوان مترادف ثبت شده "
        "(مثلاً برای «مکانیزاسیون»، عبارت «آزمایشگاه های مکانیزم» چون معنای متفاوتی دارد و ربط مستقیم ندارد)\n\n"
        "مثال کامل:\n"
        "ورودی:\n"
        "- کلمه اصلی: «آبیاری»  |  مترادف‌های نامرتب: [آبیاری کشاورزی, آبیاری قطره‌ای, مدیریت منابع آب, زهکشی, رنگ‌آمیزی]\n"
        "خروجی (فقط JSON):\n"
        '{"آبیاری": {"exactMatch": ["آبیاری کشاورزی"], "narrowMatch": ["آبیاری قطره‌ای"], '
        '"broadMatch": ["مدیریت منابع آب"], "relatedMatch": ["زهکشی"], "reject": ["رنگ‌آمیزی"]}}\n\n'
        f"ورودی واقعی:\n{words_block}\n\n"
        "قوانین مهم:\n"
        "1. هر مترادف باید دقیقاً در یکی از پنج دسته قرار بگیرد، نه بیشتر.\n"
        "2. اگر در تشخیص رابطه‌ی دقیق شک داری ولی می‌دانی مرتبط است، آن را در relatedMatch بگذار.\n"
        "3. اگر واقعاً هیچ ارتباط معنایی منطقی وجود ندارد، حتماً آن را در reject بگذار؛ آن را حذف یا نادیده نگیر "
        "(چون باید در گزارش نهایی هم دیده شود).\n"
        "4. کلیدهای خروجی باید دقیقاً همان کلمات اصلی ورودی باشند.\n"
        "5. هیچ متن یا توضیح اضافه‌ای خارج از JSON ننویس.\n\n"
        "خروجی JSON:"
    )


def _generate(prompt: str, model, tokenizer, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": prompt}]
    chat_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def _parse_json_object(raw: str) -> dict:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {}
    try:
        parsed = json.loads(raw[start: end + 1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _validate_classification(word: str, synonyms: list, classified) -> dict:
    """
    هر مترادف اصلی باید دقیقاً یک بار در خروجی نهایی دیده شود:
    یا در یکی از چهار رابطه‌ی معتبر (exactMatch/narrowMatch/broadMatch/relatedMatch)،
    یا در reject (که در فایل نهایی ذخیره می‌شود ولی موقع جست‌وجو استفاده نمی‌شود).
    هر مترادفی که مدل اصلاً طبقه‌بندی نکرده باشد (نه در رابطه، نه در reject)،
    برای ایمنی به‌جای گم شدن، در relatedMatch قرار می‌گیرد.
    """
    all_types = RELATION_TYPES + ["reject"]
    result = {rel: [] for rel in all_types}

    if isinstance(classified, dict):
        for rel in all_types:
            values = classified.get(rel, [])
            if isinstance(values, list):
                for v in values:
                    if isinstance(v, str) and v.strip() in synonyms:
                        result[rel].append(v.strip())

    already_placed = {v for values in result.values() for v in values}
    for syn in synonyms:
        if syn not in already_placed:
            result["relatedMatch"].append(syn)

    return result


def classify_ontology_relations(
        flat_ontology_path: str,
        relations_output_path: str,
        model,
        tokenizer,
        batch_size: int = DEFAULT_BATCH_SIZE,
        save_every_batches: int = 10,
        limit: int = None,
):
    flat_ontology = load_flat_ontology(flat_ontology_path)
    relations_ontology = load_relations_ontology(relations_output_path)

    candidates = {w: syns for w, syns in flat_ontology.items() if w not in relations_ontology}

    if limit:
        candidates = dict(list(candidates.items())[:limit])

    print(f"تعداد کلمات باقی‌مانده برای طبقه‌بندی: {len(candidates)}")
    items = list(candidates.items())
    batches = [dict(items[i: i + batch_size]) for i in range(0, len(items), batch_size)]

    total_rejected = 0
    for b_idx, batch in enumerate(batches, start=1):
        prompt = _build_relation_prompt(batch)
        raw = _generate(prompt, model, tokenizer, max_new_tokens=140 * len(batch) + 50)
        parsed = _parse_json_object(raw)

        for word, synonyms in batch.items():
            classified = parsed.get(word, {})
            relations_ontology[word] = _validate_classification(word, synonyms, classified)
            rejected = relations_ontology[word]["reject"]
            total_rejected += len(rejected)
            display = {k: v for k, v in relations_ontology[word].items() if v}
            print(f"  '{word}' -> {display}")

        print(f"[دسته {b_idx}/{len(batches)}] {len(batch)} کلمه طبقه‌بندی شد")

        if b_idx % save_every_batches == 0:
            save_relations_ontology(relations_ontology, relations_output_path)

    save_relations_ontology(relations_ontology, relations_output_path)
    print(f"\nآنتولوژی رابطه‌محور ذخیره شد در: {relations_output_path}")
    print(f"تعداد کل کلمات طبقه‌بندی‌شده: {len(relations_ontology)}")
    print(f"تعداد کل مترادف‌های رد‌شده (reject): {total_rejected}")
    return relations_ontology
