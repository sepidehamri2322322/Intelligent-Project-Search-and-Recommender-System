# -*- coding: utf-8 -*-
"""
اسکریپت یک‌بارمصرف برای «بذرزنی» (seed) آنتولوژی با معادل انگلیسیِ
پرتکرارترین کلمات/عبارات فارسیِ موجود در دیتاست پروژه‌ها.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))

from modules.hybrid_search import SmartProjectSearchEngine
from modules.groq_ontology import check_existing_word, save_word_to_ontology

EXCEL_PATH = "data/Prjlist.xlsx"
ONTOLOGY_PATH = "ontology/ontology_relations.json"
REVIEW_LOG_PATH = "ontology/seed_review_log.jsonl"
ENV_PATH = Path(__file__).resolve().parent / "key_groke.env"

load_dotenv(ENV_PATH)

_PERSIAN_RE = re.compile(r'[\u0600-\u06FF]')

MODEL_BY_PROVIDER = {
    "groq": "openai/gpt-oss-120b",
    "cerebras": "gpt-oss-120b",
}


def get_client(provider: str):
    if provider == "cerebras":
        from cerebras.cloud.sdk import Cerebras
        key = os.environ.get("CEREBRAS_API_KEY")
        if not key:
            raise RuntimeError(
                f"CEREBRAS_API_KEY در {ENV_PATH.name} پیدا نشد. "
                "یک کلید از cloud.cerebras.ai بگیر و به فایل اضافه کن."
            )
        return Cerebras(api_key=key)
    else:
        from groq import Groq
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(f"GROQ_API_KEY در {ENV_PATH.name} پیدا نشد.")
        return Groq(api_key=key)


def generate_relations_batch(words: list, client, model_name: str, batch_size: int = 10) -> dict:
    all_results = {}

    for start in range(0, len(words), batch_size):
        chunk = words[start:start + batch_size]
        words_list_str = "\n".join(f"- {w}" for w in chunk)

        prompt = f"""تو یک متخصص اصطلاحات علمی و فنی به دو زبان فارسی و انگلیسی هستی.

برای هر یک از عبارت‌های زیر (هرکدام می‌تواند فارسی یا انگلیسی باشد)،
معادل‌ها و اصطلاحات مرتبط را هم در همان زبان و هم در زبان مقابل تولید کن.

عبارت‌ها:
{words_list_str}

فقط یک JSON معتبر برگردان که کلید هر ورودی، دقیقاً همان عبارت باشد
(بدون هیچ تغییری) و مقدارش دقیقاً این ساختار را داشته باشد:

{{
  "عبارت اول": {{"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []}},
  "عبارت دوم": {{"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []}}
}}

قوانین:
- exactMatch باید معادل دقیق در زبان مقابل را داشته باشد
- فقط JSON، توضیح اضافه ننویس
- هر لیست حداکثر ۳ مورد
- خود عبارت را در لیست‌ها تکرار نکن
- دقیقاً به همان تعداد عبارتی که دادم، کلید در خروجی بگذار
"""
        try:
            response = client.chat.completions.create(
                model=model_name,
                temperature=0,
                max_completion_tokens=1800,
                reasoning_effort="low",
                messages=[
                    {"role": "system", "content": "You generate bilingual ontology relations for a batch of terms."},
                    {"role": "user", "content": prompt},
                ],
            )
            answer = response.choices[0].message.content.strip()
            answer = re.sub(r"^```json|^```|```$", "", answer, flags=re.MULTILINE).strip()
            batch_result = json.loads(answer)

            for w in chunk:
                all_results[w] = batch_result.get(w, {
                    "exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []
                })

        except Exception as e:
            for w in chunk:
                all_results[w] = {"_error": f"خطا در batch: {type(e).__name__}: {e}"}

    return all_results


def build_candidates(engine, min_count_unigram, min_count_bigram):
    df = pd.read_excel(EXCEL_PATH)
    titles = df['عنوان پروژه'].astype(str)

    unigram_counts = Counter()
    bigram_counts = Counter()
    for t in titles:
        norm = engine.normalize_persian(t)
        words = re.findall(r'[\w\u0600-\u06FF]{3,}', norm)
        for w in set(words):
            unigram_counts[w] += 1
        seen_bigrams = set()
        for a, b in zip(words, words[1:]):
            bg = f"{a} {b}"
            if bg not in seen_bigrams:
                seen_bigrams.add(bg)
                bigram_counts[bg] += 1

    unigrams = [w for w, c in unigram_counts.items()
                if c >= min_count_unigram and _PERSIAN_RE.search(w)]
    bigrams = [w for w, c in bigram_counts.items()
               if c >= min_count_bigram and _PERSIAN_RE.search(w)]

    return bigrams, unigrams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["groq", "cerebras"], default="groq")
    ap.add_argument("--min-count-unigram", type=int, default=5)
    ap.add_argument("--min-count-bigram", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--delay", type=float, default=2.0)
    args = ap.parse_args()

    engine = SmartProjectSearchEngine(excel_path=EXCEL_PATH, ontology_json_path=ONTOLOGY_PATH)
    bigrams, unigrams = build_candidates(engine, args.min_count_unigram, args.min_count_bigram)

    todo = [w for w in (bigrams + unigrams) if check_existing_word(ONTOLOGY_PATH, w) is None]

    print(f"provider: {args.provider} | model: {MODEL_BY_PROVIDER[args.provider]} | batch-size: {args.batch_size}")
    print(f"بایگرام‌های واجد شرایط: {len(bigrams)}")
    print(f"یونیگرام‌های واجد شرایط: {len(unigrams)}")
    print(f"مجموع بعد از حذف موارد از‌قبل‌موجود در آنتولوژی: {len(todo)}")

    if args.limit:
        todo = todo[:args.limit]
        print(f"(محدود شد به {len(todo)} مورد برای این اجرا)")

    if args.dry_run:
        print("dry-run: چیزی ذخیره نشد.")
        return

    client = get_client(args.provider)
    model_name = MODEL_BY_PROVIDER[args.provider]
    Path(ONTOLOGY_PATH).parent.mkdir(parents=True, exist_ok=True)
    review_log = open(REVIEW_LOG_PATH, "a", encoding="utf-8")

    saved, empty, errors = 0, 0, 0
    consecutive_batch_failures = 0
    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]

    for b_idx, batch in enumerate(batches, 1):
        results = None
        for attempt in range(3):
            results = generate_relations_batch(batch, client, model_name, batch_size=len(batch))
            batch_ok = all(not r.get("_error") for r in results.values())
            if batch_ok:
                break
            wait = 5 * (2 ** attempt)
            print(f"[دسته {b_idx}/{len(batches)}] تلاش {attempt+1} ناموفق، {wait}s صبر می‌کنم...")
            time.sleep(wait)

        batch_ok = all(not r.get("_error") for r in results.values())
        if not batch_ok:
            consecutive_batch_failures += 1
            errors += len(batch)
            sample_err = next((r.get("_error") for r in results.values() if r.get("_error")), "نامشخص")
            print(f"[دسته {b_idx}/{len(batches)}] خطا برای کل دسته ({len(batch)} کلمه): {sample_err}")

            if consecutive_batch_failures >= 3:
                print(
                    "\n۳ دسته‌ی پیاپی حتی بعد از retry شکست خوردن — احتمالاً quota روزانه‌ی "
                    f"{args.provider} تمام شده یا مشکل تنظیمات (کلید/مدل) هست.\n"
                    "بعداً با همین دستور دوباره اجرا کن، یا provider را با --provider عوض کن."
                )
                break
            time.sleep(args.delay)
            continue

        consecutive_batch_failures = 0
        for word, relations in results.items():
            has_any = any(relations.get(k) for k in
                          ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"])
            if not has_any:
                empty += 1
                print(f"[دسته {b_idx}/{len(batches)}] خالی  {word}")
                continue

            result = save_word_to_ontology(
                ONTOLOGY_PATH, word, relations,
                ask_confirmation=False, overwrite=False, vocab=engine.vocab
            )
            saved += 1
            review_log.write(json.dumps({"word": word, "result": result}, ensure_ascii=False) + "\n")

        review_log.flush()
        print(f"[دسته {b_idx}/{len(batches)}] پردازش شد ({len(batch)} کلمه)")
        time.sleep(args.delay)

    review_log.close()
    print(f"\nپایان. ذخیره‌شده: {saved} | بدون‌نتیجه: {empty} | خطا: {errors}")
    print(f"برای بازبینی، فایل {REVIEW_LOG_PATH} را ببین.")


if __name__ == "__main__":
    main()