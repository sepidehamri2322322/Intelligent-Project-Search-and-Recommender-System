# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd
from modules.hybrid_search import SmartProjectSearchEngine

def main():
    BASE_DIR = Path(__file__).resolve().parent
    EXCEL_PATH = BASE_DIR / "data" / "Prjlist.xlsx"
    ONTOLOGY_JSON_PATH = BASE_DIR / "ontology" / "ontology_relations.json"

    print("=" * 60)
    print("🚀 در حال راه‌اندازی سیستم جستجوی هوشمند پروژه‌ها...")
    print("=" * 60)

    if not EXCEL_PATH.exists():
        print(f"❌ خطا: فایل اکسل در مسیر '{EXCEL_PATH}' پیدا نشد! لطفاً فایل خود را در پوشه data قرار دهید.")
        return

    if not ONTOLOGY_JSON_PATH.exists():
        print(f"⚠️ هشدار: فایل آنتولوژی در مسیر '{ONTOLOGY_JSON_PATH}' پیدا نشد. جستجو بدون آنتولوژی ادامه می‌یابد.")

    try:
        search_engine = SmartProjectSearchEngine(
            excel_path=str(EXCEL_PATH),
            ontology_json_path=str(ONTOLOGY_JSON_PATH)
        )
        print("✅ سیستم جستجو با موفقیت آماده شد!\n")
    except Exception as e:
        print(f"❌ خطا در بارگذاری موتور جستجو: {e}")
        return

    while True:
        print("-" * 50)
        query = input(
            "🔍 عبارت جستجو را وارد کنید "
            "(برای افزودن کلمه جدید 'add:کلمه'، برای توصیه بر اساس صفحه‌ی شخصی "
            "'recommend:آدرس‌صفحه'، و برای خروج 'exit' را بنویسید): "
        ).strip()

        if query.lower() == 'exit':
            print("👋 خدانگهدار! موفق باشید.")
            break

        if query.lower().startswith('recommend:'):
            # چون خودِ آدرس هم ':' دارد (مثل http://)، فقط اولین 'recommend:' را جدا می‌کنیم
            url = query[len('recommend:'):].strip()
            if not url:
                print("⚠️ آدرسی وارد نشد.")
                continue
            try:
                from modules.recommender import ProfileRecommender
                rec = ProfileRecommender(search_engine, ontology_path=str(ONTOLOGY_JSON_PATH))
                print(f"⏳ در حال دریافت و تحلیل صفحه‌ی {url} ...")
                result = rec.recommend(url, top_k=5)
                if not result['ok']:
                    print(f"❌ {result['error']}")
                    continue
                print(f"\n🔑 کلیدواژه‌های استخراج‌شده: {', '.join(list(result['keywords'].keys())[:10])}")
                print(f"📊 تعداد کل پروژه‌های منطبق: {result['total_matches']}")
                print("\n🏆 پروژه‌های پیشنهادی برای این صفحه:")
                for idx, p in enumerate(result['projects'], start=1):
                    print(f"   {idx}. [امتیاز: {p['score']}] {p['title']}")
                    print(f"      کلمات مچ‌شده: {', '.join(p['matched_terms'][:8])}")
            except Exception as e:
                print(f"❌ خطا در تحلیل صفحه: {e}")
            continue

        if query.lower().startswith('add:'):
            new_word = query.split(':', 1)[1].strip()
            if not new_word:
                print("⚠️ کلمه‌ای وارد نشد.")
                continue
            try:
                from modules.groq_ontology import (
                    GroqOntologyGenerator, save_word_to_ontology,
                    check_existing_word, find_word_as_synonym
                )

                overwrite = False
                existing = check_existing_word(str(ONTOLOGY_JSON_PATH), new_word)
                if existing:
                    print(f"\nℹ️ کلمه‌ی «{new_word}» از قبل در آنتولوژی هست - موارد قبلی:")
                    for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
                        vals = existing.get(key, [])
                        if vals:
                            print(f"  [قبلی] {key}: {vals}")
                    choice = input(
                        "\nچیکار کنم؟ "
                        "(s=رد کن و کاری نکن / ادامه بده=Enter تا پیشنهاد جدید Groq رو هم بگیرم و با هم ویرایش کنیم): "
                    ).strip().lower()
                    if choice == 's':
                        print("رد شد.")
                        continue

                synonym_of = find_word_as_synonym(str(ONTOLOGY_JSON_PATH), new_word)
                if synonym_of:
                    details = "، ".join(f"«{owner}» ({rel_type})" for owner, rel_type in synonym_of)
                    print(f"ℹ️ این کلمه از قبل به‌عنوان مترادفِ این کلمات ثبت شده: {details}")

                gen = GroqOntologyGenerator()
                print(f"⏳ در حال دریافت مترادف‌های '{new_word}' از Groq...")
                relations = gen.generate_relations(new_word)

                if "_error" in relations:
                    print(f"❌ {relations['_error']}")
                    continue

                if existing:
                    # موارد قبلی و پیشنهادهای جدید Groq را در یک لیست واحد
                    # ترکیب می‌کنیم تا هر دو با هم دیده و ویرایش شوند
                    merged = {}
                    for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
                        merged[key] = list(existing.get(key, []))
                        for t in relations.get(key, []):
                            if t not in merged[key]:
                                merged[key].append(t)
                    relations_to_save = merged
                    overwrite = True
                    print("\n[قبلی] + [جدید از Groq] با هم ترکیب شدند؛ در لیست زیر هرچی نمی‌خوای بمونه رو حذف کن:")
                else:
                    relations_to_save = relations
                    overwrite = False

                saved = save_word_to_ontology(
                    str(ONTOLOGY_JSON_PATH), new_word, relations_to_save,
                    overwrite=overwrite, vocab=search_engine.vocab
                )
                if saved is not None:
                    print("✅ ذخیره شد. در حال بارگذاری مجدد آنتولوژی...")
                    search_engine = SmartProjectSearchEngine(
                        excel_path=str(EXCEL_PATH),
                        ontology_json_path=str(ONTOLOGY_JSON_PATH)
                    )
                    print("✅ آنتولوژی به‌روزرسانی شد.")
            except Exception as e:
                print(f"❌ خطا در افزودن کلمه: {e}")
            continue

        if not query:
            print("⚠️ عبارت جستجو نمی‌تواند خالی باشد. دوباره تلاش کنید.")
            continue

        results = search_engine.search(query, top_k=5)

        did_you_mean = results['query_summary'].get('did_you_mean')
        if did_you_mean:
            print(f"\n🔎 {did_you_mean}")
        else:
            print(f"\n📌 عبارت جستجو: {results['query_summary']['corrected_query']}")
        print(f"📊 تعداد کل پروژه‌های منطبق: {results['total_matches']}")
        print("\n🏆 برترین پروژه‌های پیشنهادی:")

        if not results['projects']:
            print("   هیچ پروژه‌ای با این مشخصات یافت نشد.")
        else:
            for idx, project in enumerate(results['projects'], start=1):
                print(f"   {idx}. [امتیاز ربط: {project['score']}] (ردیف: {project['id']})")
                print(f"      عنوان: {project['title']}")
                print(f"      شرکت: {project['company']}")
                print("   " + "-" * 40)
        
if __name__ == "__main__":
    main()