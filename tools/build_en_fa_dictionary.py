# -*- coding: utf-8 -*-
"""
ساخت آفلاین یک آنتولوژیِ انگلیسی↔فارسی از واژگان واقعیِ همین دیتاست، به‌جای
حدس‌زدنِ چند اصطلاح رایج. منطق:

1. کلماتِ تک‌واژه‌ای که حداقل MIN_WORD_FREQ بار در عناوین پروژه‌ها تکرار
   شده‌اند را جمع می‌کند (فیلتر بر اساس فراوانی، نه idf، چون idf این
   دیتاست خیلی صاف بود و تفکیک خوبی نمی‌داد).
2. بای‌گرام‌های پرتکرار (دو کلمه‌ی پیاپی که زیاد با هم می‌آیند، مثل «داده
   کاوی»، «هوش مصنوعی») را هم از روی همان next_word_index موتور جستجو
   استخراج می‌کند — چون خیلی از اصطلاحات فنی واقعی، تک‌کلمه‌ای نیستند.
3. برای هرکدام که هنوز در آنتولوژی نیست، از Groq معادل/روابط می‌گیرد و با
   همان تابع امنِ ادغام (save_word_to_ontology) ذخیره می‌کند.
4. بین درخواست‌ها مکث می‌کند (rate limit)، و هر کلمه‌ای که از قبل در
   آنتولوژی باشد را رد می‌کند — یعنی اگر وسط کار قطع شود، دوباره که
   اجرایش کنی از همان‌جا ادامه می‌دهد، نه از اول.

اجرا (از پوشه‌ی my_complete_project):
    python tools/build_en_fa_dictionary.py --min-freq 8 --delay 2

--min-freq: حداقل تعداد تکرار در عناوین (پیش‌فرض ۸، یعنی ~۶۲۰ کلمه)
--min-bigram-freq: حداقل تعداد تکرار برای بای‌گرام (پیش‌فرض ۵)
--delay: فاصله‌ی زمانی (ثانیه) بین هر درخواست به Groq (پیش‌فرض ۲)
--limit: حداکثر تعداد کلمه‌ای که در این اجرا پردازش شود (برای تست با عدد کم)
--dry-run: فقط لیست را نشان بده، به Groq وصل نشو
"""
import sys
import time
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from modules.hybrid_search import SmartProjectSearchEngine
from modules.groq_ontology import GroqOntologyGenerator, check_existing_word, save_word_to_ontology

EXCEL_PATH = BASE_DIR / "data" / "Prjlist.xlsx"
ONTOLOGY_PATH = BASE_DIR / "ontology" / "ontology_relations.json"

# کلمات عمومی/دستوری فارسی که هرچقدر هم پرتکرار باشند، ترجمه‌شان بی‌فایده
# است (نه یک اصطلاح موضوعی‌اند، نه در رزومه‌ی کسی به‌عنوان کلیدواژه می‌آید)
GENERIC_STOPWORDS = {
    'های', 'برای', 'است', 'شده', 'با', 'در', 'از', 'به', 'را', 'که', 'می',
    'و', 'یا', 'تا', 'بر', 'اند', 'خود', 'نیز', 'هر', 'این', 'آن', 'یک',
    'ها', 'شود', 'گردد', 'بین', 'المللی', 'ملی', 'استفاده', 'ارائه',
}


def _is_generic(word: str) -> bool:
    return any(part in GENERIC_STOPWORDS for part in word.split())


def collect_candidate_words(engine: SmartProjectSearchEngine, min_freq: int) -> list:
    """کلماتِ تک‌واژه‌ایِ پرتکرار (به‌جز کلمات عمومی/دستوری)، مرتب‌شده از پرتکرارترین به کم‌تکرارترین."""
    words = [
        (w, f) for w, f in engine.word_freq.items()
        if f >= min_freq and len(w) >= 3 and not _is_generic(w)
    ]
    words.sort(key=lambda x: -x[1])
    return [w for w, _ in words]


def collect_candidate_bigrams(engine: SmartProjectSearchEngine, min_freq: int) -> list:
    """بای‌گرام‌های پرتکرار (به‌جز آن‌هایی که یک طرفشان کلمه‌ی عمومی است)."""
    bigrams = []
    for w1, next_words in engine.next_word_index.items():
        if _is_generic(w1) or len(w1) < 3:
            continue
        for w2, freq in next_words.items():
            if freq >= min_freq and len(w2) >= 3 and not _is_generic(w2):
                bigrams.append((f"{w1} {w2}", freq))
    bigrams.sort(key=lambda x: -x[1])
    return [b for b, _ in bigrams]


def process_batch(candidates, dry_run: bool, delay: float, limit: int, batch_size: int):
    gen = None if dry_run else GroqOntologyGenerator()
    skipped_existing = added = errors = 0

    # اول فقط کلماتی که هنوز در آنتولوژی نیستند را جدا می‌کنیم (تا هم در
    # dry-run هم در اجرای واقعی، شمارش‌ها یکسان و درست باشند)
    to_process = []
    for word in candidates:
        if check_existing_word(str(ONTOLOGY_PATH), word) is not None:
            skipped_existing += 1
        else:
            to_process.append(word)

    if limit:
        to_process = to_process[:limit]

    print(f"{len(to_process)} مورد باقی مانده برای پردازش "
          f"({skipped_existing} مورد از قبل در آنتولوژی بودند و رد شدند).\n")

    if dry_run:
        for i, w in enumerate(to_process):
            print(f"[{i+1}/{len(to_process)}] (dry-run) {w}")
        return

    for i in range(0, len(to_process), batch_size):
        chunk = to_process[i:i + batch_size]
        print(f"[دسته {i // batch_size + 1}] در حال پردازش {len(chunk)} مورد: {', '.join(chunk)} ...")
        results = gen.generate_relations_batch(chunk, batch_size=batch_size)

        for w in chunk:
            relations = results.get(w, {})
            if relations.get("_error"):
                print(f"  ❌ {w}: {relations['_error']}")
                errors += 1
            else:
                save_word_to_ontology(
                    str(ONTOLOGY_PATH), w, relations,
                    ask_confirmation=False, overwrite=False
                )
                n = sum(len(relations.get(k, [])) for k in
                        ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"])
                print(f"  ✅ {w}: {n} رابطه ثبت شد.")
                added += 1

        time.sleep(delay)

    print("\n" + "=" * 50)
    print(f"جمع‌بندی: {added} کلمه اضافه شد، {skipped_existing} از قبل بودند "
          f"(رد شدند)، {errors} خطا داشتند.")


def main():
    parser = argparse.ArgumentParser(description="ساخت آنتولوژی انگلیسی-فارسی از واژگان پرتکرار دیتاست")
    parser.add_argument("--min-freq", type=int, default=8, help="حداقل تکرار کلمه‌ی تک‌واژه‌ای")
    parser.add_argument("--min-bigram-freq", type=int, default=5, help="حداقل تکرار بای‌گرام")
    parser.add_argument("--delay", type=float, default=2.0, help="فاصله بین درخواست‌ها (ثانیه)")
    parser.add_argument("--batch-size", type=int, default=10,
                         help="تعداد کلمه در هر درخواست به Groq (پیش‌فرض ۱۰؛ برای ریسک کمتر عدد کوچک‌تر بده)")
    parser.add_argument("--limit", type=int, default=0, help="حداکثر تعداد پردازش در این اجرا (۰ = بدون سقف)")
    parser.add_argument("--dry-run", action="store_true", help="فقط لیست کاندیدها را نشان بده")
    parser.add_argument("--skip-bigrams", action="store_true", help="فقط تک‌کلمه‌ها، بدون بای‌گرام")
    args = parser.parse_args()

    print("در حال بارگذاری موتور جستجو...")
    engine = SmartProjectSearchEngine(str(EXCEL_PATH), str(ONTOLOGY_PATH))

    words = collect_candidate_words(engine, args.min_freq)
    print(f"✅ {len(words)} کلمه‌ی تک‌واژه‌ای با تکرار >= {args.min_freq}")

    candidates = list(words)
    if not args.skip_bigrams:
        bigrams = collect_candidate_bigrams(engine, args.min_bigram_freq)
        print(f"✅ {len(bigrams)} بای‌گرام با تکرار >= {args.min_bigram_freq}")
        candidates += bigrams

    print(f"مجموع کاندیدها: {len(candidates)}\n")
    process_batch(candidates, args.dry_run, args.delay, args.limit, args.batch_size)


if __name__ == "__main__":
    main()
