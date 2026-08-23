# -*- coding: utf-8 -*-
import os
import json
import re
from pathlib import Path

try:
    from dotenv import load_dotenv
    _DOTENV_OK = True
except ImportError:
    load_dotenv = None
    _DOTENV_OK = False

try:
    from groq import Groq
    _GROQ_PKG_OK = True
except ImportError:
    Groq = None
    _GROQ_PKG_OK = False

ENV_PATH = Path(__file__).resolve().parent.parent / "key_groke.env"
if load_dotenv:
    load_dotenv(ENV_PATH)

API_KEY = os.environ.get("GROQ_API_KEY")

client = Groq(api_key=API_KEY) if (Groq and API_KEY) else None


def _diagnose():
    if not _GROQ_PKG_OK:
        return "پکیج groq نصب نیست. اجرا کن: py -m pip install groq"
    if not _DOTENV_OK:
        return "پکیج python-dotenv نصب نیست. اجرا کن: py -m pip install python-dotenv"
    if not ENV_PATH.exists():
        return f"فایل کلید پیدا نشد در مسیر: {ENV_PATH}"
    if not API_KEY:
        return f"فایل {ENV_PATH.name} پیدا شد ولی متغیر GROQ_API_KEY داخلش نبود یا فرمتش اشتباهه."
    return "دلیل نامشخص."


class GroqOntologyGenerator:

    def generate_relations(self, word: str):
        empty = {"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []}

        if client is None:
            empty["_error"] = f"کلاینت Groq آماده نیست: {_diagnose()}"
            return empty

        prompt = f"""
تو یک متخصص اصطلاحات علمی و فنی به دو زبان فارسی و انگلیسی هستی.

برای عبارت زیر، مترادف‌ها و اصطلاحات مرتبط را تولید کن. عبارت ورودی می‌تواند
فارسی یا انگلیسی باشد؛ در هر صورت، خروجی باید هم شامل معادل‌های همان زبان و
هم معادل‌های زبان دیگر باشد (یعنی اگر ورودی انگلیسی است، حتماً معادل‌های
فارسی رایج در عناوین دانشگاهی/پروژه‌ای ایران را هم بیاور؛ اگر ورودی فارسی
است، معادل انگلیسی رایج آن را هم بیاور).

عبارت:
{word}

فقط JSON معتبر با این ساختار برگردان:

{{
    "exactMatch": [],
    "broadMatch": [],
    "narrowMatch": [],
    "relatedMatch": []
}}

قوانین:

- هر لیست می‌تواند ترکیبی از عبارات فارسی و انگلیسی باشد
- exactMatch باید حتماً شامل معادل دقیق در زبان مقابل باشد (مثلاً برای
  "Machine Learning" باید "یادگیری ماشین" در exactMatch باشد)
- فقط JSON
- توضیح اضافه ننویس
- هر لیست حداکثر 5 مورد
- خود عبارت را تکرار نکن
"""
        try:
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",  # قبلاً: llama-3.3-70b-versatile (منسوخ شده)
                temperature=0,
                messages=[
                {"role": "system", "content": "You generate ontology relations."},
                {"role": "user", "content": prompt},
                ],
                )
        except Exception as e:
            empty["_error"] = f"خطا در ارتباط با Groq: {e}"
            return empty

        answer = response.choices[0].message.content.strip()
        answer = re.sub(r"^```json|^```|```$", "", answer, flags=re.MULTILINE).strip()

        try:
            result = json.loads(answer)
        except Exception:
            empty["_error"] = f"پاسخ مدل JSON معتبر نبود. پاسخ خام: {answer[:300]}"
            return empty

        return result

    def generate_relations_batch(self, words: list, batch_size: int = 10) -> dict:
        """
        به‌جای صدا زدن generate_relations برای هر کلمه (که هر بار کل متن
        دستورالعمل ثابت رو دوباره مصرف می‌کنه)، batch_size تا کلمه رو با هم
        در یک درخواست می‌فرستد — چون overhead ثابتِ پرامپت فقط یک‌بار به
        ازای هر دسته پرداخت می‌شود، نه یک‌بار به ازای هر کلمه.

        خروجی: دیکشنری {کلمه: {exactMatch:[...], ...}} — دقیقاً هم‌شکل با
        خروجی generate_relations، برای هر کلمه‌ی ورودی.

        اگر یک دسته کامل خراب شود (مثلاً پاسخ JSON نامعتبر برگردد)، همه‌ی
        کلمات همان دسته با کلید _error برمی‌گردند تا در batchِ بعدی (با
        batch_size کوچک‌تر مثلاً) دوباره امتحان شوند؛ بقیه‌ی batchها ادامه
        پیدا می‌کنند.
        """
        all_results = {}

        if client is None:
            err = f"کلاینت Groq آماده نیست: {_diagnose()}"
            for w in words:
                all_results[w] = {"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": [], "_error": err}
            return all_results

        for i in range(0, len(words), batch_size):
            chunk = words[i:i + batch_size]
            words_list_str = "\n".join(f"- {w}" for w in chunk)

            prompt = f"""
تو یک متخصص اصطلاحات علمی و فنی به دو زبان فارسی و انگلیسی هستی.

برای هر یک از عبارت‌های زیر (هرکدام می‌تواند فارسی یا انگلیسی باشد)،
معادل‌ها و اصطلاحات مرتبط را در زبان مقابل و همان زبان تولید کن. اگر
عبارتی انگلیسی است، حتماً معادل فارسی رایج در عناوین دانشگاهی/پروژه‌ای
ایران را هم بیاور؛ اگر فارسی است، معادل انگلیسی رایج آن را هم بیاور.

عبارت‌ها:
{words_list_str}

فقط یک JSON معتبر برگردان که کلید هر ورودی، دقیقاً همان عبارت باشد
(عیناً همان‌طور که در بالا نوشته شده) و مقدارش دقیقاً همین ساختار را
داشته باشد:

{{
  "عبارت اول": {{"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []}},
  "عبارت دوم": {{"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []}}
}}

قوانین:
- فقط JSON، توضیح اضافه ننویس
- هر لیست حداکثر ۳ مورد
- خود عبارت را در پاسخش تکرار نکن
- برای هر عبارتی که در لیست بالا آمده، حتماً یک کلید متناظر در خروجی باشد
"""
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    temperature=0,
                    max_completion_tokens=1500,
                    messages=[
                        {"role": "system", "content": "You generate ontology relations for a batch of terms."},
                        {"role": "user", "content": prompt},
                    ],
                )
                answer = response.choices[0].message.content.strip()
                answer = re.sub(r"^```json|^```|```$", "", answer, flags=re.MULTILINE).strip()
                batch_result = json.loads(answer)

                for w in chunk:
                    rel = batch_result.get(w)
                    if not isinstance(rel, dict):
                        all_results[w] = {"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": [],
                                           "_error": "این عبارت در پاسخ دسته‌ای برنگشت."}
                    else:
                        for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
                            rel.setdefault(key, [])
                        all_results[w] = rel

            except Exception as e:
                err = f"خطا در پردازش دسته‌ای: {e}"
                for w in chunk:
                    all_results[w] = {"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": [], "_error": err}

        return all_results


def check_existing_word(ontology_path, word):
    """اگر کلمه از قبل در آنتولوژی هست، رکورد فعلیش را برمی‌گرداند، وگرنه None."""
    try:
        with open(ontology_path, "r", encoding="utf-8") as f:
            ontology = json.load(f)
    except Exception:
        return None
    return ontology.get(word)


def find_word_as_synonym(ontology_path, word):
    """بررسی می‌کند آیا این کلمه، حتی اگر خودش یک کلید مستقل نباشد، از قبل
    به‌عنوان مترادفِ کلمه‌ی دیگری (در exactMatch/broadMatch/narrowMatch/
    relatedMatch یک ورودیِ دیگر) در آنتولوژی ثبت شده یا نه. این کمک می‌کند
    قبل از افزودن یک ورودی مستقلِ جدید، از افزونگی یا تناقض احتمالی خبردار
    شویم. خروجی: لیستی از (کلمه‌ی صاحب رابطه، نوع رابطه)."""
    try:
        with open(ontology_path, "r", encoding="utf-8") as f:
            ontology = json.load(f)
    except Exception:
        return []

    found = []
    for other_word, rel in ontology.items():
        if other_word == word or not isinstance(rel, dict):
            continue
        for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
            if word in rel.get(key, []):
                found.append((other_word, key))
    return found


def save_word_to_ontology(ontology_path, word, relations, ask_confirmation=True, overwrite=False, vocab=None):
    try:
        with open(ontology_path, "r", encoding="utf-8") as f:
            ontology = json.load(f)
    except Exception:
        ontology = {}

    if ask_confirmation:
        print(f"\n📌 کلمه: {word}")
        for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
            vals = relations.get(key, [])
            if vals:
                if vocab is not None:
                    shown = []
                    for v in vals:
                        # اگر هیچ‌کدام از کلمات تشکیل‌دهنده‌ی این عبارت در دیتاست نباشد،
                        # یعنی این پیشنهاد ربطی به دیتاست ما ندارد و باید با احتیاط بیشتری بررسی شود
                        in_dataset = any(w in vocab for w in v.split())
                        shown.append(v if in_dataset else f"⚠️{v} (در دیتاست پیدا نشد)")
                    print(f"  {key}: {shown}")
                else:
                    print(f"  {key}: {vals}")
        answer = input(
            "\nذخیره بشه؟ (y=بله / n=خیر / کلماتی که می‌خوای حذف بشن با کاما جدا کن): "
        ).strip()
        if answer.lower() == "n":
            print("رد شد.")
            return None
        if answer and answer.lower() != "y":
            to_remove = {w.strip() for w in answer.split(",")}
            for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
                relations[key] = [w for w in relations.get(key, []) if w not in to_remove]

    # اگر overwrite=True باشد، فقط مترادف‌های قبلی (exactMatch/broadMatch/...)
    # نادیده گرفته می‌شوند؛ لیست reject (کلماتی که قبلاً به‌عنوان اشتباه رد
    # شده‌اند) در هر دو حالت حفظ می‌شود، چون این یک تصمیم جداگانه‌ی کیفیتی
    # است که این ویرایش قرار نیست آن را پاک کند.
    previous = ontology.get(word, {})
    existing = {} if overwrite else previous
    reject = set(previous.get("reject", []))

    merged = {}
    for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
        combined = set(existing.get(key, [])) | set(relations.get(key, []))
        # هرچی قبلاً reject شده، حتی اگر این‌بار دوباره از مدل برگردد، اینجا فیلتر می‌شود
        merged[key] = sorted(combined - reject)
    merged["reject"] = sorted(reject)

    ontology[word] = merged

    with open(ontology_path, "w", encoding="utf-8") as f:
        json.dump(ontology, f, ensure_ascii=False, indent=4)

    return ontology[word]