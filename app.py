# -*- coding: utf-8 -*-
from pathlib import Path
import streamlit as st
from modules.hybrid_search import SmartProjectSearchEngine

# تنظیمات صفحه
st.set_page_config(
    page_title="سیستم جستجوی هوشمند پروژه‌ها",
    page_icon="🔍",
    layout="wide"
)

# تعیین مسیرهای محلی پروژه
BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "data" / "Prjlist.xlsx"
ONTOLOGY_JSON_PATH = BASE_DIR / "ontology" / "ontology_relations.json"

# بارگذاری موتور جستجو با کش برای سرعت بالا و عدم لود مجدد
@st.cache_resource
def load_search_engine():
    return SmartProjectSearchEngine(
        excel_path=str(EXCEL_PATH),
        ontology_json_path=str(ONTOLOGY_JSON_PATH)
    )

# بارگذاری زودهنگام موتور جستجو تا vocab برای هشدارهای سایدبار در دسترس باشد
try:
    with st.spinner("در حال راه‌اندازی و بارگذاری سیستم جستجو و آنتولوژی..."):
        search_engine = load_search_engine()
except Exception as e:
    st.error(f"❌ خطا در بارگذاری موتور جستجو: {e}")
    st.stop()

# ---------------------------------------------------------------
# سایدبار: افزودن کلمه جدید به آنتولوژی از طریق Groq
# ---------------------------------------------------------------
st.sidebar.markdown("## ➕ افزودن کلمه جدید به آنتولوژی")
new_word = st.sidebar.text_input("کلمه جدید:", key="new_word_input")

if st.sidebar.button("دریافت مترادف‌ها از Groq"):
    if new_word.strip():
        from modules.groq_ontology import GroqOntologyGenerator
        gen = GroqOntologyGenerator()
        with st.spinner("در حال دریافت مترادف‌ها از Groq..."):
            relations = gen.generate_relations(new_word.strip())
        st.session_state["pending_word"] = new_word.strip()
        st.session_state["pending_relations"] = relations
    else:
        st.sidebar.warning("لطفاً یک کلمه وارد کنید.")

if "pending_relations" in st.session_state:
    st.sidebar.markdown(f"**کلمه:** {st.session_state['pending_word']}")
    st.sidebar.caption(
        "این‌ها فقط پیشنهاد اولیه‌ی مدل زبانی (Groq) هستند. "
        "هرکدام را که درست نیست از انتخاب خارج کن — فقط مواردی که "
        "پایین تأیید کنی، واقعاً در آنتولوژی ذخیره می‌شوند."
    )
    rel = st.session_state["pending_relations"]

    # اگر فراخوانی Groq با خطا مواجه شده باشد (مثلاً کلید نامعتبر یا مدل
    # منسوخ‌شده)، پیام خطای واقعی را نشان می‌دهیم تا به‌اشتباه به‌نظر نرسد
    # که مدل چیزی پیشنهاد نداده است.
    if rel.get("_error"):
        st.sidebar.error(f"❌ خطا از Groq: {rel['_error']}")

    from modules.groq_ontology import check_existing_word, find_word_as_synonym
    existing = check_existing_word(str(ONTOLOGY_JSON_PATH), st.session_state["pending_word"]) or {}
    if existing:
        st.sidebar.warning("⚠️ این کلمه از قبل در آنتولوژی هست — موارد قبلی و پیشنهاد جدید Groq با هم زیر آمده‌اند.")

    # حتی اگر خودِ کلمه یک کلید مستقل نباشد، ممکن است از قبل به‌عنوان
    # مترادفِ یک یا چند کلمه‌ی دیگر ثبت شده باشد؛ این را هم اطلاع می‌دهیم.
    synonym_of = find_word_as_synonym(str(ONTOLOGY_JSON_PATH), st.session_state["pending_word"])
    if synonym_of:
        details = "، ".join(f"«{owner}» ({rel_type})" for owner, rel_type in synonym_of)
        st.sidebar.info(
            f"ℹ️ این کلمه از قبل به‌عنوان مترادفِ این کلمات ثبت شده: {details}"
        )

    # موارد قبلی (که از قبل در آنتولوژی بودند) و پیشنهادهای جدید Groq را در
    # یک لیست واحد ترکیب می‌کنیم تا بشود در یک نگاه هر دو را با هم دید،
    # ویرایش کرد، و تصمیم گرفت کدام‌ها در نسخه‌ی نهایی بمانند.
    all_terms = []
    seen = set()
    for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
        for t in existing.get(key, []):
            label = f"[قبلی] {key}: {t}"
            all_terms.append((label, key, t, True))
            seen.add((key, t))
    for key in ["exactMatch", "broadMatch", "narrowMatch", "relatedMatch"]:
        for t in rel.get(key, []):
            if (key, t) in seen:
                continue
            in_dataset = any(w in search_engine.vocab for w in t.split())
            tag = "[جدید از Groq]" if in_dataset else "⚠️ [جدید از Groq، در دیتاست پیدا نشد]"
            label = f"{tag} {key}: {t}"
            all_terms.append((label, key, t, in_dataset))

    if all_terms:
        labels = [item[0] for item in all_terms]
        # موارد قبلی و پیشنهادهای معتبر جدید، پیش‌فرض انتخاب‌شده‌اند؛
        # پیشنهادهایی که در دیتاست پیدا نشدند پیش‌فرض انتخاب نمی‌شوند.
        default_labels = [lbl for lbl, key, t, ok in all_terms if ok]
        chosen_labels = st.sidebar.multiselect(
            "نسخه‌ی نهایی این کلمه چی باشه؟ (قبلی‌ها را می‌تونی حذف کنی، جدیدها را اضافه):",
            options=labels,
            default=default_labels,
        )
        keep = [(key, t) for lbl, key, t, ok in all_terms if lbl in chosen_labels]
    elif not rel.get("_error"):
        keep = []
        st.sidebar.info("موردی از Groq برنگشت.")
    else:
        keep = []

    col_save, col_cancel = st.sidebar.columns(2)
    with col_save:
        if st.button("✅ ذخیره"):
            from modules.groq_ontology import save_word_to_ontology
            filtered = {"exactMatch": [], "broadMatch": [], "narrowMatch": [], "relatedMatch": []}
            for key, term in keep:
                filtered[key].append(term)
            # چون این لیست از قبل ترکیبِ ویرایش‌شده‌ی موارد قبلی + جدید است،
            # همیشه به‌جای ادغامِ خودکار، دقیقاً همین نسخه‌ی نهایی ذخیره می‌شود
            save_word_to_ontology(
                str(ONTOLOGY_JSON_PATH),
                st.session_state["pending_word"],
                filtered,
                ask_confirmation=False,
                vocab=search_engine.vocab,
                overwrite=True,
            )
            st.sidebar.success("ذخیره شد و آنتولوژی به‌روزرسانی می‌شود...")
            load_search_engine.clear()
            del st.session_state["pending_relations"]
            del st.session_state["pending_word"]
            st.rerun()
    with col_cancel:
        if st.button("❌ لغو"):
            del st.session_state["pending_relations"]
            del st.session_state["pending_word"]
            st.rerun()

st.sidebar.markdown("---")

# طراحی ظاهر برنامه
st.title("🚀 سیستم جستجوی هوشمند پروژه‌ها")
st.markdown("سامانه تحلیل و جستجوی پیشرفته پروژه‌ها بر پایه آنتولوژی و پردازش متن.")
st.markdown("---")

# باکس جستجو در رابط کاربری
query = st.text_input("🔍 عبارت جستجو را وارد کنید:", placeholder="مثلاً: مواد معدنی ایران، هوش مصنوعی، ...")

if query:
    with st.spinner("در حال جستجو و تحلیل نتایج..."):
        results = search_engine.search(query, top_k=5)

    did_you_mean = results.get('query_summary', {}).get('did_you_mean')
    if did_you_mean:
        st.info(f"🔎 {did_you_mean}")

    total_matches = results.get('total_matches', 0)
    st.success(f"📊 تعداد کل پروژه‌های منطبق: **{total_matches}**")

    projects = results.get('projects', [])

    if not projects:
        st.warning("هیچ پروژه‌ای با این مشخصات یافت نشد.")
    else:
        st.markdown("### 🏆 برترین پروژه‌های پیشنهادی:")

        for idx, project in enumerate(projects, start=1):
            with st.container():
                col1, col2 = st.columns([0.85, 0.15])
                with col1:
                    st.markdown(f"**{idx}. عنوان:** {project.get('title', 'نامشخص')}")
                    st.markdown(f"🏢 **شرکت:** {project.get('company', 'نامشخص')}")
                with col2:
                    st.metric(label="امتیاز ربط", value=f"{project.get('score', 0)}")

                st.markdown(f"📌 *ردیف در داده‌ها: {project.get('id', 'N/A')}*")
                st.markdown("---")

# ---------------------------------------------------------------
# بخش جدید: توصیه‌ی پروژه بر اساس صفحه‌ی شخصی کاربر
# ---------------------------------------------------------------
st.markdown("## 🔗 پیشنهاد پروژه بر اساس صفحه‌ی شخصی شما")
st.markdown(
    "آدرس صفحه‌ی شخصی/دانشگاهی خود را وارد کنید تا بر اساس زمینه‌های "
    "پژوهشی، دروس، مقالات و پروژه‌های ذکرشده در آن، پروژه‌های مرتبط از "
    "بین کل لیست به شما پیشنهاد شود."
)

profile_url = st.text_input(
    "🌐 آدرس صفحه‌ی شخصی:",
    placeholder="https://example.ac.ir/~yourname/"
)

if st.button("🔍 دریافت پیشنهاد"):
    if not profile_url.strip():
        st.warning("لطفاً یک آدرس وارد کنید.")
    else:
        from modules.recommender import ProfileRecommender
        recommender = ProfileRecommender(search_engine, ontology_path=str(ONTOLOGY_JSON_PATH))

        with st.spinner("در حال دریافت و تحلیل صفحه..."):
            rec_result = recommender.recommend(profile_url.strip(), top_k=5)

        if not rec_result["ok"]:
            st.error(f"❌ {rec_result['error']}")
        else:
            all_keywords = list(rec_result["keywords"].keys())
            keywords_preview = "، ".join(all_keywords)
            st.info(
                f"🔑 کلیدواژه‌های استخراج‌شده از صفحه ({len(all_keywords)} مورد): "
                f"{keywords_preview}"
            )
            st.success(f"📊 تعداد کل پروژه‌های منطبق: **{rec_result['total_matches']}**")

            rec_projects = rec_result.get("projects", [])
            if not rec_projects:
                st.warning("هیچ پروژه‌ی مرتبطی پیدا نشد.")
            else:
                st.markdown("### 🏆 پروژه‌های پیشنهادی برای این صفحه:")
                for idx, project in enumerate(rec_projects, start=1):
                    with st.container():
                        col1, col2 = st.columns([0.85, 0.15])
                        with col1:
                            st.markdown(f"**{idx}. عنوان:** {project.get('title', 'نامشخص')}")
                            st.markdown(f"🏢 **شرکت:** {project.get('company', 'نامشخص')}")
                            matched = "، ".join(project.get("matched_terms", [])[:8])
                            if matched:
                                st.caption(f"دلیل تطبیق: {matched}")
                        with col2:
                            st.metric(label="امتیاز ربط", value=f"{project.get('score', 0)}")

                        st.markdown(f"📌 *ردیف در داده‌ها: {project.get('id', 'N/A')}*")
                        st.markdown("---")