import json
import re
import unicodedata
import difflib
import math
import pandas as pd

def _strip_after_ellipsis(text: str, max_len: int = 400) -> str:
    if not isinstance(text, str):
        return text
    idx = text.find("...")
    if idx != -1:
        text = text[:idx].strip()
    if len(text) > max_len:
        text = text[:max_len]
    return text


class SmartProjectSearchEngine:
    def __init__(self, excel_path: str, ontology_json_path: str):
        self.df = pd.read_excel(excel_path)
        self.df['عنوان پروژه'] = self.df['عنوان پروژه'].astype(str).apply(_strip_after_ellipsis)
        self.df['normalized_title'] = self.df['عنوان پروژه'].astype(str).apply(self.normalize_persian)

        try:
            with open(ontology_json_path, 'r', encoding='utf-8') as f:
                self.ontology = json.load(f)
            print("✅ فایل آنتولوژی با موفقیت بارگذاری شد.\n")
        except Exception as e:
            print(f"⚠️ فایل آنتولوژی بارگذاری نشد: {e}\n")
            self.ontology = {}

        self.relations_ontology = self.ontology
        self.vocab = set(self.ontology.keys())
        for title in self.df['normalized_title']:
            for word in re.findall(r'\b\w{3,}\b', title):
                self.vocab.add(word)

        self.idf_scores = self._calculate_idf()
        self.word_freq = self._calculate_word_freq()
        self.next_word_index = self._build_next_word_index()
        self.canonical_index = self._build_canonical_index()

    # حروفی که در تایپ فارسی معمولاً به‌جای هم اشتباه زده می‌شوند، چون هم‌صدا
    # هستند یا روی کیبورد نزدیک‌اند. هر گروه یک "نماینده" دارد و همه‌ی حروف
    # آن گروه هنگام مقایسه به همان نماینده تبدیل می‌شوند.
    _CONFUSABLE_GROUPS = ['سصث', 'زذضظ', 'طت', 'حه', 'غق']
    _CONFUSABLE_MAP = {ch: group[0] for group in _CONFUSABLE_GROUPS for ch in group}

    @classmethod
    def _canonicalize(cls, word: str) -> str:
        return ''.join(cls._CONFUSABLE_MAP.get(ch, ch) for ch in word)

    def _build_canonical_index(self) -> dict:
        """کلماتی که فقط در حروف هم‌صدا (س/ص/ث، ز/ذ/ض/ظ، ط/ت، ح/ه، غ/ق) با
        هم فرق دارند را زیر یک شکل یکسان گروه‌بندی می‌کند، تا وقتی کسی مثلاً
        «سنعتی» را به‌جای «صنعتی» تایپ می‌کند، این را به‌عنوان محتمل‌ترین نوع
        غلط تایپی فارسی در اولویت بگذاریم — نه صرفاً بر اساس شباهت رشته‌ای خام
        (که ممکن است یک کلمه‌ی کاملاً نامرتبط مثل «سنتی» را نزدیک‌تر نشان دهد)."""
        index = {}
        for w in self.vocab:
            canon = self._canonicalize(w)
            index.setdefault(canon, []).append(w)
        return index

    def _build_next_word_index(self) -> dict:
        """برای هر کلمه، می‌سازد که معمولاً چه کلماتی (و چند بار) بعدش می‌آید.
        مثلاً بعد از «بانک»: {'ملی': 23, 'مسکن': 6, ...}
        این برای تصحیح context-aware استفاده می‌شود (مثل «بانک شکن» -> «بانک مسکن»)."""
        index = {}
        for title in self.df['normalized_title']:
            words = title.split()
            for i in range(len(words) - 1):
                w, nxt = words[i], words[i + 1]
                index.setdefault(w, {})
                index[w][nxt] = index[w].get(nxt, 0) + 1
        return index

    def _calculate_word_freq(self) -> dict:
        freq = {}
        for title in self.df['normalized_title']:
            for w in set(re.findall(r'\b\w+\b', title)):
                freq[w] = freq.get(w, 0) + 1
        return freq

    @staticmethod
    def normalize_persian(text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = unicodedata.normalize("NFKC", text)
        text = text.replace('ي', 'ی').replace('ك', 'ک')
        text = text.replace('\u200c', '')
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def _calculate_idf(self) -> dict:
        total_docs = len(self.df)
        doc_freq = {}
        for title in self.df['normalized_title']:
            words = set(re.findall(r'\b\w+\b', title))
            for w in words:
                doc_freq[w] = doc_freq.get(w, 0) + 1

        idf = {}
        for word, freq in doc_freq.items():
            idf[word] = math.log((total_docs + 1) / (freq + 1)) + 1

        max_idf = max(idf.values()) if idf else 1.0
        return {w: round(max(0.2, score / max_idf), 2) for w, score in idf.items()}

    def segment_merged_word(self, word: str) -> str:
        if word in self.vocab or len(word) <= 4:
            return word
        for i in range(3, len(word) - 2):
            left, right = word[:i], word[i:]
            if left in self.vocab and right in self.vocab:
                return f"{left} {right}"
        return word

    def autocorrect_word(self, word: str, threshold: float = 0.65):
        norm_word = self.normalize_persian(word)
        if len(norm_word) < 3 or norm_word in self.vocab:
            return norm_word, 1.0, False

        # قدم ۱: اول چک می‌کنیم آیا این یک غلط تایپیِ رایج فارسی (جابه‌جایی
        # حروف هم‌صدا مثل س/ص، ز/ذ/ض/ظ، ط/ت، ح/ه، غ/ق) است. این نوع غلط
        # بسیار محتمل‌تر از یک غلط تصادفی است، پس روی شباهت رشته‌ای خام
        # اولویت دارد.
        canon = self._canonicalize(norm_word)
        canon_candidates = [c for c in self.canonical_index.get(canon, []) if c != norm_word]
        if canon_candidates:
            canon_candidates.sort(key=lambda c: (-self.word_freq.get(c, 0), c))
            return canon_candidates[0], 0.95, True

        # قدم ۲: اگر از نوع حروف هم‌صدا نبود، طبق روال قبلی با شباهت رشته‌ای
        # کلی و فراوانی در دیتاست تصحیح می‌کنیم.
        candidates = difflib.get_close_matches(norm_word, self.vocab, n=8, cutoff=threshold)
        if not candidates:
            return norm_word, 0.0, False

        scored = [
            (c, difflib.SequenceMatcher(None, norm_word, c).ratio())
            for c in candidates
        ]
        best_ratio = max(s for _, s in scored)
        tied = [c for c, s in scored if s >= best_ratio - 1e-9]

        if len(tied) > 1:
            # بین کاندیدهای هم‌امتیاز، کلمه‌ای که در دیتاست پرکاربردتر است
            # انتخاب می‌شود (نه هرکدام که تصادفاً اول در حافظه قرار دارد)
            tied.sort(key=lambda c: (-self.word_freq.get(c, 0), c))

        best_match = tied[0]
        return best_match, best_ratio, True

    def autocorrect_query(self, full_query: str):
        normalized_full = self.normalize_persian(full_query)
        raw_words = re.findall(r'\b\w+\b', normalized_full)

        segmented_words = []
        for w in raw_words:
            segmented = self.segment_merged_word(w)
            segmented_words.extend(segmented.split())

        corrected_words = []
        is_any_corrected = False
        total_scores = []
        changes = []  # لیست (کلمه‌ی اصلی، کلمه‌ی تصحیح‌شده) برای پیام «منظورتان این بود؟»

        for idx, word in enumerate(segmented_words):
            # قدم ۱: تصحیح معمولی بر اساس شباهت کلی با کل واژگان
            corr_word, score, is_corrected = self.autocorrect_word(word)

            # قدم ۲: تصحیح آگاه به بافت — اگر کلمه‌ی قبلی مشخص است، بررسی می‌کنیم
            # آیا در دیتاست کلمه‌ای که معمولاً بعد از آن کلمه می‌آید، بیشتر به
            # ورودی کاربر شبیه است؛ حتی اگر خودِ ورودی هم یک کلمه‌ی معتبر باشد
            # (مثل «شکن» که معتبر است ولی هیچ‌وقت بعد از «بانک» نمی‌آید،
            # در حالی که «مسکن» ۶ بار بعد از «بانک» آمده است).
            if idx > 0:
                prev_word = corrected_words[idx - 1]
                context_candidates = self.next_word_index.get(prev_word)
                if context_candidates:
                    best_ctx_word, best_ctx_score = None, -1.0
                    for cand, freq in context_candidates.items():
                        sim = difflib.SequenceMatcher(None, word, cand).ratio()
                        if sim > best_ctx_score:
                            best_ctx_score, best_ctx_word = sim, cand
                    # فقط وقتی جایگزین می‌کنیم که واقعاً بهتر و در بافت رایج باشد
                    current_in_context_freq = context_candidates.get(corr_word, 0)
                    if (best_ctx_word and best_ctx_word != corr_word
                            and best_ctx_score >= 0.5
                            and context_candidates[best_ctx_word] > current_in_context_freq):
                        corr_word = best_ctx_word
                        score = best_ctx_score
                        is_corrected = True

            corrected_words.append(corr_word)
            if is_corrected:
                is_any_corrected = True
                total_scores.append(score)
                if corr_word != word:
                    changes.append((word, corr_word))
            else:
                total_scores.append(1.0)

        final_query = " ".join(corrected_words)
        avg_score = (sum(total_scores) / len(total_scores)) if total_scores else 1.0
        return final_query, avg_score, is_any_corrected, changes

    def expand_meanings(self, raw_query: str):
        corrected_query, score, is_corrected, changes = self.autocorrect_query(raw_query)
        ontology_info = {'exactMatch': [], 'broadMatch': [], 'narrowMatch': [], 'relatedMatch': []}
        terms_to_check = [corrected_query] + corrected_query.split()

        for term in set(terms_to_check):
            if term in self.ontology:
                rel = self.ontology[term]
                if isinstance(rel, list):
                    ontology_info['exactMatch'].extend(rel)
                elif isinstance(rel, dict):
                    rejects = set(rel.get('reject', []))
                    for key in ontology_info.keys():
                        terms = [t for t in rel.get(key, []) if t not in rejects]
                        ontology_info[key].extend(terms)

        for key in ontology_info:
            ontology_info[key] = list(set(ontology_info[key]))

        # پیام شفاف مثل گوگل: اگر چیزی تصحیح شده، دقیقاً بگوییم کدام کلمه
        # به‌جای کدام کلمه نشسته، تا کاربر بداند سیستم چه کاری انجام داده
        # و صرفاً ساکت نتایج را عوض نکرده باشد.
        did_you_mean = None
        if is_corrected and changes:
            subs = "، ".join(f"«{orig}» → «{corr}»" for orig, corr in changes)
            did_you_mean = (
                f"عبارت وارد شده («{raw_query.strip()}») دقیقاً در داده‌ها پیدا نشد؛ "
                f"منظورتان «{corrected_query}» بود؟ (جایگزینی: {subs})"
            )

        return {
            'raw_query': raw_query,
            'corrected_query': corrected_query,
            'is_corrected': is_corrected,
            'changes': changes,
            'did_you_mean': did_you_mean,
            'meanings': ontology_info
        }

    def score_titles_by_weighted_terms(self, weighted_terms: dict, top_k: int = 5) -> dict:
        """
        هسته‌ی مشترک امتیازدهی: هر عنوان پروژه را بر اساس اینکه کدام‌یک از
        کلمات وزن‌دارِ داده‌شده در آن دیده می‌شود، امتیاز می‌دهد. هم توسط
        search() (برای یک عبارت جستجوی معمولی) و هم توسط ماژول توصیه‌گر
        (برای کلیدواژه‌های استخراج‌شده از صفحه‌ی شخصی کاربر) استفاده می‌شود،
        تا هر دو مسیر دقیقاً یک منطق امتیازدهی یکسان داشته باشند.
        """
        matched_projects = []

        for _, row in self.df.iterrows():
            original_title = str(row['عنوان پروژه']).split('\n')[0].strip()
            norm_title = self.normalize_persian(original_title)
            company = str(row.get('شرکت متقاضی', 'نامشخص')).split('\n')[0].strip()
            prj_id = row.get('ردیف', '-')

            total_score = 0.0
            matched_terms = []
            for term, weight in weighted_terms.items():
                if not term:
                    continue
                occurrences = norm_title.count(term)
                if occurrences > 0:
                    total_score += weight
                    matched_terms.append(term)
                    if occurrences > 1:
                        total_score += weight * 0.1 * (occurrences - 1)

            if total_score > 0:
                title_len = max(len(norm_title.split()), 1)
                total_score += round(0.05 / title_len, 4)

                matched_projects.append({
                    'id': prj_id,
                    'title': original_title,
                    'company': company,
                    'score': round(total_score, 2),
                    'matched_terms': matched_terms
                })

        matched_projects.sort(key=lambda x: x['score'], reverse=True)

        if matched_projects:
            max_score = matched_projects[0]['score']
            if max_score > 0:
                for p in matched_projects:
                    p['score'] = round(10 * p['score'] / max_score, 1)

        return {
            'total_matches': len(matched_projects),
            'projects': matched_projects[:top_k]
        }

    def search(self, user_query: str, top_k: int = 5):
        if not user_query.strip():
            return {'projects': [], 'total_matches': 0}

        expansion = self.expand_meanings(user_query)
        main_term = expansion['corrected_query']
        norm_main_term = self.normalize_persian(main_term)

        weighted_terms = {}
        # به‌جای عدد ثابت ۵ برای همه، وزن بر اساس idf خودِ این کلمه در دیتاست
        # تعیین می‌شود: کلمه‌ای که در دیتاست کمتر تکرار شده (خاص‌تر و تشخیص‌دهنده‌تر
        # است، مثل «نفت» با ۲۷ بار تکرار) امتیاز بالاتری می‌گیرد نسبت به کلمه‌ای
        # که همه‌جا تکرار شده (عمومی‌تر است، مثل «مدیریت» با ۱۷۶ بار تکرار).
        # اگر کلمه اصلاً در دیتاست نباشد (idf نداشته باشد)، یک مقدار متوسط
        # به آن نسبت داده می‌شود.
        main_idf = self.idf_scores.get(norm_main_term, 0.6)
        weighted_terms[norm_main_term] = round(5.0 * main_idf, 2)
        for w in norm_main_term.split():
            if w not in weighted_terms:
                w_idf = self.idf_scores.get(w, 0.6)
                weighted_terms[w] = round(3.0 * w_idf, 2)

        meanings = expansion['meanings']
        rel_weights = {
            'exactMatch': 2.0,
            'broadMatch': 1.2,
            'narrowMatch': 1.2,
            'relatedMatch': 1.0
        }

        for rel_type, base_w in rel_weights.items():
            for term in meanings.get(rel_type, []):
                norm_term = self.normalize_persian(term)
                if norm_term not in weighted_terms:
                    term_idf = self.idf_scores.get(norm_term, 0.5)
                    weighted_terms[norm_term] = round(base_w * term_idf * 2.0, 2)

        scored = self.score_titles_by_weighted_terms(weighted_terms, top_k)

        return {
            'query_summary': expansion,
            'total_matches': scored['total_matches'],
            'projects': scored['projects']
        }
