# -*- coding: utf-8 -*-
"""
سیستم توصیه‌گر پروژه بر اساس صفحه‌ی خانگی شخص.

روش کار:
1. دریافت HTML صفحه (requests)
2. استخراج متن قابل‌مشاهده (BeautifulSoup) — با وزن بیشتر برای <title>،
   تیترهای معنایی (h1..h3)، برچسب‌های بولد کوتاه، آیتم‌های بولت/فهرست
   (چه با تگ <li> چه با علامت گلوله در متن ساده)، و متادیتای
   description/keywords. اطلاعات تماس (ایمیل/تلفن/فکس/آدرس) از همه‌ی
   این منابع حذف می‌شود، نه فقط از متن عمومی.
3. استخراج کلیدواژه: هم در سطح تک‌کلمه (با کاهش اثر تکرار صرف)، هم در
   سطح عبارت کوتاه برای خط‌های هدینگ‌گونه (چون شکستن «Machine Learning»
   به تک‌کلمه معنای عبارت را از بین می‌برد).
4. پل‌زدن انگلیسی↔فارسی: اول از آنتولوژی محلی، فقط در نبودش از Groq.
5. اجرای همان موتور امتیازدهیِ جستجوی معمولی روی کلیدواژه‌های نهایی.
"""
import re
import requests
from collections import Counter
from urllib.parse import urlparse
from bs4 import BeautifulSoup

from modules.hybrid_search import SmartProjectSearchEngine

# کلماتی که هیچ ارزش موضوعی ندارند: کلمات عمومی فارسی/انگلیسی + کلمات
# رایج فرمت رفرنس‌دهی علمی (که در صفحات با لیست مقالات طولانی، ده‌ها بار
# تکرار می‌شوند و بدون فیلتر، سیگنال واقعی را کاملاً زیر خودشان دفن می‌کنند)
STOPWORDS_FA = {
    'است', 'شود', 'شده', 'برای', 'این', 'آن', 'های', 'هایی', 'یک', 'با',
    'در', 'از', 'به', 'را', 'که', 'می', 'و', 'یا', 'تا', 'بر', 'اند',
    'خود', 'نیز', 'هر', 'ما', 'شما', 'او', 'ایشان', 'همه', 'دیگر',
    'صفحه', 'خانگی', 'اصلی', 'تماس', 'ایمیل', 'تلفن', 'آدرس', 'دانشگاه',
    'دانشکده', 'گروه', 'کلیک', 'اینجا', 'بیشتر', 'ورود', 'خروج', 'ورودی',
    'دکتر', 'مهندس', 'استاد', 'عضو', 'هیئت', 'هیات', 'علمی', 'محفوظ',
    'حقوق', 'تمامی',
    # کلمات رایج در فرمت رفرنس‌دهی مقالات/کنفرانس‌ها (نه موضوع واقعی)
    'بین', 'المللی', 'ملی', 'کنفرانس', 'همایش', 'مجله', 'نشریه', 'دوره',
    'شماره', 'جلد', 'صص', 'چاپ', 'انتشار', 'ویرایش', 'انجمن', 'کنگره',
    # کلمات کاملاً عمومی/حرف‌اضافه‌ای که هیچ سیگنال موضوعی ندارند ولی در
    # اکثر عناوین پروژه دیده می‌شوند (مثلاً «... جهت حذف آلاینده»)؛ اگر
    # این‌ها به‌اشتباه به‌عنوان کلیدواژه وارد شوند (مثلاً از طریق ترجمه‌ی
    # نادرست Groq)، عملاً هر عنوانی را «مرتبط» نشان می‌دهند
    'جهت',
    # کلمات ربطی/فعلی که ممکن است از جمله‌های روایی (نه فهرست بولت‌دار)
    # به‌عنوان بخشی از عبارتِ معرفیِ فهرست نشت کنند، مثل «... شامل X»
    'شامل', 'فعلی', 'حاضر', 'کنونی',
}
STOPWORDS_EN = {
    'the', 'and', 'for', 'are', 'with', 'this', 'that', 'from', 'have',
    'was', 'were', 'been', 'has', 'his', 'her', 'their', 'its', 'a', 'an',
    'of', 'in', 'on', 'to', 'is', 'as', 'at', 'by', 'or', 'be', 'home',
    'page', 'contact', 'email', 'phone', 'address', 'click', 'here', 'more',
    'login', 'search', 'menu', 'copyright', 'all', 'rights', 'reserved',
    # کلمات رایج در فرمت رفرنس‌دهی علمی انگلیسی (نه موضوع واقعی)
    'vol', 'no', 'pp', 'issue', 'journal', 'conference', 'international',
    'proceedings', 'ieee', 'article', 'articles', 'published', 'editor',
    'university', 'department', 'iran', 'update', 'last', 'weekly',
    'schedule', 'fax', 'faculty', 'associate', 'professor', 'assistant',
    # برچسب‌های عمومیِ بخش‌بندی صفحه (خودِ این کلمات موضوع نیستند)
    'research', 'interest', 'interests', 'publications', 'introduction',
    'biography', 'overview', 'summary', 'profile',
    # کلمات عمومیِ سوابق شغلی/تحصیلی (نه موضوع پژوهشی) — لایه‌ی دومِ
    # محافظتی، چون فیلتر اصلی حذفِ کل خطِ حاوی سال است؛ این‌ها فقط برای
    # مواقعی است که همین کلمات جای دیگری از صفحه هم تکرار شوند
    'visiting', 'researcher', 'scientist', 'academic', 'phd', 'msc', 'bsc',
    'spring', 'summer', 'autumn', 'winter', 'semester',
    # کلمات عمومیِ منوی سایت/ناوبری و حروف ربط بی‌معنا که هیچ سیگنال
    # موضوعی ندارند ولی ممکن است از منوی صفحه یا عنوان یک مقاله نشت کنند
    'tools', 'apply', 'web', 'using', 'not', 'search', 'menu',
    'photo', 'album', 'directory', 'people', 'life',
    # کلمات عمومیِ آکادمیک که در نام دانشکده/آدرس/عنوان مجله زیاد تکرار
    # می‌شوند ولی به‌تنهایی موضوع پژوهشی خاصی را مشخص نمی‌کنند
    'information', 'computer', 'engineering', 'technology', 'science',
    'sciences', 'analysis', 'electronic', 'commerce', 'cognitive',
    'lab', 'laboratory',
}
# نام استان/شهرهای ایران: در صفحات دانشگاهی به‌خاطر تکرار در آدرس، سوابق
# تحصیلی و محل کنفرانس‌ها بارها تکرار می‌شوند، ولی موضوع پژوهشی نیستند —
# فقط محل جغرافیایی. بدون این فیلتر، این‌ها به‌اشتباه امتیاز بالا می‌گیرند.
IRAN_PLACES_EN = {
    'isfahan', 'tehran', 'shiraz', 'tabriz', 'mashhad', 'ahvaz', 'ahwaz',
    'karaj', 'qom', 'kermanshah', 'urmia', 'rasht', 'zahedan', 'hamedan',
    'hamadan', 'yazd', 'ardabil', 'bushehr', 'ilam', 'bojnord', 'birjand',
    'sanandaj', 'zanjan', 'semnan', 'gorgan', 'sari', 'shahrekord',
    'sabzevar', 'qazvin', 'kerman', 'arak', 'khorramabad',
}
IRAN_PLACES_FA = {
    'اصفهان', 'تهران', 'شیراز', 'تبریز', 'مشهد', 'اهواز', 'کرج', 'قم',
    'کرمانشاه', 'ارومیه', 'رشت', 'زاهدان', 'همدان', 'یزد', 'اردبیل',
    'بوشهر', 'ایلام', 'بجنورد', 'بیرجند', 'سنندج', 'زنجان', 'سمنان',
    'گرگان', 'ساری', 'شهرکرد', 'سبزوار', 'قزوین', 'کرمان', 'بندرعباس',
    'اراک', 'خرم', 'آباد',
}

_LATIN_RE = re.compile(r'^[A-Za-z ]+$')
_TRAILING_PUNCT = '،؛؟»«.,:;!"\'’‘“”-'
_CONNECTOR_RE = re.compile(r'\s*(?:,|،|;|/|\band\b|\bor\b|\bو\b|\bیا\b)\s*', re.IGNORECASE)
_FA_CHAR_RE = re.compile(r'[\u0600-\u06FF]')
# خط‌های بولت‌شده‌ای که شامل یک سال یا بازه‌ی سال داخل پرانتز هستند
# (مثل «Visiting Researcher, ... South Korea (2011)» یا
# «Ph.D. in Computer Engineering, ... (2007-2012)») تقریباً همیشه سوابق
# تحصیلی/شغلی‌اند، نه زمینه‌ی پژوهشی — با اینکه از همان علامت گلوله‌ی
# صفحه («⚫») استفاده می‌کنند و در ظاهر HTML هیچ فرقی با بولت‌های
# «Research Interest» ندارند.
_YEAR_PAREN_RE = re.compile(r'\([^()]{0,20}\d{4}')

# خیلی از پلتفرم‌های جدیدتر (مثل سامانه‌ی «رخ‌نما»ی دانشگاه‌های تهران/سمنان
# و مشابه‌شان) بخش‌های «اولویت‌های پژوهشی» یا «طرح درس» را نه با علامت
# بولت و نه با تگ <li>، بلکه فقط چند خط کوتاه پشت سر هم (هر کدام در یک
# <div> یا <span> جدا) می‌نویسند. چون این الگو به هیچ تگ خاصی وابسته
# نیست، باید از روی خودِ متن (یک هدینگ کوتاهِ شناخته‌شده، و به‌دنبالش چند
# خط کوتاهِ غیرجمله‌ای) تشخیص داده بشه.
FLAT_LIST_HEADINGS = (
    'اولویت های پژوهشی', 'اولویت‌های پژوهشی', 'زمینه های پژوهشی',
    'زمینه‌های پژوهشی', 'علایق پژوهشی', 'زمینه های کاری', 'زمینه‌های کاری',
    'مهارت ها', 'مهارت‌ها', 'دروس', 'طرح درس', 'طرح دروس', 'پروژه ها',
    'پروژه‌ها', 'تخصص ها', 'تخصص‌ها', 'گرایش', 'کلیدواژه', 'کلمات کلیدی',
    'research interest', 'research interests', 'research priorities',
    'areas of interest', 'fields of interest', 'expertise', 'skills',
    'courses', 'courses taught', 'teaching', 'projects', 'keywords',
)
FLAT_LIST_HEADING_MAX_LEN = 40
FLAT_LIST_MAX_LINES = 12
FLAT_LIST_MAX_SCAN = 30
FLAT_LIST_LINE_MAX_LEN = 90
# این‌ها خودشان جزو فهرست‌های موضوعی نیستند، ولی اگر بلافاصله بعد از یک
# بلوکِ «اولویت‌های پژوهشی» ظاهر بشوند، یعنی آن بخش تمام شده و بخش بعدی
# (که معمولاً متن بلند/غیرفهرستی دارد، مثل «انتشارات») شروع شده — پس
# باید بلوک را همینجا متوقف کرد، نه اینکه خطِ اولِ آن بخش را هم اشتباهی
# جزو فهرست قبلی حساب کرد.
FLAT_LIST_STOP_WORDS = (
    'انتشارات', 'مقالات', 'رزومه', 'درباره من', 'درباره',
    'publications', 'about me', 'resume', 'biography',
)

# برای صفحاتی که کاملاً روایی/پاراگرافی نوشته شده‌اند (نه فهرست بولت‌دار،
# نه چند خط کوتاه پشت سر هم) — یعنی موضوعات داخل یک جمله‌ی کامل آمده‌اند،
# مثل «زمینه‌های پژوهشی او شامل نانوفوتونیک، پلاسمونیک و ... می‌شود».
# دو دسته عبارتِ محرک داریم: محرک‌های قوی که به‌تنهایی کافی‌اند، و
# محرک‌های ضعیف («شامل»/«include») که چون در هر جمله‌ای ممکن است پیدا
# شوند (حتی چکیده‌ی یک مقاله)، فقط وقتی قبول می‌شوند که در همان جمله یک
# کلمه‌ی زمینه‌ساز (پژوهش/تخصص/زمینه/...) هم باشد.
TOPIC_STRONG_TRIGGERS = (
    'زمینه های پژوهشی', 'زمینه‌های پژوهشی', 'علاقه مندی های پژوهشی',
    'علاقه‌مندی‌های پژوهشی', 'زمینه های تحقیقاتی', 'زمینه‌های تحقیقاتی',
    'حوزه های پژوهشی', 'حوزه‌های پژوهشی', 'اولویت های پژوهشی',
    'research interests include', 'research interests are',
    'areas of interest include', 'specializes in', 'focuses on',
    'focused on', 'interested in', 'working on', 'works on',
)
TOPIC_WEAK_TRIGGERS = ('شامل', 'عبارتند از', 'include', 'includes', 'such as')
TOPIC_CONTEXT_WORDS = (
    'پژوهش', 'زمینه', 'تخصص', 'علاق', 'مهارت', 'گرایش',
    'research', 'interest', 'expertise', 'specializ', 'focus', 'skill',
)
TOPIC_SEGMENT_MAX_LEN = 40
TOPIC_TRAILING_VERBS_RE = re.compile(
    r'\s*(می\s*شود|می‌شود|می\s*باشد|می‌باشد|است|هستند)\s*\.?\s*$'
)


class ProfileRecommender:
    def __init__(self, engine: SmartProjectSearchEngine, ontology_path: str = None):
        self.engine = engine
        self.ontology_path = ontology_path  # برای پل‌زدن انگلیسی-فارسی با Groq لازم است

    # ------------------------------------------------------------------
    # دریافت و استخراج متن صفحه
    # ------------------------------------------------------------------

    @staticmethod
    def _is_contact_line(text: str) -> bool:
        CONTACT_LABELS = (
            'email', 'e-mail', 'phone', 'tel', 'fax', 'address',
            # خط‌های متادیتای بیوگرافیک دیگر که هیچ سیگنال موضوعی ندارند
            'weekly schedule', 'schedule', 'last update', 'updated',
        )
        low = text.strip().lower()
        return any(low.startswith(lbl) for lbl in CONTACT_LABELS)

    def _extract_flat_list_blocks(self, raw_text: str) -> list:
        """اگر یک هدینگ کوتاهِ شناخته‌شده (مثل «اولویت‌های پژوهشی» یا «طرح
        درس») پیدا شد، چند خط کوتاهِ بعدش را (تا زمانی که به یک خط طولانی/
        جمله‌ای یا هدینگ دیگر برسیم) به‌عنوان آیتم‌های آن فهرست برمی‌گرداند
        — بدون هیچ وابستگی به تگ HTML خاص."""
        lines = [l.strip() for l in raw_text.split('\n')]
        lines = [l for l in lines if l]
        lower_lines = [l.lower() for l in lines]
        n = len(lines)
        results = []
        i = 0
        while i < n:
            is_heading = (
                len(lines[i]) < FLAT_LIST_HEADING_MAX_LEN
                and any(h in lower_lines[i] for h in FLAT_LIST_HEADINGS)
            )
            if is_heading:
                j = i + 1
                collected = 0
                scanned = 0
                while j < n and collected < FLAT_LIST_MAX_LINES and scanned < FLAT_LIST_MAX_SCAN:
                    candidate = lines[j]
                    scanned += 1
                    if (len(candidate) < FLAT_LIST_HEADING_MAX_LEN
                            and any(h in lower_lines[j] for h in FLAT_LIST_HEADINGS)):
                        break  # به هدینگ بعدی رسیدیم؛ بلوک تمام شد
                    if (len(candidate) < FLAT_LIST_HEADING_MAX_LEN
                            and any(s in lower_lines[j] for s in FLAT_LIST_STOP_WORDS)):
                        break  # به یک بخشِ غیرفهرستی رسیدیم (مثل «انتشارات»)؛ بلوک تمام شد
                    if len(candidate) > FLAT_LIST_LINE_MAX_LEN:
                        break  # این دیگر یک آیتم کوتاه نیست، بلکه جمله/پاراگراف است
                    if _YEAR_PAREN_RE.search(candidate) or self._is_contact_line(candidate):
                        j += 1
                        continue
                    results.append(candidate)
                    collected += 1
                    j += 1
                i = j
            else:
                i += 1
        return results

    def _extract_sentence_topic_lists(self, raw_text: str) -> list:
        """برای صفحاتی که کاملاً روایی/پاراگرافی نوشته شده‌اند: جمله‌هایی
        که یک عبارتِ معرفی‌کننده‌ی فهرست دارند (مثل «... شامل X، Y و Z
        می‌شود») را پیدا کرده و موضوعات داخلشان را از هم جدا می‌کند."""
        norm_text = self.engine.normalize_persian(raw_text)
        sentences = re.split(r'(?<=[.!؟])\s+|\n+', norm_text)
        results = []
        for sent in sentences:
            sent = sent.strip()
            if not sent or len(sent) > 400:
                continue
            low = sent.lower()

            trigger_idx = None
            for trig in TOPIC_STRONG_TRIGGERS:
                idx = low.find(trig)
                if idx != -1:
                    trigger_idx = idx + len(trig)
                    break
            if trigger_idx is None:
                for trig in TOPIC_WEAK_TRIGGERS:
                    idx = low.find(trig)
                    if idx != -1 and any(c in low for c in TOPIC_CONTEXT_WORDS):
                        trigger_idx = idx + len(trig)
                        break
            if trigger_idx is None:
                continue

            after = sent[trigger_idx:]
            after = TOPIC_TRAILING_VERBS_RE.sub('', after)
            for segment in _CONNECTOR_RE.split(after):
                seg = segment.strip(_TRAILING_PUNCT + ' ')
                if seg and len(seg) <= TOPIC_SEGMENT_MAX_LEN:
                    results.append(seg)
        return results

    def fetch_page(self, url: str, timeout: int = 12) -> dict:
        headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; ProjectRecommenderBot/1.0)'
        }

        # چون این آدرس مستقیم از ورودی کاربر می‌آید (یک فرم عمومی)، قبل از هر
        # درخواست شبکه‌ای باید مطمئن شویم فقط http/https است (خطر SSRF).
        parsed = urlparse(url)
        if parsed.scheme not in ('http', 'https'):
            return {
                'ok': False,
                'error': 'فقط آدرس‌های http یا https پشتیبانی می‌شوند.',
                'weighted_text': [], 'identity_words': set(),
            }

        try:
            resp = requests.get(url, headers=headers, timeout=timeout, verify=False)
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            return {'ok': False, 'error': f'خطا در دریافت صفحه: {e}', 'weighted_text': [], 'identity_words': set()}

        resp.encoding = resp.apparent_encoding or resp.encoding
        soup = BeautifulSoup(resp.text, 'html.parser')

        for tag in soup(['script', 'style', 'noscript']):
            tag.decompose()

        # منوی ناوبری بالای صفحه (لینک‌های کوتاه مثل «Home»، «About Us»،
        # «Tools») هیچ ارزش موضوعی ندارد؛ باید همین اول پاک شود، قبل از
        # اینکه هر تگ بولد/تیتر داخلش استخراج بشه.
        for nav_tag in soup.find_all(['nav', 'header']):
            nav_tag.decompose()

        weighted_text = []
        identity_words = set()  # کلمات نام/عنوان خودِ شخص؛ از کلیدواژه‌های موضوعی کنار گذاشته می‌شوند

        if soup.title and soup.title.string:
            identity_words |= self._words_of(soup.title.string)

        h1 = soup.find('h1')
        if h1:
            identity_words |= self._words_of(h1.get_text(' ', strip=True))

        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc and meta_desc.get('content'):
            weighted_text.append((meta_desc['content'], 3))
        meta_kw = soup.find('meta', attrs={'name': 'keywords'})
        if meta_kw and meta_kw.get('content'):
            weighted_text.append((meta_kw['content'], 4))

        for level, weight in [('h1', 2), ('h2', 3), ('h3', 2.5)]:
            for tag in soup.find_all(level):
                text = tag.get_text(' ', strip=True)
                if text and not self._is_contact_line(text):
                    weighted_text.append((text, weight))

        # صفحات دانشگاهیِ قدیمی معمولاً به‌جای h2/h3 معنایی، از بولد یا
        # فونت درشت برای عنوان بخش‌ها استفاده می‌کنند (مثل «Research
        # Interest:»)، ولی گاهی هم اطلاعات تماس («Phone:»، «Fax:») را هم
        # همین‌طور بولد می‌کنند — باید همین‌جا هم فیلتر بشه، وگرنه با وزن
        # هدینگ (نه وزن متن عمومی) وارد امتیازدهی می‌شه.
        for tag in soup.find_all(['b', 'strong']):
            # اگر بولد داخل یک لینک باشد، یا خودش یک لینک را کامل دربر
            # گرفته باشد، به‌احتمال زیاد آیتم منوی ناوبری است، نه تیتر محتوا.
            if tag.find_parent('a') is not None:
                continue
            if tag.find('a') is not None:
                continue
            text = tag.get_text(' ', strip=True)
            if text and len(text) < 60 and not self._is_contact_line(text):
                weighted_text.append((text, 2.5))

        # موارد فهرست‌شده (چه با تگ واقعی <li>، چه فقط با علامت گلوله در متن
        # ساده مثل «⚫ Data Mining and Machine Learning») معمولاً دقیقاً همان
        # چیزی هستند که شخص می‌خواهد به‌عنوان زمینه‌ی کاری‌اش برجسته کند —
        # ولی گاهی اطلاعات تماس هم به همین شکل بولت نوشته می‌شود (مثل آدرس
        # در نمونه‌ی واقعی که تست کردیم)، پس اینجا هم باید فیلتر بشه.
        BULLET_CHARS = ('⚫', '•', '●', '▪', '◦', '‣', '·')
        for tag in soup.find_all('li'):
            text = tag.get_text(' ', strip=True)
            if text and not self._is_contact_line(text) and not _YEAR_PAREN_RE.search(text):
                weighted_text.append((text, 3.5))

        for line in soup.get_text('\n').split('\n'):
            line = line.strip()
            if line and line[0] in BULLET_CHARS:
                clean = line.lstrip(''.join(BULLET_CHARS)).strip()
                if clean and not self._is_contact_line(clean) and not _YEAR_PAREN_RE.search(clean):
                    weighted_text.append((clean, 3.5))
        for tag in soup.find_all('p'):
            text = tag.get_text(' ', strip=True)
            if text and text[0] in BULLET_CHARS:
                clean = text.lstrip(''.join(BULLET_CHARS)).strip()
                if clean and not self._is_contact_line(clean) and not _YEAR_PAREN_RE.search(clean):
                    weighted_text.append((clean, 3.5))

        # پوشش پلتفرم‌هایی که فهرست را نه با بولت نه با <li> بلکه فقط با
        # چند خط کوتاه پشت سر هم زیر یک هدینگ می‌نویسند (نمونه‌ی واقعی:
        # سامانه‌ی «رخ‌نما»ی دانشگاه سمنان/تهران که بخش «اولویت‌های
        # پژوهشی» و «طرح درس» را این‌طور می‌نویسد)
        for item in self._extract_flat_list_blocks(soup.get_text('\n')):
            weighted_text.append((item, 3.5))

        # پوشش صفحاتی که کاملاً روایی/پاراگرافی نوشته شده‌اند (نه فهرست
        # بولت‌دار، نه چند خط کوتاه) — یعنی زمینه‌های پژوهشی داخل یک جمله‌ی
        # کامل آمده‌اند، مثل «زمینه‌های پژوهشی او شامل X، Y و Z می‌شود»
        for item in self._extract_sentence_topic_lists(soup.get_text(' ', strip=True)):
            weighted_text.append((item, 3.5))

        # متن عمومیِ باقی‌مانده‌ی صفحه (شامل فهرست بلند انتشارات و متن‌های
        # پراکنده) وزن پایین‌تری می‌گیرد، چون معمولاً حجمش خیلی بیشتر از
        # بخش‌های کوتاه و هدفمند بالاست و بدون این کاهشِ وزن، صرفاً به‌خاطر
        # حجمش بر آن‌ها غلبه می‌کند.
        body_lines = []
        for line in soup.get_text('\n').split('\n'):
            line = line.strip()
            if not line or self._is_contact_line(line):
                continue
            body_lines.append(line)
        body_text = ' '.join(body_lines)
        if body_text:
            weighted_text.append((body_text, 0.6))

        total_len = sum(len(t) for t, _ in weighted_text)
        if total_len < 80:
            return {
                'ok': False,
                'error': (
                    'متن قابل‌استخراج از این صفحه خیلی کم است — احتمالاً محتوای '
                    'اصلی صفحه با جاوااسکریپت رندر می‌شود، یا در یک frame/iframe جدا '
                    'قرار دارد، و این روش (دریافت HTML ایستا) برایش کافی نیست.'
                ),
                'weighted_text': weighted_text, 'identity_words': identity_words,
            }

        return {'ok': True, 'error': None, 'weighted_text': weighted_text, 'identity_words': identity_words}

    def _words_of(self, text: str) -> set:
        norm = self.engine.normalize_persian(text)
        raw = re.findall(r'[\w\u0600-\u06FF]+', norm, flags=re.UNICODE)
        return {w.strip(_TRAILING_PUNCT) for w in raw if w.strip(_TRAILING_PUNCT)}

    # ------------------------------------------------------------------
    # استخراج عبارت‌های کوتاهِ چندمفهومی از یک خط هدینگ‌گونه
    # ------------------------------------------------------------------

    def _phrase_candidates_from_line(self, text: str, max_line_words: int = 8) -> list:
        """
        خط‌های کوتاهِ هدینگ‌گونه (بولت/تیتر) گاهی چند مفهوم مجزا را با
        «and»/«و»/کاما به هم وصل می‌کنند (مثل «Data Mining and Machine
        Learning»). شکستن چنین خطی به تک‌کلمه، معنای «Machine Learning»
        را به دو تک‌کلمه‌ی گمراه‌کننده‌ی «Machine» و «Learning» تبدیل
        می‌کند. این تابع به‌جای آن، هر مفهوم را به‌عنوان یک عبارت ۲-۴
        کلمه‌ای کامل نگه می‌دارد.
        """
        words = text.split()
        if not (1 < len(words) <= max_line_words):
            return []

        phrases = []
        for chunk in _CONNECTOR_RE.split(text):
            chunk = chunk.strip(_TRAILING_PUNCT + ' ')
            if not chunk:
                continue
            n_words = len(chunk.split())
            if 2 <= n_words <= 4:
                phrases.append(chunk)
        return phrases

    # ------------------------------------------------------------------
    # استخراج کلیدواژه (تک‌کلمه با کاهش اثر تکرار صرف + عبارتِ چندکلمه‌ای)
    # ------------------------------------------------------------------

    def extract_keywords(self, weighted_text: list, identity_words: set, top_n: int = 30) -> dict:
        raw_counts = Counter()
        section_boost = {}
        phrase_counts = Counter()
        phrase_boost = {}
        # برای فیلتر سریعِ عبارت‌هایی که شامل نام صاحب صفحه‌اند (چون فیلتر
        # identity_words روی تک‌کلمه است، ولی نام کامل در خط‌های استناددهی
        # مثل «Reza Shafiloo, Marjan Kaedi» به‌صورت یک عبارت دوکلمه‌ای هم
        # می‌تواند استخراج شود)
        identity_lower = {w.lower() for w in identity_words}

        for text, weight in weighted_text:
            # فقط برای خط‌های هدینگ‌گونه (نه متن عمومیِ وزن‌پایین) دنبال
            # عبارتِ چندکلمه‌ای بگرد — در متن عمومی، مرز جمله/عبارت مشخص
            # نیست و این کار فقط نویز اضافه می‌کند.
            if weight >= 2:
                for phrase in self._phrase_candidates_from_line(text):
                    p_words = [w for w in phrase.split() if len(w) >= 3 and w.lower() not in STOPWORDS_EN]
                    if len(p_words) < 2:
                        continue
                    if any(w.lower() in identity_lower for w in p_words):
                        continue  # عبارت شامل نام صاحب صفحه است، نه یک موضوع
                    phrase_counts[phrase] += 1
                    phrase_boost[phrase] = max(phrase_boost.get(phrase, 0), weight)

            norm_text = self.engine.normalize_persian(text)
            words = re.findall(r'[\w\u0600-\u06FF]+', norm_text, flags=re.UNICODE)
            for w in words:
                w = w.strip(_TRAILING_PUNCT)
                if len(w) < 3:
                    continue
                low = w.lower()
                if low in STOPWORDS_FA or low in STOPWORDS_EN:
                    continue
                if low in IRAN_PLACES_EN or w in IRAN_PLACES_FA:
                    continue
                if w.isdigit():
                    continue
                if w in identity_words:
                    continue  # نام/عنوان خودِ شخص، نه یک موضوع پژوهشی
                raw_counts[w] += 1
                section_boost[w] = max(section_boost.get(w, 0), weight)

        # به‌جای کاهش لگاریتمی (که هنوز اجازه می‌داد کلمات خیلی پرتکرار در متن
        # عمومی صفحه، مثل نام نویسنده در فهرست مقالات یا اسم دانشکده در
        # آدرس، بر کلمات کم‌تکرار ولی مهمِ فهرست‌شده در «Research Interest»
        # غلبه کنند)، یک سقف سخت روی تعداد تکرار می‌گذاریم.
        REPEAT_CAP = 3
        scored = {}
        for w, n in raw_counts.items():
            scored[w] = round(min(n, REPEAT_CAP) * section_boost[w], 3)
        for p, n in phrase_counts.items():
            scored[p] = round(min(n, REPEAT_CAP) * phrase_boost[p], 3)

        top_keywords = dict(sorted(scored.items(), key=lambda kv: kv[1], reverse=True)[:top_n])
        return top_keywords

    # ------------------------------------------------------------------
    # پل‌زدن بین انگلیسی و فارسی با Groq (و ذخیره‌ی دائمی در آنتولوژی)
    # ------------------------------------------------------------------

    def bridge_english_keywords(self, keywords: dict, max_lookups: int = 8) -> dict:
        """
        برای کلیدواژه‌های انگلیسی (تک‌کلمه یا عبارتِ چندکلمه‌ای) که معادل
        فارسیِ شناخته‌شده‌ای در آنتولوژی/دیتاست ندارند، اول آنتولوژی محلی
        را چک می‌کند؛ فقط اگر آنجا هم نبود، از Groq معادل می‌گیرد و در
        همان آنتولوژی مشترک ذخیره می‌کند (هم برای همین بار، هم برای
        دفعات بعد). فقط برای معدودی از مهم‌ترین کلیدواژه‌ها (نه همه) این
        کار را می‌کند تا تعداد فراخوانی API محدود بماند.
        """
        if not self.ontology_path:
            return keywords

        english_terms = [w for w in keywords if _LATIN_RE.match(w)]
        # مهم‌ترین‌ها اول (وزن بیشتر) تا در سقفِ max_lookups، ارزشمندترین‌ها پوشش داده شوند
        english_terms.sort(key=lambda w: keywords[w], reverse=True)

        # عبارت‌های چندکلمه‌ای (مثل «Recommender Systems») را زودتر و با
        # اولویت بالاتر از تک‌کلمه‌های سازنده‌شان («Recommender», «Systems»)
        # پل می‌زنیم؛ چون هم به Groq بافتار دقیق‌تری می‌دهند، هم اگر عبارت
        # با موفقیت ترجمه شود، دیگر نیازی به لوکاپِ جداگانه برای هرکدام از
        # تک‌کلمه‌های داخلش نیست. بدون این اولویت‌بندی، وقتی «Recommender»
        # و «Systems» هر دو هم‌وزنِ بقیه‌ی تک‌کلمه‌ها باشند، ممکن است بودجه‌ی
        # ۸-تاییِ لوکاپ قبل از رسیدن به خودِ «Recommender Systems» تمام شود
        # و مهم‌ترین کلیدواژه‌ی صفحه اصلاً ترجمه نشود.
        phrase_terms = [w for w in english_terms if ' ' in w]
        covered_by_phrase = set()
        for p in phrase_terms:
            covered_by_phrase |= {w.lower() for w in p.split()}
        single_terms = [w for w in english_terms if ' ' not in w and w.lower() not in covered_by_phrase]
        english_terms = phrase_terms + single_terms

        try:
            from modules.groq_ontology import (
                GroqOntologyGenerator, check_existing_word, save_word_to_ontology
            )
        except Exception:
            return keywords  # اگر ماژول Groq در دسترس نبود، بدون پل‌زدن ادامه بده

        gen = None
        lookups_done = 0
        bridged = dict(keywords)

        for term in english_terms:
            if lookups_done >= max_lookups:
                break

            low = term.lower()
            # اگر خودِ کلمه یا معادلش قبلاً در دیتاست/آنتولوژی شناخته‌شده است، نیازی به Groq نیست
            if low in self.engine.vocab or term in self.engine.vocab:
                continue

            existing = check_existing_word(self.ontology_path, low)
            if existing is None:
                if gen is None:
                    gen = GroqOntologyGenerator()
                relations = gen.generate_relations(term)
                lookups_done += 1
                if relations.get('_error'):
                    continue
                existing = save_word_to_ontology(
                    self.ontology_path, low, relations,
                    ask_confirmation=False, overwrite=False, vocab=self.engine.vocab
                )

            # exactMatch معادل دقیق است و اولویت دارد. broadMatch فقط وقتی
            # استفاده می‌شود که exactMatch هیچ نتیجه‌ای نداده باشد — نه به‌عنوان
            # مکملِ exactMatch. چون اگر exactMatch موفق باشد (مثلاً «عاطفی»/
            # «احساسی» برای Affective)، افزودن broadMatch («روانی») فقط ریسک
            # می‌آورد بدون فایده: اگر عناوین پروژه دقیقاً همان کلمه‌ی exactMatch
            # را نداشته باشند (که برای حوزه‌های خیلی تخصصی معمول است)، broadMatch
            # ممکن است match واقعی پیدا کند اما برای مفهومی گسترده‌تر و نادرست
            # (مثلاً «روانی» به‌معنای بالینی، نه «عاطفی» به‌معنای محاسباتی)،
            # و چون تنها منبع match باقی می‌ماند، غالب می‌شود.
            exact = existing.get('exactMatch', [])
            broad = existing.get('broadMatch', [])
            accepted = 0
            for pw in exact:
                if accepted >= 2:
                    break
                norm_pw = self.engine.normalize_persian(pw).strip()
                if not norm_pw or not _FA_CHAR_RE.search(norm_pw):
                    continue  # چیزی که اصلاً فارسی نیست را قبول نکن
                if norm_pw in STOPWORDS_FA or norm_pw in bridged:
                    continue
                bridged[norm_pw] = keywords[term]
                accepted += 1
            if accepted == 0:
                for pw in broad:
                    if accepted >= 2:
                        break
                    norm_pw = self.engine.normalize_persian(pw).strip()
                    if not norm_pw or not _FA_CHAR_RE.search(norm_pw):
                        continue
                    if norm_pw in STOPWORDS_FA or norm_pw in bridged:
                        continue
                    bridged[norm_pw] = round(keywords[term] * 0.5, 3)
                    accepted += 1

        # نکته‌ی مهم: معادل‌های فارسی همیشه به انتهای دیکشنری اضافه می‌شوند
        # (چون در پایتون ترتیب درج حفظ می‌شود، نه ترتیب امتیاز)، پس اگر اینجا
        # دوباره بر اساس امتیاز مرتب نشود، هر جای دیگری که فقط «N تای اول» را
        # نشان می‌دهد (مثلاً پیش‌نمایش کلیدواژه در app.py)، هیچ‌وقت به این
        # کلیدواژه‌های فارسیِ تازه‌پل‌خورده نمی‌رسد — حتی اگر امتیازشان از
        # خیلی از کلیدواژه‌های انگلیسیِ اصلی بالاتر باشد.
        return dict(sorted(bridged.items(), key=lambda kv: kv[1], reverse=True))

    # ------------------------------------------------------------------
    # توصیه‌ی نهایی
    # ------------------------------------------------------------------

    def recommend(self, url: str, top_k: int = 10, top_keywords_n: int = 30) -> dict:
        page = self.fetch_page(url)
        if not page['ok']:
            return {'ok': False, 'error': page['error'], 'keywords': {}, 'projects': [], 'total_matches': 0}

        keywords = self.extract_keywords(page['weighted_text'], page['identity_words'], top_keywords_n)
        if not keywords:
            return {
                'ok': False,
                'error': 'هیچ کلیدواژه‌ی معناداری از صفحه استخراج نشد.',
                'keywords': {}, 'projects': [], 'total_matches': 0,
            }

        keywords = self.bridge_english_keywords(keywords)

        # وزن هر کلیدواژه = (اهمیتش در صفحه) × (نایاب‌بودنش در دیتاست پروژه‌ها).
        # این باعث می‌شود کلیدواژه‌های عمومی مثل «دانشگاه» یا «پژوهش» کمتر از
        # کلیدواژه‌های خاص و تخصصی اثر بگذارند.
        weighted_terms = {}
        for kw, page_weight in keywords.items():
            idf = self.engine.idf_scores.get(kw, 0.5)
            weighted_terms[kw] = round(page_weight * idf, 3)

        scored = self.engine.score_titles_by_weighted_terms(weighted_terms, top_k)

        return {
            'ok': True,
            'error': None,
            'keywords': keywords,
            'total_matches': scored['total_matches'],
            'projects': scored['projects'],
        }