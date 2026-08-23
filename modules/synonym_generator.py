# -*- coding: utf-8 -*-
import json
import os
import re
import torch

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_BATCH_SIZE = 3
MAX_CONTEXT_TITLES_PER_WORD = 3

_MOSTLY_DIGITS = re.compile(r"^[0-9]+[a-zA-Zا-ی]{0,3}$|^[a-zA-Zا-ی]{0,3}[0-9]+$")
_NON_PERSIAN_CHARS = re.compile(r"[^\u0600-\u06FF0-9a-zA-Z\s\u200c\-]")

BLACKLIST_WORDS = {"mass", "api", "aml", "alm"}


def _is_clean_persian_string(s: str) -> bool:
    return not _NON_PERSIAN_CHARS.search(s)


def is_meaningful_keyword(word: str) -> bool:
    if not word or len(word) < 2:
        return False
    if word.lower() in BLACKLIST_WORDS:
        return False
    if _MOSTLY_DIGITS.match(word):
        return False
    return True


def load_model(model_name: str = DEFAULT_MODEL_NAME):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"در حال لود مدل: {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    print("مدل با موفقیت لود شد. دستگاه:", "GPU" if torch.cuda.is_available() else "CPU")
    return model, tokenizer


def build_word_contexts(candidates: list, concept_index: dict, max_titles: int = MAX_CONTEXT_TITLES_PER_WORD) -> dict:
    word_contexts = {w: [] for w in candidates}
    if not concept_index:
        return word_contexts

    candidate_set = set(candidates)
    for entry in concept_index.values():
        title = entry.get("title", "")
        tokens = entry.get("tokens", [])
        for tok in tokens:
            if tok in candidate_set and len(word_contexts[tok]) < max_titles:
                word_contexts[tok].append(title)
    return word_contexts


def _build_context_prompt(word_contexts: dict) -> str:
    lines = []
    for w, contexts in word_contexts.items():
        if contexts:
            examples = " | ".join(contexts[:2])
            lines.append(f"- واژه: {w} (نمونه عناوین: {examples})")
        else:
            lines.append(f"- واژه: {w}")
            
    words_list_str = "\n".join(lines)

    return (
        "تو یک مهندس داده و متخصص هستی‌شناسی (Ontology) تخصصی پروژه‌های مهندسی و صنعتی هستی.\n"
        "وظیفه تو تولید مترادف‌های دقیق فارسی، اصطلاحات هم‌معنی صنعتی، و شکل‌های مختلف نیم‌فاصله برای واژه‌های ورودی است.\n\n"
        "قوانین بسیار مهم:\n"
        "۱. تمام کلمات خروجی باید ۱۰۰٪ به زبان و حروف فارسی باشند. از آوردن کلمات با حروف لاتین/انگلیسی اکیداً خودداری کن.\n"
        "۲. برای واژه‌های تخصصی مهندسی، معادل و مترادف رایج فارسی آن‌ها در صنعت را بگو (مثلاً: کریستالیزاسیون -> تبلور، هیدرودینامیک -> پویایی شاره‌ها).\n"
        "۳. از ساخت عبارات طولانی یا جملات توصیفی خودداری کن (حداکثر ۲ یا ۳ کلمه).\n"
        "۴. خود واژه ورودی را در لیست مترادف‌ها تکرار نکن.\n"
        "۵. خروجی باید دقیقاً و فقط یک JSON معتبر باشد که کلیدهای آن دقیقاً همان کلمات ورودی باشند.\n\n"
        "مثال خروجی صحیح:\n"
        "{\n"
        '  "کریستالیزاسیون": ["تبلور", "بلورسازی"],\n'
        '  "هیدرودینامیک": ["پویایی شاره‌ها", "دینامیک مایعات"],\n'
        '  "هایپراسپکترال": ["ابرطیفی", "هایپر اسپکترال"],\n'
        '  "گرگان": []\n'
        "}\n\n"
        f"کلمات ورودی:\n{words_list_str}\n\n"
        "خروجی JSON:"
    )


def _generate(prompt: str, model, tokenizer, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": prompt}]
    
    chat_prompt = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,              # Greedy Decoding
            temperature=0.0,             # قطعی بودن خروجی JSON
            pad_token_id=tokenizer.eos_token_id,
        )
    
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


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


def _clean_synonym_list(synonyms, exclude_word: str) -> list:
    if not isinstance(synonyms, list):
        return []
    cleaned = []
    for s in synonyms:
        if not isinstance(s, str):
            continue
        s_clean = s.strip()
        
        # ۱. اکیداً نباید هیچ حرف/کاراکتر انگلیسی داشته باشد (حتی وسط کلمه)
        if re.search(r'[a-zA-Z]', s_clean):
            continue
        # ۲. نباید عیناً خود کلمه ورودی باشد
        if s_clean == exclude_word:
            continue
        # ۳. طول عبارت نباید بیشتر از ۳ کلمه باشد
        if len(s_clean.split()) > 3:
            continue
        # ۴. چک کردن حروف فارسی
        if len(s_clean) > 1 and _is_clean_persian_string(s_clean):
            cleaned.append(s_clean)
            
    return list(dict.fromkeys(cleaned))

def load_ontology(ontology_path: str) -> dict:
    if os.path.exists(ontology_path):
        with open(ontology_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_ontology(ontology: dict, ontology_path: str):
    os.makedirs(os.path.dirname(ontology_path), exist_ok=True)
    with open(ontology_path, "w", encoding="utf-8") as f:
        json.dump(ontology, f, ensure_ascii=False, indent=2, sort_keys=True)


def build_or_update_ontology(
        all_keywords: list,
        ontology_path: str,
        model,
        tokenizer,
        concept_index: dict = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        save_every_batches: int = 10,
        limit: int = None,
):
    ontology = load_ontology(ontology_path)
    candidates = [w for w in all_keywords if is_meaningful_keyword(w) and w not in ontology]

    if limit:
        candidates = candidates[:limit]

    word_contexts = build_word_contexts(candidates, concept_index)

    print(f"تعداد کلمات باقی‌مانده برای پردازش: {len(candidates)}")
    words_list = list(candidates)
    batches = [words_list[i: i + batch_size] for i in range(0, len(words_list), batch_size)]

    for b_idx, batch in enumerate(batches, start=1):
        sub_dict = {w: word_contexts[w] for w in batch}
        prompt = _build_context_prompt(sub_dict)
        raw = _generate(prompt, model, tokenizer, max_new_tokens=80 * len(batch) + 50)
        parsed = _parse_json_object(raw)

        batch_result = {}
        for w in batch:
            raw_syns = parsed.get(w, [])
            batch_result[w] = _clean_synonym_list(raw_syns, exclude_word=w)

        ontology.update(batch_result)
        for w, syns in batch_result.items():
            print(f"  '{w}' -> {syns}")
        print(f"[دسته {b_idx}/{len(batches)}] {len(batch)} کلمه پردازش شد")

        if b_idx % save_every_batches == 0:
            save_ontology(ontology, ontology_path)

    save_ontology(ontology, ontology_path)
    print(f"\nآنتولوژی ذخیره شد در: {ontology_path}")
    print(f"تعداد کل کلمات: {len(ontology)}")
    return ontology
