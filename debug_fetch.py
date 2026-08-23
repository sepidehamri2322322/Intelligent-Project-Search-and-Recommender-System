# debug_fetch.py
import sys
sys.path.insert(0, '.')
import requests
from modules.hybrid_search import SmartProjectSearchEngine
from modules.recommender import ProfileRecommender

engine = SmartProjectSearchEngine(
    excel_path="data/Prjlist.xlsx",
    ontology_json_path="ontology/ontology_relations.json"
)
rec = ProfileRecommender(engine, ontology_path="ontology/ontology_relations.json")

url = "https://engold.ui.ac.ir/~kaedi/"
resp = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=12, verify=False)
resp.encoding = resp.apparent_encoding or resp.encoding
html = resp.text

idx = html.find("Data Mining and Machine")
print("=== موقعیت پیدا شده در HTML خام:", idx, "===")
if idx != -1:
    print(html[max(0, idx-400):idx+100])
else:
    print("عبارت اصلاً در HTML خام پیدا نشد!")

print("\n\n=== نتیجه‌ی fetch_page (بعد از پردازش) ===")
result = rec.fetch_page(url)
print("identity_words:", result['identity_words'])
for text, weight in sorted(result['weighted_text'], key=lambda x: -x[1])[:25]:
    print(f"[{weight}] {text[:100]}")