from pathlib import Path

from modules.groq_ontology import (
    GroqOntologyGenerator,
    save_word_to_ontology
)

BASE_DIR = Path(__file__).resolve().parent

ontology_path = BASE_DIR / "ontology" / "ontology_relations.json"

generator = GroqOntologyGenerator()

word = "رباتیک"

print("در حال ارتباط با Groq ...")

relations = generator.generate_relations(word)

print("\nپاسخ Groq:\n")

print(relations)

save_word_to_ontology(
    str(ontology_path),
    word,
    relations
)

print("\n-----------------------------------")
print("کلمه داخل ontology_relations.json ذخیره شد.")
print("-----------------------------------")