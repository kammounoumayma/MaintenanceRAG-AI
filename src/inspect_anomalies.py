
import json
import re
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CORPUS_PATH = (
    BASE_DIR / "data" / "processed" / "corpus_raw.json"
)

with open(CORPUS_PATH, encoding="utf-8") as file:
    corpus = json.load(file)

pattern = (
    r"[\uFFFD\uE000-\uF8FF"
    r"\x00-\x08\x0B\x0C\x0E-\x1F]"
)

print("=" * 60)
print("INSPECTION DU CARACTERE SUSPECT")
print("=" * 60)

for record in corpus:

    if record["page_id"] != "DOC03_P002":
        continue

    text = record["text"]

    print(f"Page : {record['page_id']}")

    for match in re.finditer(pattern, text):

        char = match.group()
        position = match.start()

        print(f"Position : {position}")
        print(f"Caractere : {repr(char)}")
        print(f"Unicode : U+{ord(char):04X}")
        print(
            "Nom Unicode :",
            unicodedata.name(char, "INCONNU")
        )

        context = text[
            max(0, position - 80):position + 81
        ]

        print(f"Contexte : {context!r}")

print("=" * 60)
print("Inspection terminee.")
