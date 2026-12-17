
from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = (
    BASE_DIR / "data" / "raw"
    / "ATV320_quick_start_guide_FR.pdf"
)

OUTPUT_PATH = (
    BASE_DIR / "screenshots"
    / "08_suspicious_symbol.png"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TARGET = "\uf020"

with pymupdf.open(PDF_PATH) as pdf:

    page = pdf[1]
    blocks = page.get_text("rawdict")["blocks"]

    found = 0

    for block in blocks:

        if block["type"] != 0:
            continue

        for line in block["lines"]:
            for span in line["spans"]:
                for char in span["chars"]:

                    if char["c"] == TARGET:

                        rect = pymupdf.Rect(char["bbox"])

                        print("Caractere trouve")
                        print("Unicode : U+F020")
                        print("Police :", span["font"])
                        print("Position :", rect)

                        # Encadrer le symbole en rouge
                        page.draw_rect(
                            rect,
                            color=(1, 0, 0),
                            width=2
                        )

                        found += 1

    if found:

        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        pix.save(OUTPUT_PATH)

        print(f"\nSymboles localises : {found}")
        print(f"Image generee : {OUTPUT_PATH}")

    else:
        print("Symbole non localise.")

print("\nInspection terminee.")
