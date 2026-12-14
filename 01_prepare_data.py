# scripts/01_prepare_data.py
# Випадкова вибірка зі знімка arXiv (усі роки й категорії), ~10 000 статей.
# Запуск (з кореня проєкту): python scripts/01_prepare_data.py
import json
import random
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = ROOT / "data" / "arxiv_subset.parquet"

TARGET_RECORDS = 10_000
SAMPLE_RATE = 0.005  # ≈ 13-15 тис. кандидатів із файлу; потім беремо рівно 10 000
SEED = 42

random.seed(SEED)
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


def extract_year(paper: dict) -> int:
    """
    Рік із першої версії статті: це дата публікації на arXiv
    (update_date може бути на роки пізніше).
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """Рядок "Прізвище І., Прізвище І." з authors_parsed (до 10 авторів)."""
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    return paper.get("authors", "").replace("\n", " ")


records = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Читаємо датасет"):
        # Відсіюємо рядок ДО json.loads: це в рази швидше
        if random.random() > SAMPLE_RATE:
            continue
        line = line.strip()
        if not line:
            continue
        paper = json.loads(line)

        abstract = paper.get("abstract", "").strip()
        title = paper.get("title", "").strip()
        if not abstract or not title:
            continue

        # Перша з категорій ("cs.LG cs.AI" -> "cs.LG") вважається основною
        primary_category = paper.get("categories", "unknown").split()[0]

        records.append(
            {
                "id": paper["id"],
                "title": " ".join(title.split()),
                "abstract": " ".join(abstract.split()),
                "authors": format_authors(paper),
                "year": extract_year(paper),
                "category": primary_category,
            }
        )

df = pd.DataFrame(records)
print(f"\nКандидатів у вибірці: {len(df)}")

# Рівно TARGET_RECORDS (або всі, якщо їх менше)
if len(df) > TARGET_RECORDS:
    df = df.sample(n=TARGET_RECORDS, random_state=SEED).reset_index(drop=True)

print(f"Завантажено статей: {len(df)}")
print("\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print("\nКількість статей cs.LG:", int((df["category"] == "cs.LG").sum()))
print("\nРозподіл за роками (останні 10):")
print(df["year"].value_counts().sort_index().tail(10))
print(f"\nДіапазон років: {df['year'].min()}-{df['year'].max()}")
print("\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
