import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
INPUT_PARQUET = ROOT / "data" / "arxiv_subset.parquet"
INPUT_EMBEDDINGS = ROOT / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
METRIC = "cosine"  # ембеддинги нормалізовані: cosine == dotproduct
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів
CLOUD, REGION = "aws", "us-east-1"


def clean(value, max_len=None) -> str:
    """NaN -> '', переноси рядків -> пробіли, обрізання до max_len."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = " ".join(str(value).split())
    return text[:max_len] if max_len else text


def pick(row: pd.Series, *names, default=None):
    """Повертає перше наявне поле з names (назви колонок можуть відрізнятися)."""
    for name in names:
        if name in row.index and pd.notna(row[name]):
            return row[name]
    return default


# 1. Клієнт та індекс
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

existing = [idx["name"] for idx in pc.list_indexes()]
if INDEX_NAME not in existing:
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric=METRIC,
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(2)
else:
    print(f"Індекс '{INDEX_NAME}' вже існує.")

index = pc.Index(INDEX_NAME)

# 2. Дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
print(f"Записів: {len(df)}, ембеддингів: {embeddings.shape}")
print("Колонки датасету:", list(df.columns))

assert len(df) == len(embeddings), "Кількість записів і ембеддингів не збігається!"
assert embeddings.shape[1] == VECTOR_DIM, "Розмірність ембеддингів має бути 768!"

# 3-4. Формування та завантаження батчами
for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert"):
    end = min(start + BATCH_SIZE, len(df))
    vectors = []
    for i in range(start, end):
        row = df.iloc[i]
        categories = clean(pick(row, "categories", "category", default=""))
        year = pick(row, "year", default=0)

        vectors.append(
            {
                "id": f"paper_{i}",
                "values": embeddings[i].astype(float).tolist(),
                "metadata": {
                    "arxiv_id": clean(pick(row, "arxiv_id", "id", default="")),
                    "title": clean(pick(row, "title", default=""), 300),
                    "abstract": clean(pick(row, "abstract", default=""), 500),
                    "authors": clean(pick(row, "authors", default=""), 200),
                    "year": int(year),
                    "category": categories.split(" ")[0] if categories else "",
                },
            }
        )
    index.upsert(vectors=vectors)

# 5. Підсумок
time.sleep(10)
stats = index.describe_index_stats()
print(f"Загальна кількість векторів в індексі: {stats['total_vector_count']}")
