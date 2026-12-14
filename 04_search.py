import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
INPUT_PARQUET = ROOT / "data" / "arxiv_subset.parquet"
INPUT_EMBEDDINGS = ROOT / "embeddings" / "embeddings.npy"

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

# 1. Підключення до Pinecone та завантаження моделі
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)


# 2. Кодування запиту (так само, як документи: нормалізований вектор)
def encode_query(text: str) -> np.ndarray:
    return model.encode(text, normalize_embeddings=True)


def search(query: str, filter: dict | None = None, top_k: int = TOP_K) -> list[dict]:
    """Семантичний пошук у Pinecone. Повертає список словників з метаданими."""
    kwargs = dict(
        vector=encode_query(query).astype(float).tolist(),
        top_k=top_k,
        include_metadata=True,
    )
    if filter:
        kwargs["filter"] = filter
    response = index.query(**kwargs)
    return [{"score": m.score, **(m.metadata or {})} for m in response.matches]


def show(results: list[dict]) -> None:
    if not results:
        print("  (нічого не знайдено)")
        return
    for rank, r in enumerate(results, 1):
        year = r.get("year")
        year = int(year) if year is not None else "?"
        abstract = (r.get("abstract") or "")[:150]
        print(f"{rank}. [{r['score']:.4f}] {r.get('title')}")
        print(f"   категорія: {r.get('category')} | рік: {year}")
        print(f"   {abstract}...")


# 3. Чистий семантичний пошук
query = "teaching machines to recognize objects in pictures"
print("=" * 70)
print(f"3. Семантичний пошук: «{query}»")
print("=" * 70)
show(search(query))

# 4. Пошук із фільтрацією
df = pd.read_parquet(INPUT_PARQUET)
max_year = int(df["year"].max())
min_year_recent = max_year - 4  # «останні 5 років» відносно даних у датасеті
print(f"\nРоки в датасеті: {int(df['year'].min())}-{max_year}")

rl_query = "reinforcement learning"

print("\n" + "=" * 70)
print(f"4A. «{rl_query}», рік >= {min_year_recent}, категорія cs.LG")
print("=" * 70)
show(
    search(
        rl_query,
        filter={
            "$and": [
                {"year": {"$gte": min_year_recent}},
                {"category": {"$eq": "cs.LG"}},
            ]
        },
    )
)

print("\n" + "=" * 70)
print(f"4B. «{rl_query}», рік < 2015, будь-яка категорія")
print("=" * 70)
show(search(rl_query, filter={"year": {"$lt": 2015}}))

print("\n" + "=" * 70)
print(f"(для порівняння) «{rl_query}» без фільтрів")
print("=" * 70)
show(search(rl_query))

# 5. Порівняння метрик на локальних ембеддингах
print("\n" + "=" * 70)
print(f"5. Локальне порівняння метрик: «{query}»")
print("=" * 70)
emb = np.load(INPUT_EMBEDDINGS)
assert len(emb) == len(df), "embeddings.npy і parquet не відповідають одне одному!"
q = encode_query(query)

dot = emb @ q
cosine = dot / (np.linalg.norm(emb, axis=1) * np.linalg.norm(q))
l2 = np.linalg.norm(emb - q, axis=1)

metrics = {
    "cosine (більше = краще)": (cosine, np.argsort(-cosine)[:TOP_K]),
    "dot product (більше = краще)": (dot, np.argsort(-dot)[:TOP_K]),
    "L2 (менше = краще)": (l2, np.argsort(l2)[:TOP_K]),
}

for name, (values, idx) in metrics.items():
    print(f"\n{name}")
    for rank, i in enumerate(idx, 1):
        print(f"{rank}. [{values[i]:.4f}] {df.iloc[i]['title'][:90]}")

top_cos = list(metrics["cosine (більше = краще)"][1])
top_dot = list(metrics["dot product (більше = краще)"][1])
top_l2 = list(metrics["L2 (менше = краще)"][1])
print(f"\nТоп-{TOP_K} cosine == dot product: {top_cos == top_dot}")
print(f"Топ-{TOP_K} cosine == L2:          {top_cos == top_l2}")
print(f"Норма першого вектора: {np.linalg.norm(emb[0]):.4f}")

# Демонстрація: що буде, якщо вектори НЕ нормалізовані
rng = np.random.default_rng(42)
emb_raw = emb * rng.uniform(
    0.5, 3.0, size=(len(emb), 1)
)  # той самий напрямок, інша довжина
dot_raw = emb_raw @ q
cos_raw = dot_raw / (np.linalg.norm(emb_raw, axis=1) * np.linalg.norm(q))
l2_raw = np.linalg.norm(emb_raw - q, axis=1)

top_cos_raw = list(np.argsort(-cos_raw)[:TOP_K])
top_dot_raw = list(np.argsort(-dot_raw)[:TOP_K])
top_l2_raw = list(np.argsort(l2_raw)[:TOP_K])
print("\nНенормалізовані вектори (довжини змінено випадково):")
print(f"  cosine == попередній cosine: {top_cos_raw == top_cos}")
print(f"  dot product == cosine:       {top_dot_raw == top_cos_raw}")
print(f"  L2 == cosine:                {top_l2_raw == top_cos_raw}")
