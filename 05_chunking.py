import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
METRIC = "cosine"

N_ARTICLES = 30  # скільки статей із найдовшими анотаціями беремо
CHUNK_WORDS = 60  # розмір чанка (слів) для обох стратегій
OVERLAP_WORDS = 10  # перекриття для fixed-size
UPSERT_BATCH = 100

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet(ROOT / "data" / "arxiv_subset.parquet")


# ---------------------------------------------------------------
# 1. 30 статей із найдовшими анотаціями
# ---------------------------------------------------------------
df["n_words"] = df["abstract"].str.split().str.len()
long_df = df.nlargest(N_ARTICLES, "n_words").reset_index(drop=True)
print(
    f"Обрано {len(long_df)} статей. Слів в анотації: "
    f"мін {long_df['n_words'].min()}, макс {long_df['n_words'].max()}, "
    f"середнє {long_df['n_words'].mean():.0f}"
)


# ---------------------------------------------------------------
# 2. Стратегії chunking
# ---------------------------------------------------------------
def fixed_size_chunks(
    text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS
) -> list[str]:
    """Фіксована кількість слів, сусідні чанки перекриваються на overlap слів."""
    words = text.split()
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        end = start + size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):  # останній чанк уже дійшов до кінця тексту
            break
    return chunks


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(\[\$\\])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def semantic_chunks(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """Об'єднуємо цілі речення, поки не досягнемо max_words. Речення не розрізаємо."""
    chunks, current, current_len = [], [], 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and current_len + n > max_words:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunk_records(chunker) -> list[dict]:
    records = []
    for _, row in long_df.iterrows():
        for i, chunk in enumerate(chunker(row["abstract"])):
            records.append(
                {
                    "arxiv_id": row["id"],
                    "title": row["title"],
                    "text": chunk,
                    "chunk_index": i,
                    "year": int(row["year"]),
                    "category": row["category"],
                }
            )
    return records


fixed_records = build_chunk_records(fixed_size_chunks)
semantic_records = build_chunk_records(semantic_chunks)


# ---------------------------------------------------------------
# Статистика для порівняння стратегій (потрібна для відповідей у README)
# ---------------------------------------------------------------
def ends_like_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?"))


def starts_like_sentence(text: str) -> bool:
    return text[:1].isupper() or text[:1].isdigit() or text[:1] in "([$\\"


def describe(name: str, records: list[dict]) -> None:
    lengths = [len(r["text"].split()) for r in records]
    cut_end = sum(not ends_like_sentence(r["text"]) for r in records)
    cut_start = sum(not starts_like_sentence(r["text"]) for r in records)
    print(
        f"\n{name}: {len(records)} чанків | слів у чанку: "
        f"мін {min(lengths)}, макс {max(lengths)}, середнє {np.mean(lengths):.1f}"
    )
    print(
        f"  чанків, що закінчуються посеред речення: {cut_end} "
        f"({cut_end / len(records):.0%})"
    )
    print(
        f"  чанків, що починаються посеред речення:  {cut_start} "
        f"({cut_start / len(records):.0%})"
    )


describe("Fixed-size", fixed_records)
describe("Semantic", semantic_records)

example = next((r for r in fixed_records if not ends_like_sentence(r["text"])), None)
if example:
    print("\nПриклад розрізаного речення (fixed-size):")
    print(f"  ...{example['text'][-120:]}|")

print(
    "\nВплив overlap на кількість чанків і покриття (fixed-size, "
    f"розмір {CHUNK_WORDS} слів):"
)
print(f"{'overlap':>8} {'чанків':>8} {'слів у чанках':>15} {'надлишок':>10}")
total_words = int(long_df["n_words"].sum())
for ov in (0, 10, 20, 30):
    chunks = [
        c for a in long_df["abstract"] for c in fixed_size_chunks(a, CHUNK_WORDS, ov)
    ]
    covered = sum(len(c.split()) for c in chunks)
    print(f"{ov:>8} {len(chunks):>8} {covered:>15} {covered / total_words - 1:>10.0%}")
print(f"(усього слів в оригінальних анотаціях: {total_words})")


# ---------------------------------------------------------------
# 3. Індекси Pinecone
# ---------------------------------------------------------------
def get_or_create_index(name: str):
    existing = [idx["name"] for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створюємо індекс '{name}'...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"Індекс '{name}' вже існує.")
    index = pc.Index(name)
    for _ in range(30):  # чекаємо, поки індекс стане доступним
        try:
            index.describe_index_stats()
            break
        except Exception:
            time.sleep(2)
    return index


# ---------------------------------------------------------------
# 4-5. Ембеддинги й завантаження батчами
# ---------------------------------------------------------------
def load_chunks(index, strategy: str, records: list[dict]) -> None:
    texts = [r["text"] for r in records]
    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )
    vectors = []
    for r, emb in zip(records, embeddings):
        safe_id = r["arxiv_id"].replace("/", "_")
        vectors.append(
            {
                "id": f"{safe_id}_{strategy}_{r['chunk_index']}",
                "values": emb.astype(float).tolist(),
                "metadata": r,
            }
        )
    for start in tqdm(range(0, len(vectors), UPSERT_BATCH), desc=f"Upsert {strategy}"):
        index.upsert(vectors=vectors[start : start + UPSERT_BATCH])


index_fixed = get_or_create_index(INDEX_FIXED)
index_semantic = get_or_create_index(INDEX_SEMANTIC)

load_chunks(index_fixed, "fixed", fixed_records)
load_chunks(index_semantic, "semantic", semantic_records)
print("\nОчікуємо, поки Pinecone оновить індекси...")
time.sleep(10)
print(
    f"Векторів у {INDEX_FIXED}: {index_fixed.describe_index_stats()['total_vector_count']}"
)
print(
    f"Векторів у {INDEX_SEMANTIC}: {index_semantic.describe_index_stats()['total_vector_count']}"
)


# ---------------------------------------------------------------
# 6. Пошук по чанках
# ---------------------------------------------------------------
def search_chunks(index, query: str, top_k: int = 5) -> list[dict]:
    vector = model.encode(query, normalize_embeddings=True).astype(float).tolist()
    response = index.query(vector=vector, top_k=top_k, include_metadata=True)
    return [{"score": m.score, **(m.metadata or {})} for m in response.matches]


def print_results(label: str, results: list[dict]) -> None:
    print(f"\n--- {label} ---")
    if not results:
        print("  (нічого не знайдено)")
    for rank, r in enumerate(results, 1):
        print(f"{rank}. [{r['score']:.4f}] {r.get('title', '')[:80]}")
        print(f"   чанк #{int(r.get('chunk_index', 0))}: {r.get('text', '')[:200]}...")


TEST_QUERIES = [
    "neural network training with large datasets",
    "quantum field theory calculations",
    "statistical methods for estimating parameters",
]

for q in TEST_QUERIES:
    print("\n" + "=" * 70)
    print(f"Запит: «{q}»")
    print("=" * 70)
    print_results("Fixed-size", search_chunks(index_fixed, q))
    print_results("Semantic", search_chunks(index_semantic, q))
