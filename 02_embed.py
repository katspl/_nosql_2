from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "arxiv_subset.parquet"
OUTPUT_DIR = ROOT / "embeddings"
OUTPUT_FILE = OUTPUT_DIR / "embeddings.npy"

MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main() -> None:
    # 1. Завантаження датасету
    df = pd.read_parquet(INPUT_FILE)
    print(f"Завантажено записів: {len(df)}")

    # 2. Формування текстів: title [SEP] abstract
    #    NaN замінюємо порожнім рядком, щоб не отримати рядок "nan"
    titles = df["title"].fillna("").astype(str)
    abstracts = df["abstract"].fillna("").astype(str)
    texts = (titles + " [SEP] " + abstracts).tolist()

    # 3. Модель
    model = SentenceTransformer(MODEL_NAME)

    # 4. Кодування: батчі, прогрес, нормалізація
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # 5. Інформація в консоль
    print(f"Оброблено текстів: {len(texts)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.4f}")

    # 6-7. Збереження (директорію створюємо за потреби)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"Збережено: {OUTPUT_FILE} (shape={embeddings.shape})")


if __name__ == "__main__":
    main()
