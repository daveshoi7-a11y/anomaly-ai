"""Text embedding shared by the RAG indexer and retriever."""

# בעברית: טוען את מודל ה-AI שהופך טקסט ל"טביעת אצבע" של מספרים.
import logging
from collections.abc import Callable

import numpy as np

# Maps a list of texts to a (len(texts), dim) array of L2-normalized vectors.
# סוג: פונקציה שמקבלת טקסטים ומחזירה מספרים
Embedder = Callable[[list[str]], np.ndarray]


# טוען את המודל פעם אחת ומחזיר פונקציה שמשתמשת בו
def load_embedder(model_name: str, batch_size: int = 64, show_progress: bool = False) -> Embedder:
    """Load a sentence-transformers model and wrap it as an :data:`Embedder`.

    The import is deferred so modules that only read the index stay light.
    """
    from sentence_transformers import SentenceTransformer

    # The Hugging Face client logs every cache-check request at INFO.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    model = SentenceTransformer(model_name)

    # מתרגם רשימת טקסטים לטביעות אצבע
    def embed(texts: list[str]) -> np.ndarray:
        return model.encode(
            texts,
            batch_size=batch_size,
            # מנרמל לאורך 1, כך שההשוואה היא לפי משמעות
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

    return embed
