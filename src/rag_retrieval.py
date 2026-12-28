"""RAG retrieval: semantic and by-name lookup over the code vector store.

Built by build_rag.py. Loading fails with :class:`VectorStoreUnavailableError`
(and a hint on how to fix it) instead of a raw ChromaDB error.

Usage:
    python src/rag_retrieval.py "validate input array shape" [-k 5]
"""

# בעברית: חיפוש באינדקס הקוד - לפי משמעות או לפי שם.
import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.build_rag import CHROMA_SUBDIR, DEFAULT_COLLECTION, chunk_id
from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder, load_embedder

logger = logging.getLogger(__name__)

BUILD_HINT: str = "Run `python src/build_rag.py --source <repo_path>` first."


# שגיאה ברורה כשהאינדקס לא נבנה או פגום
class VectorStoreUnavailableError(RuntimeError):
    """The vector store is missing, empty, or could not be opened."""


# תוצאת חיפוש אחת: פונקציה + ציון דמיון
@dataclass
class SearchHit:
    """One retrieved function chunk."""

    id: str
    file: str
    qualname: str
    lineno: int
    endline: int
    source: str
    score: float | None = None  # cosine similarity; None for exact lookups

    @classmethod
    def from_chroma(
        cls, id_: str, metadata: dict[str, Any], document: str, distance: float | None = None
    ) -> "SearchHit":
        return cls(
            id=id_,
            file=metadata["file"],
            qualname=metadata["qualname"],
            lineno=int(metadata["lineno"]),
            endline=int(metadata["endline"]),
            source=document,
            # ממירים מרחק לדמיון: 1 = זהה, 0 = שונה לגמרי
            score=None if distance is None else round(1.0 - distance, 4),
        )


# הכלי שמחפש באינדקס
class CodeSearcher:
    """Query interface over the ChromaDB code collection.

    The embedding model is loaded lazily, on the first semantic search.
    """

    # פותח את ChromaDB (עם הודעה ברורה אם חסר)
    def __init__(
        self,
        store_path: Path,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        """Open the collection.

        Raises:
            VectorStoreUnavailableError: If the store or collection is missing or unreadable.
        """
        if not store_path.is_dir():
            raise VectorStoreUnavailableError(f"No vector store at {store_path}. {BUILD_HINT}")
        try:
            client = chromadb.PersistentClient(path=str(store_path))
            self._collection = client.get_collection(collection_name)
        except chromadb.errors.NotFoundError as e:
            raise VectorStoreUnavailableError(
                f"Collection {collection_name!r} not found in {store_path}. {BUILD_HINT}"
            ) from e
        except Exception as e:  # corrupt or incompatible store files
            raise VectorStoreUnavailableError(
                f"Could not open vector store at {store_path}: {e}. "
                f"Delete it and rebuild. {BUILD_HINT}"
            ) from e

        self.info: dict[str, Any] = dict(self._collection.metadata or {})
        self._model_name = embedding_model or self.info.get("embedding_model")
        # אזהרה אם האינדקס נבנה עם מודל אחר מזה שבהגדרות
        built_with = self.info.get("embedding_model")
        if embedding_model and built_with and embedding_model != built_with:
            logger.warning(
                "Index was built with %s but config uses %s; results will be poor. Rebuild.",
                built_with, embedding_model,
            )
        self._embedder = embedder

    @classmethod
    def from_config(
        cls, config: dict[str, Any], embedder: Embedder | None = None
    ) -> "CodeSearcher":
        """Open the store at the location given by the project config."""
        rag = config.get("rag", {})
        return cls(
            store_path=PROJECT_ROOT / config["paths"]["vector_store"] / CHROMA_SUBDIR,
            collection_name=rag.get("collection", DEFAULT_COLLECTION),
            embedding_model=rag.get("embedding_model"),
            embedder=embedder,
        )

    def count(self) -> int:
        """Number of indexed chunks."""
        return self._collection.count()

    # חיפוש לפי משמעות: "מה הקוד עושה"
    def search(self, query: str, k: int = 5, file: str | None = None) -> list[SearchHit]:
        """Return the ``k`` chunks most similar in meaning to ``query``.

        Args:
            query: Natural-language description or code snippet.
            k: Number of results.
            file: Restrict results to this repository-relative file path.
        """
        # Load the AI model only the first time someone searches (it takes a few seconds).
        if self._embedder is None:
            if not self._model_name:
                raise VectorStoreUnavailableError("No embedding model configured or recorded in index.")
            self._embedder = load_embedder(self._model_name)
        # Turn the question into a fingerprint with the SAME model used for the code,
        # then ask ChromaDB for the k code fingerprints closest to it.
        vector = self._embedder([query])[0].tolist()
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=k,
            where={"file": file} if file else None,
        )
        return [
            SearchHit.from_chroma(i, m, d, dist)
            for i, m, d, dist in zip(
                result["ids"][0], result["metadatas"][0],
                result["documents"][0], result["distances"][0],
            )
        ]

    # שליפת פונקציה אחת לפי קובץ ושורה
    def get(self, file: str, lineno: int) -> SearchHit | None:
        """Fetch the chunk for the function defined at ``file:lineno`` (anomaly-table key)."""
        result = self._collection.get(ids=[chunk_id(file, lineno)])
        if not result["ids"]:
            return None
        return SearchHit.from_chroma(result["ids"][0], result["metadatas"][0], result["documents"][0])

    # מוצא פונקציות שדומות לפונקציה נתונה
    def similar_to(self, file: str, lineno: int, k: int = 5) -> list[SearchHit]:
        """Return the ``k`` chunks most similar to the function at ``file:lineno`` (itself excluded).

        Uses the stored embedding, so no model is loaded. Empty if the function isn't indexed.
        """
        # Reuse the function's own stored fingerprint as the "question".
        target_id = chunk_id(file, lineno)
        stored = self._collection.get(ids=[target_id], include=["embeddings"])
        if not stored["ids"]:
            return []
        result = self._collection.query(query_embeddings=[stored["embeddings"][0]], n_results=k + 1)
        hits = [
            SearchHit.from_chroma(i, m, d, dist)
            for i, m, d, dist in zip(
                result["ids"][0], result["metadatas"][0],
                result["documents"][0], result["distances"][0],
            )
            if i != target_id
        ]
        return hits[:k]

    # חיפוש לפי שם מדויק של פונקציה
    def find_by_name(self, qualname: str, file: str | None = None) -> list[SearchHit]:
        """Fetch chunks whose qualified name (``Class.method`` or ``func``) matches exactly."""
        where: dict[str, Any] = {"qualname": qualname}
        if file:
            where = {"$and": [where, {"file": file}]}
        result = self._collection.get(where=where)
        return [
            SearchHit.from_chroma(i, m, d)
            for i, m, d in zip(result["ids"], result["metadatas"], result["documents"])
        ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Search the code vector store.")
    parser.add_argument("query", help="What to look for, in plain words or code.")
    parser.add_argument("-k", type=int, default=5, help="Number of results.")
    parser.add_argument("--file", default=None, help="Only search this file.")
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path.")
    return parser.parse_args(argv)


# נקודת הכניסה: חיפוש משורת הפקודה
def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        searcher = CodeSearcher.from_config(load_config(args.config))
    except VectorStoreUnavailableError as e:
        logger.error("%s", e)
        return 1
    for hit in searcher.search(args.query, k=args.k, file=args.file):
        print(f"{hit.score:.3f}  {hit.file}:{hit.lineno}  {hit.qualname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
