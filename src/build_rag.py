"""RAG indexing: chunk a repository into functions, embed them, store in ChromaDB.

In plain words: this builds a searchable "memory" of the code, like the index at
the back of a book, but by meaning instead of exact words.
    1. Chunk: cut the code into pieces, one per function.
    2. Embed: an AI model turns each piece into a list of 384 numbers (a
       "meaning fingerprint"). Code that does similar things gets similar numbers.
    3. Store: save the fingerprints in ChromaDB, a database that can quickly find
       the fingerprints closest to a question's fingerprint.
RAG ("retrieval-augmented generation") = look up the relevant code first, then
give it to the AI, so its advice is based on the real project.

One chunk per function or method (nested functions stay inside their parent).
Chunk ids are ``<file>::<lineno>`` where ``lineno`` is the ``def`` line, the
same key as ``function_metrics.csv`` / ``function_anomalies.csv`` rows.

Usage:
    python src/build_rag.py --source <repo_path>
"""

# בעברית: בונה "אינדקס חיפוש" של הקוד לפי משמעות (RAG).
import argparse
import ast
import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, load_config
from src.embeddings import Embedder, load_embedder
from src.extract_metrics import find_source_files

logger = logging.getLogger(__name__)

# שם ה"טבלה" ב-ChromaDB ותת-התיקייה שבה היא נשמרת
DEFAULT_COLLECTION: str = "code_chunks"
CHROMA_SUBDIR: str = "chroma"


# "חתיכה" אחת = פונקציה אחת עם הקוד והמיקום שלה
@dataclass
class CodeChunk:
    """One function or method with its source text and location."""

    file: str
    name: str
    qualname: str
    classname: str
    lineno: int
    endline: int
    source: str

    @property
    def chunk_id(self) -> str:
        return chunk_id(self.file, self.lineno)

    # הטקסט שהמודל קורא: שם קובץ ופונקציה + הקוד
    def embedding_text(self) -> str:
        """Text to embed: a location header gives the model file/class context."""
        return f"# {self.file} :: {self.qualname}\n{self.source}"

    # פרטי המיקום שנשמרים לצד הקוד
    def metadata(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "name": self.name,
            "qualname": self.qualname,
            "classname": self.classname,
            "lineno": self.lineno,
            "endline": self.endline,
        }


# מזהה ייחודי "קובץ::שורה" (זהה לטבלת החריגות)
def chunk_id(file: str, lineno: int) -> str:
    """Stable chunk key shared with the metric tables."""
    return f"{file}::{lineno}"


# מפרק קובץ אחד לפונקציות
def chunk_source(source: str, rel_path: str) -> list[CodeChunk]:
    """Split one Python file into function/method chunks.

    Decorators are included in the chunk text; ``lineno`` stays the ``def`` line.

    Raises:
        SyntaxError: If the source is not valid Python.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    chunks: list[CodeChunk] = []

    # עובר על הקוד ונכנס גם לתוך מחלקות
    def visit(nodes: Iterable[ast.AST], class_path: list[str]) -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, [*class_path, node.name])
            elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Defs can sit inside if/try/with blocks (e.g. version-dependent code).
                visit(ast.iter_child_nodes(node), class_path)
            else:
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                end = node.end_lineno or node.lineno
                chunks.append(CodeChunk(
                    file=rel_path,
                    name=node.name,
                    qualname=".".join([*class_path, node.name]),
                    classname=".".join(class_path),
                    lineno=node.lineno,
                    endline=end,
                    source="\n".join(lines[start - 1:end]),
                ))

    visit(tree.body, [])
    return chunks


# מפרק את כל הקבצים בפרויקט
def chunk_repository(
    root: Path, extensions: list[str], exclude_dirs: list[str], exclude_tests: bool = False
) -> tuple[list[CodeChunk], list[str]]:
    """Chunk every source file under ``root``.

    Returns:
        The chunks and the relative paths of files skipped for syntax errors.
    """
    chunks: list[CodeChunk] = []
    skipped: list[str] = []
    for path in find_source_files(root, extensions, exclude_dirs, exclude_tests):
        rel_path = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            chunks.extend(chunk_source(source, rel_path))
        except SyntaxError as e:
            logger.warning("Skipping %s (syntax error: %s)", rel_path, e.msg)
            skipped.append(rel_path)
    return chunks, skipped


# הופך כל פונקציה ל"טביעת אצבע" ושומר ב-ChromaDB
def build_index(
    chunks: list[CodeChunk],
    embedder: Embedder,
    store_path: Path,
    collection_name: str = DEFAULT_COLLECTION,
    collection_metadata: dict[str, Any] | None = None,
) -> int:
    """Embed ``chunks`` and write them to a fresh ChromaDB collection.

    Any existing collection with the same name is replaced.

    Returns:
        Number of chunks stored.
    """
    # Start from an empty collection (ChromaDB's word for a table) each time.
    # "cosine" = compare fingerprints by the angle between them, i.e. by meaning.
    store_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(store_path))
    if collection_name in {c.name for c in client.list_collections()}:
        client.delete_collection(collection_name)
    collection = client.create_collection(
        collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata=collection_metadata or None,
        embedding_function=None,
    )
    if not chunks:
        return 0

    # Duplicate ids are impossible within a file (one def per line) but guard anyway.
    unique = list({c.chunk_id: c for c in chunks}.values())
    # The slow part: the AI model reads every function and produces its fingerprint.
    embeddings = embedder([c.embedding_text() for c in unique])

    # Save fingerprint + original code + location (file, line) for each function.
    # The id "<file>::<line>" matches the anomaly table, so the two can be joined.

    # שומרים בקבוצות, כי יש מגבלה לכמות בכל פעם
    batch = client.get_max_batch_size()
    for start in range(0, len(unique), batch):
        part = unique[start:start + batch]
        collection.add(
            ids=[c.chunk_id for c in part],
            embeddings=embeddings[start:start + batch].tolist(),
            documents=[c.source for c in part],
            metadatas=[c.metadata() for c in part],
        )
    return collection.count()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Build the code vector store for RAG.")
    parser.add_argument("--source", type=Path, required=True, help="Repository to index.")
    parser.add_argument(
        "--store", type=Path, default=None,
        help="ChromaDB directory (default: <paths.vector_store>/chroma).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path.")
    return parser.parse_args(argv)


# נקודת הכניסה: מפרק, מחשב טביעות אצבע ושומר
def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    config = load_config(args.config)
    fe_config = config.get("feature_extraction", {})
    rag_config = config.get("rag", {})

    root: Path = args.source.resolve()
    if not root.is_dir():
        logger.error("Not a directory: %s", root)
        return 1

    chunks, skipped = chunk_repository(
        root,
        extensions=fe_config.get("include_extensions", [".py"]),
        exclude_dirs=fe_config.get("exclude_dirs", []),
        exclude_tests=fe_config.get("exclude_tests", False),
    )
    logger.info("Chunked %d functions (%d files skipped); embedding...", len(chunks), len(skipped))

    model_name = rag_config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    embedder = load_embedder(model_name, rag_config.get("batch_size", 64), show_progress=True)
    store_path: Path = args.store or PROJECT_ROOT / config["paths"]["vector_store"] / CHROMA_SUBDIR
    stored = build_index(
        chunks,
        embedder,
        store_path,
        collection_name=rag_config.get("collection", DEFAULT_COLLECTION),
        collection_metadata={
            "source": str(root),
            "embedding_model": model_name,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    logger.info("Stored %d chunks -> %s", stored, store_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
