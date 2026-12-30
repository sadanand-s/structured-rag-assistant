"""ChromaDB vector store operations powered by Gemini text embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd

from data_processor import sanitize_identifier
from gemini_client import GeminiClient


DEFAULT_CHROMA_PATH = Path("data") / "chroma_db"


class VectorStore:
    """Stores and searches row-level embeddings inside a persistent ChromaDB folder."""

    def __init__(self, persist_directory: str | Path = DEFAULT_CHROMA_PATH) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))

    def _collection_name(self, table_name: str) -> str:
        """Convert a table name into a valid ChromaDB collection name (3-63 chars)."""
        base = f"rag_{sanitize_identifier(table_name)}"
        return base[:63].strip("_")

    def index_dataset(
        self,
        table_name: str,
        df: pd.DataFrame,
        row_descriptions: list[str],
        gemini_client: GeminiClient,
    ) -> int:
        """Generate Gemini embeddings for row descriptions and save them in ChromaDB."""
        if not row_descriptions:
            return 0

        collection_name = self._collection_name(table_name)

        # Replace previous vectors for this dataset so updates stay consistent.
        try:
            self._client.delete_collection(name=collection_name)
        except Exception:
            pass

        collection = self._client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "table_name": table_name},
        )

        embeddings = gemini_client.embed_texts(
            row_descriptions, task_type="RETRIEVAL_DOCUMENT"
        )

        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for idx, (_, row) in enumerate(df.iterrows()):
            ids.append(f"{table_name}_row_{idx}")
            row_dict = {
                col: (None if pd.isna(val) else (val.item() if hasattr(val, "item") else val))
                for col, val in row.items()
            }
            metadatas.append(
                {
                    "table_name": table_name,
                    "row_index": idx,
                    "row_json": json.dumps(row_dict, default=str, ensure_ascii=False),
                }
            )

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=row_descriptions,
            metadatas=metadatas,
        )
        return len(ids)

    def semantic_search(
        self,
        table_name: str,
        query: str,
        gemini_client: GeminiClient,
        top_k: int = 5,
    ) -> pd.DataFrame:
        """Retrieve the most semantically similar rows to the user's question."""
        collection_name = self._collection_name(table_name)
        try:
            collection = self._client.get_collection(name=collection_name)
        except Exception:
            return pd.DataFrame()

        doc_count = collection.count()
        if doc_count == 0:
            return pd.DataFrame()

        query_embedding = gemini_client.embed_query(query)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, doc_count),
            include=["documents", "metadatas", "distances"],
        )

        rows: list[dict[str, Any]] = []
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        for meta, distance in zip(metadatas, distances):
            try:
                record = json.loads(meta.get("row_json", "{}"))
            except json.JSONDecodeError:
                record = {}
            similarity = round(max(0.0, 1.0 - float(distance)), 4)
            record["_similarity_score"] = similarity
            rows.append(record)

        return pd.DataFrame(rows)

    def list_collections(self) -> list[dict[str, Any]]:
        """List stored vector collections and their document counts."""
        info: list[dict[str, Any]] = []
        for col in self._client.list_collections():
            collection_obj = self._client.get_collection(name=col.name)
            info.append(
                {
                    "name": col.name,
                    "count": collection_obj.count(),
                }
            )
        return info

    def delete_dataset(self, table_name: str) -> None:
        """Delete the ChromaDB collection associated with a dataset."""
        try:
            self._client.delete_collection(name=self._collection_name(table_name))
        except Exception:
            pass

    def get_status(self) -> dict[str, Any]:
        """Return lightweight ChromaDB status info for the sidebar."""
        collections = self.list_collections()
        total_vectors = sum(c["count"] for c in collections)
        return {
            "connected": True,
            "path": str(self.persist_directory),
            "collection_count": len(collections),
            "total_vectors": total_vectors,
            "collections": collections,
        }
