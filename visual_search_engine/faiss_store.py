from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from visual_search_engine.catalog import CatalogItem, read_catalog, save_catalog


INDEX_FILE = "catalog.faiss"
METADATA_FILE = "catalog.json"


class FaissStore:
    def __init__(self, index: faiss.Index, items: list[CatalogItem]) -> None:
        self.index = index
        self.items = items

    @classmethod
    def build(cls, vectors: np.ndarray, items: list[CatalogItem]) -> "FaissStore":
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2D array")
        if len(vectors) != len(items):
            raise ValueError("vector and catalog lengths do not match")

        normalized = np.ascontiguousarray(vectors.astype("float32"))
        index = faiss.IndexFlatIP(normalized.shape[1])
        index.add(normalized)
        return cls(index=index, items=items)

    @classmethod
    def load(cls, index_dir: Path) -> "FaissStore":
        index = faiss.read_index(str(index_dir / INDEX_FILE))
        items = read_catalog(index_dir / METADATA_FILE)
        return cls(index=index, items=items)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_dir / INDEX_FILE))
        save_catalog(self.items, index_dir / METADATA_FILE)

    def search(self, query_vector: np.ndarray, top_k: int = 8) -> list[tuple[CatalogItem, float]]:
        query = np.ascontiguousarray(query_vector.reshape(1, -1).astype("float32"))
        scores, indices = self.index.search(query, top_k)
        results: list[tuple[CatalogItem, float]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx == -1:
                continue
            results.append((self.items[int(idx)], float(score)))
        return results
