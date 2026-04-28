from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("faiss")
from visual_search_engine.catalog import CatalogItem
from visual_search_engine.faiss_store import FaissStore


def test_faiss_store_search_and_persistence(tmp_path: Path) -> None:
    items = [
        CatalogItem(image_id="red", image_path="/tmp/red.jpg", title="Red Dress"),
        CatalogItem(image_id="blue", image_path="/tmp/blue.jpg", title="Blue Jacket"),
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")

    store = FaissStore.build(vectors, items)
    store.save(tmp_path)
    loaded = FaissStore.load(tmp_path)

    results = loaded.search(np.array([0.9, 0.1], dtype="float32"), top_k=1)

    assert results[0][0].image_id == "red"
    assert results[0][1] > 0.8
