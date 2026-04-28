from pathlib import Path

import pandas as pd

from visual_search_engine.catalog import CatalogItem, load_catalog, read_catalog, save_catalog


def test_load_catalog_resolves_relative_paths(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    metadata = tmp_path / "catalog.csv"
    pd.DataFrame(
        [
            {
                "image_id": "sku-1",
                "image_path": "shirt.jpg",
                "title": "Oxford Shirt",
                "category": "shirt",
            }
        ]
    ).to_csv(metadata, index=False)

    items = load_catalog(image_dir=image_dir, metadata_path=metadata)

    assert items[0].image_id == "sku-1"
    assert items[0].title == "Oxford Shirt"
    assert items[0].image_path == str(image_dir / "shirt.jpg")


def test_catalog_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    items = [CatalogItem(image_id="1", image_path="/tmp/1.jpg", title="Sneaker")]

    save_catalog(items, path)

    assert read_catalog(path) == items
